#include "kernel_api.hpp"
#include "xmx_intrinsics.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace {
using namespace klab_xmx;

constexpr int D = 256;
constexpr int ROWS = 32;   // query rows per work-group
constexpr int KB = 128;    // keys per step
constexpr int WGS = 128;   // threads per work-group (8 sub-groups of 16)
constexpr int SS = 129;    // padded stride of S tile in SLM
constexpr int PSD = 65;    // padded row stride (in dwords) of P tile in SLM
constexpr float NEG = -1.0e30f;
constexpr float LOG2E = 1.4426950408889634f;

static inline float8_v dpas8(float8_v acc, short8_v a, int8_v b) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc, a, b);
#else
    (void)a; (void)b;
    return acc;
#endif
}
}  // namespace

void launch_mqa_attention_d256(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K1,
    const sycl::half* V1,
    int N1,
    const sycl::half* K2,
    const sycl::half* V2,
    int N2,
    const float* key_bias,
    float* Out,
    float* scratch,
    size_t scratch_floats,
    int T,
    int Hq,
    float scale)
{
    const int rows = T * Hq;
    if (rows <= 0) return;
    const int Ntot = N1 + N2;

    if (Ntot <= 0) {
        q.memset(Out, 0, sizeof(float) * (size_t)rows * D);
        return;
    }

    const int tiles = (rows + ROWS - 1) / ROWS;

    int S = (160 + tiles - 1) / tiles;
    S = std::max(1, std::min(S, 32));
    S = std::min(S, std::max(1, (Ntot + KB - 1) / KB));
    size_t maxS = scratch_floats / ((size_t)rows * 258);
    if (maxS < 1) maxS = 1;
    if ((size_t)S > maxS) S = (int)maxS;
    int chunk = (Ntot + S - 1) / S;
    chunk = ((chunk + KB - 1) / KB) * KB;
    S = (Ntot + chunk - 1) / chunk;
    const bool direct = (S == 1);

    const size_t global = (size_t)tiles * S * WGS;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::vec<short, 8>, 1> Qs(sycl::range<1>(4 * 16 * 16), h);
        sycl::local_accessor<unsigned, 1> Ps(sycl::range<1>(ROWS * PSD), h);
        sycl::local_accessor<float, 1> Ss(sycl::range<1>(ROWS * SS), h);
        sycl::local_accessor<float, 1> Al(sycl::range<1>(ROWS), h);
        sycl::local_accessor<float, 1> Linv(sycl::range<1>(ROWS), h);

        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WGS)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const int t = (int)it.get_local_id(0);
                const int sgid = t >> 4;
                const int lane = t & 15;
                const int g = (int)it.get_group(0);
                const int tile = g % tiles;
                const int split = g / tiles;
                const int row0 = tile * ROWS;
                const int kbeg = split * chunk;
                const int kend = sycl::min(kbeg + chunk, Ntot);

                // ---- load Q into SLM in DPAS A-operand layout ----
                {
                    short* qp = reinterpret_cast<short*>(&Qs[0]);
#pragma unroll 4
                    for (int i = 0; i < 32; ++i) {
                        const int p = t + i * WGS;
                        const int r = p >> 7;
                        const int d = (p & 127) * 2;
                        const int row = row0 + r;
                        unsigned v = 0;
                        if (row < rows)
                            v = *reinterpret_cast<const unsigned*>(Q + (size_t)row * D + d);
                        const int rb = r >> 3, ii = r & 7, dc = d >> 4, l = d & 15;
                        const int base = ((rb * 16 + dc) * 16 + l) * 8 + ii;
                        qp[base] = (short)(v & 0xffffu);
                        qp[base + 8] = (short)(v >> 16);
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                // acc[db][rbb]: Oacc^T block: lane = query row (rbb*16+lane),
                // element i = output dim d0 + db*8 + i
                float8_v acc[4][2];
#pragma unroll
                for (int db = 0; db < 4; ++db)
#pragma unroll
                    for (int c = 0; c < 2; ++c)
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[db][c][i] = 0.f;

                const int srow = t >> 2;   // softmax row owned by this thread
                const int spart = t & 3;
                float m_run = NEG;
                float l_part = 0.f;
                const int d0 = sgid * 32;

                for (int kb = kbeg; kb < kend; kb += KB) {
                    const int nk = sycl::min(KB, kend - kb);

                    // ---------------- S = Q K^T for this sub-group's 16 keys ----------------
                    {
                        const int kt0 = kb + sgid * 16;
                        const int j = kt0 + lane;
                        const bool jv = j < kend;
                        float8_v s[4];
#pragma unroll
                        for (int rb = 0; rb < 4; ++rb)
#pragma unroll
                            for (int i = 0; i < 8; ++i) s[rb][i] = 0.f;

                        if (kt0 < kend) {
                            const uint4_v* kv = nullptr;
                            if (jv)
                                kv = reinterpret_cast<const uint4_v*>(
                                    (j < N1) ? (K1 + (size_t)j * D) : (K2 + (size_t)(j - N1) * D));
#pragma unroll 4
                            for (int dc = 0; dc < 16; ++dc) {
                                int8_v b;
                                if (jv) {
                                    uint4_v x0 = kv[dc * 2];
                                    uint4_v x1 = kv[dc * 2 + 1];
                                    b[0] = (int)x0[0]; b[1] = (int)x0[1];
                                    b[2] = (int)x0[2]; b[3] = (int)x0[3];
                                    b[4] = (int)x1[0]; b[5] = (int)x1[1];
                                    b[6] = (int)x1[2]; b[7] = (int)x1[3];
                                } else {
#pragma unroll
                                    for (int e = 0; e < 8; ++e) b[e] = 0;
                                }
#pragma unroll
                                for (int rb = 0; rb < 4; ++rb) {
                                    short8_v a = *reinterpret_cast<const short8_v*>(
                                        &Qs[(rb * 16 + dc) * 16 + lane]);
                                    s[rb] = dpas8(s[rb], a, b);
                                }
                            }
                        }
                        float bj = 0.f;
                        if (jv && key_bias != nullptr) bj = key_bias[j];
#pragma unroll
                        for (int rb = 0; rb < 4; ++rb)
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                float v = jv ? (s[rb][i] * scale + bj) : NEG;
                                Ss[(rb * 8 + i) * SS + sgid * 16 + lane] = v;
                            }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    // ---------------- online softmax ----------------
                    {
                        float sv[32];
                        float mx = NEG;
#pragma unroll
                        for (int k = 0; k < 32; ++k) {
                            sv[k] = Ss[srow * SS + spart * 32 + k];
                            mx = sycl::fmax(mx, sv[k]);
                        }
                        mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 1));
                        mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, 2));
                        const float mn = sycl::fmax(m_run, mx);
                        const float alpha = sycl::exp2((m_run - mn) * LOG2E);
                        m_run = mn;
                        float sum = 0.f;
#pragma unroll
                        for (int kp = 0; kp < 16; ++kp) {
                            const int key0 = spart * 32 + 2 * kp;
                            const float p0 = (key0 < nk) ? sycl::exp2((sv[2 * kp] - mn) * LOG2E) : 0.f;
                            const float p1 = (key0 + 1 < nk) ? sycl::exp2((sv[2 * kp + 1] - mn) * LOG2E) : 0.f;
                            sum += p0 + p1;
                            const unsigned lo = (unsigned)sycl::bit_cast<unsigned short>(sycl::half(p0));
                            const unsigned hi = (unsigned)sycl::bit_cast<unsigned short>(sycl::half(p1));
                            Ps[srow * PSD + spart * 16 + kp] = lo | (hi << 16);
                        }
                        l_part = l_part * alpha + sum;
                        if (spart == 0) Al[srow] = alpha;
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    // ---------------- rescale and O^T += V^T P^T ----------------
                    {
                        const float a0 = Al[lane];
                        const float a1 = Al[16 + lane];
#pragma unroll
                        for (int db = 0; db < 4; ++db)
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                acc[db][0][i] *= a0;
                                acc[db][1][i] *= a1;
                            }
                    }

                    const int nks = (nk + 15) >> 4;
#pragma unroll 2
                    for (int ks = 0; ks < nks; ++ks) {
                        const int jk = kb + ks * 16 + lane;
                        short8_v a[4];
                        if (jk < kend) {
                            const short8_v* vp = reinterpret_cast<const short8_v*>(
                                (jk < N1) ? (V1 + (size_t)jk * D) : (V2 + (size_t)(jk - N1) * D)) + (d0 >> 3);
#pragma unroll
                            for (int db = 0; db < 4; ++db) a[db] = vp[db];
                        } else {
#pragma unroll
                            for (int db = 0; db < 4; ++db)
#pragma unroll
                                for (int e = 0; e < 8; ++e) a[db][e] = 0;
                        }
                        int8_v b[2];
#pragma unroll
                        for (int rbb = 0; rbb < 2; ++rbb)
#pragma unroll
                            for (int v = 0; v < 8; ++v)
                                b[rbb][v] = (int)Ps[(rbb * 16 + lane) * PSD + ks * 8 + v];
#pragma unroll
                        for (int db = 0; db < 4; ++db)
#pragma unroll
                            for (int rbb = 0; rbb < 2; ++rbb)
                                acc[db][rbb] = dpas8(acc[db][rbb], a[db], b[rbb]);
                    }
                    // No end-of-loop barrier needed: next iteration's first barrier
                    // separates PV reads of Ps/Al from the next softmax writes.
                }

                // ---------------- finalize ----------------
                float lsum = l_part;
                lsum += sycl::permute_group_by_xor(sg, lsum, 1);
                lsum += sycl::permute_group_by_xor(sg, lsum, 2);

                if (direct) {
                    if (spart == 0) Linv[srow] = (lsum > 0.f) ? (1.f / lsum) : 0.f;
                    it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                    for (int rbb = 0; rbb < 2; ++rbb) {
                        const int row = row0 + rbb * 16 + lane;
                        const float li = Linv[rbb * 16 + lane];
                        if (row < rows) {
                            float* o = Out + (size_t)row * D + d0;
#pragma unroll
                            for (int db = 0; db < 4; ++db)
#pragma unroll
                                for (int i = 0; i < 8; ++i)
                                    o[db * 8 + i] = acc[db][rbb][i] * li;
                        }
                    }
                } else {
#pragma unroll
                    for (int rbb = 0; rbb < 2; ++rbb) {
                        const int row = row0 + rbb * 16 + lane;
                        if (row < rows) {
                            float* p = scratch + ((size_t)split * rows + row) * 258 + d0;
#pragma unroll
                            for (int db = 0; db < 4; ++db)
#pragma unroll
                                for (int i = 0; i < 8; ++i)
                                    p[db * 8 + i] = acc[db][rbb][i];
                        }
                    }
                    if (spart == 0 && sgid >= 0) {
                        const int row = row0 + srow;
                        if (row < rows) {
                            float* p = scratch + ((size_t)split * rows + row) * 258;
                            p[256] = m_run;
                            p[257] = lsum;
                        }
                    }
                }
            });
    });

    if (direct) return;

    // merge partial results
    const size_t mglobal = (size_t)rows * D;
    const int Sn = S;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(mglobal), [=](sycl::id<1> id) {
            const size_t gid = id[0];
            const int row = (int)(gid / D);
            const int d = (int)(gid % D);
            float M = NEG;
            for (int s = 0; s < Sn; ++s) {
                float m = scratch[((size_t)s * rows + row) * 258 + 256];
                M = sycl::fmax(M, m);
            }
            float L = 0.f, o = 0.f;
            for (int s = 0; s < Sn; ++s) {
                const float* p = scratch + ((size_t)s * rows + row) * 258;
                float w = sycl::exp(p[256] - M);
                L += p[257] * w;
                o += p[d] * w;
            }
            Out[gid] = (L > 0.f) ? (o / L) : 0.f;
        });
    });
}
