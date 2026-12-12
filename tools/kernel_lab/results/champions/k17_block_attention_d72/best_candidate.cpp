#include "kernel_api.hpp"
#include "xmx_intrinsics.hpp"
#include <sycl/sycl.hpp>
#include <cmath>
#include <stdexcept>
#include <cstdint>

namespace {

using klab_xmx::float8_v;
using klab_xmx::short8_v;
using klab_xmx::int8_v;
using klab_xmx::uint4_v;

constexpr int KT = 64;                 // keys per staged tile
constexpr int KSLOT = 11;              // K row stride in uint4 (odd -> conflict-free)
constexpr int VSLOT = 9;               // Vt row stride in uint4 (36 dwords, odd)
constexpr int VS = VSLOT * 4;          // Vt row stride in dwords
constexpr int KBUF4 = KT * KSLOT;      // 704 uint4
constexpr int VBUF4 = 80 * VSLOT;      // 720 uint4
constexpr int BUF4 = KBUF4 + VBUF4;    // per stage buffer
constexpr float NEG_BIG = -1.0e30f;
constexpr float LAZY_THR = 8.0f;       // log2 domain

template <int NSG> struct BlockAttnKernel;
struct GenericAttnKernel;

inline float8_v dpas8(float8_v acc, short8_v a, int8_v b) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc, a, b);
#else
    (void)a; (void)b;
    return acc;
#endif
}

inline int8_v make_b(const uint4_v& u0, const uint4_v& u1) {
    int8_v bv;
    bv[0] = (int)u0[0]; bv[1] = (int)u0[1]; bv[2] = (int)u0[2]; bv[3] = (int)u0[3];
    bv[4] = (int)u1[0]; bv[5] = (int)u1[1]; bv[6] = (int)u1[2]; bv[7] = (int)u1[3];
    return bv;
}

inline uint4_v ld4(const uint16_t* p) {
    return *reinterpret_cast<const uint4_v*>(p);
}

template <int NSG>
void run_main(sycl::queue& q, const sycl::half* Q, const sycl::half* K, const sycl::half* V,
              float* Out, int num_blocks, int block_size, int H, int D, float scale)
{
    constexpr int NT = NSG * 16;
    constexpr int QROWS = NSG * 8;
    constexpr int KIT = (KT * 10 + NT - 1) / NT;
    constexpr int VIT = (32 * 10 + NT - 1) / NT;

    const int qtiles = (block_size + QROWS - 1) / QROWS;
    const size_t groups = (size_t)num_blocks * H * qtiles;
    sycl::nd_range<1> ndr(sycl::range<1>(groups * NT), sycl::range<1>(NT));
    const float qs = scale * 1.4426950408889634f;

    const uint16_t* Qb = reinterpret_cast<const uint16_t*>(Q);
    const uint16_t* Kb = reinterpret_cast<const uint16_t*>(K);
    const uint16_t* Vb = reinterpret_cast<const uint16_t*>(V);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<uint4_v, 1> Sm(sycl::range<1>(2 * BUF4), cgh);

        cgh.parallel_for<BlockAttnKernel<NSG>>(ndr,
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int lid = (int)it.get_local_id(0);
            const int sgid = lid >> 4;
            const int l = lid & 15;
            sycl::sub_group sg = it.get_sub_group();

            const size_t g = it.get_group(0);
            const int qt = (int)(g % qtiles);
            const size_t rest = g / qtiles;
            const int h = (int)(rest % H);
            const int b = (int)(rest / H);

            const size_t base_tok = (size_t)b * block_size;
            const size_t rowstride = (size_t)H * D;
            const size_t hoff = (size_t)h * D;
            const int q0 = qt * QROWS + sgid * 8;
            const int DCH = D >> 3;   // 16-byte chunks per row

            uint4_v* sm = Sm.template get_multi_ptr<sycl::access::decorated::no>().get();

            // Q as A operand
            short8_v qa[5];
#pragma unroll
            for (int c = 0; c < 5; ++c) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = q0 + r;
                    const int col = c * 16 + l;
                    uint16_t v = 0;
                    if (row < block_size && col < D)
                        v = Qb[(base_tok + row) * rowstride + hoff + col];
                    qa[c][r] = (short)v;
                }
            }

            float8_v O[5];
#pragma unroll
            for (int c = 0; c < 5; ++c)
                O[c] = float8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            float m[8], lp[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) { m[r] = NEG_BIG; lp[r] = 0.f; }

            // zero K padding slots (DCH..9) in both buffers (never overwritten)
            {
                const int padn = 10 - DCH;
                for (int idx = lid; idx < KT * padn; idx += NT) {
                    const int r = idx / padn;
                    const int s = DCH + (idx - r * padn);
                    sm[r * KSLOT + s] = uint4_v{0u, 0u, 0u, 0u};
                    sm[BUF4 + r * KSLOT + s] = uint4_v{0u, 0u, 0u, 0u};
                }
            }

            uint4_v kreg[KIT];
            uint4_v vra[VIT], vrb[VIT];

            auto load_tile = [&](int k0) {
                const int kn = sycl::min(KT, block_size - k0);
#pragma unroll
                for (int i = 0; i < KIT; ++i) {
                    const int idx = lid + i * NT;
                    uint4_v v = uint4_v{0u, 0u, 0u, 0u};
                    if (idx < KT * DCH) {
                        const int r = idx / DCH;
                        const int s = idx - r * DCH;
                        if (r < kn)
                            v = ld4(Kb + (base_tok + k0 + r) * rowstride + hoff + s * 8);
                    }
                    kreg[i] = v;
                }
#pragma unroll
                for (int i = 0; i < VIT; ++i) {
                    const int idx = lid + i * NT;
                    uint4_v a = uint4_v{0u, 0u, 0u, 0u};
                    uint4_v bb = uint4_v{0u, 0u, 0u, 0u};
                    if (idx < 32 * DCH) {
                        const int kp = idx & 31;
                        const int gg = idx >> 5;
                        const int r0 = 2 * kp;
                        if (r0 < kn)
                            a = ld4(Vb + (base_tok + k0 + r0) * rowstride + hoff + gg * 8);
                        if (r0 + 1 < kn)
                            bb = ld4(Vb + (base_tok + k0 + r0 + 1) * rowstride + hoff + gg * 8);
                    }
                    vra[i] = a;
                    vrb[i] = bb;
                }
            };

            auto store_tile = [&](int buf) {
                uint4_v* kbuf = sm + buf * BUF4;
                uint4_v* vbuf = kbuf + KBUF4;
                uint32_t* vdw = reinterpret_cast<uint32_t*>(vbuf);
#pragma unroll
                for (int i = 0; i < KIT; ++i) {
                    const int idx = lid + i * NT;
                    if (idx < KT * DCH) {
                        const int r = idx / DCH;
                        const int s = idx - r * DCH;
                        kbuf[r * KSLOT + s] = kreg[i];
                    }
                }
#pragma unroll
                for (int i = 0; i < VIT; ++i) {
                    const int idx = lid + i * NT;
                    if (idx < 32 * DCH) {
                        const int kp = idx & 31;
                        const int gg = idx >> 5;
                        const uint4_v a = vra[i];
                        const uint4_v bb = vrb[i];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t lo = (a[j] & 0xffffu) | (bb[j] << 16);
                            const uint32_t hi = (a[j] >> 16) | (bb[j] & 0xffff0000u);
                            vdw[(gg * 8 + 2 * j) * VS + kp] = lo;
                            vdw[(gg * 8 + 2 * j + 1) * VS + kp] = hi;
                        }
                    }
                }
            };

            load_tile(0);
            store_tile(0);
            it.barrier(sycl::access::fence_space::local_space);

            int cur = 0;
            for (int k0 = 0; k0 < block_size; k0 += KT) {
                const int kn = sycl::min(KT, block_size - k0);
                const bool has_next = (k0 + KT) < block_size;
                if (has_next) load_tile(k0 + KT);

                const uint4_v* kb = sm + cur * BUF4;
                const uint4_v* vb = kb + KBUF4;

#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t * 16 < kn) {
                        float8_v acc = float8_v{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        const int krow = (t * 16 + l) * KSLOT;
#pragma unroll
                        for (int c = 0; c < 5; ++c) {
                            const uint4_v u0 = kb[krow + 2 * c];
                            const uint4_v u1 = kb[krow + 2 * c + 1];
                            acc = dpas8(acc, qa[c], make_b(u0, u1));
                        }

                        float z[8];
                        const bool kfull = (k0 + t * 16 + 16) <= block_size;
                        if (kfull) {
#pragma unroll
                            for (int r = 0; r < 8; ++r) z[r] = acc[r] * qs;
                        } else {
                            const bool kvalid = (k0 + t * 16 + l) < block_size;
#pragma unroll
                            for (int r = 0; r < 8; ++r)
                                z[r] = kvalid ? acc[r] * qs : NEG_BIG;
                        }

                        bool flag = false;
#pragma unroll
                        for (int r = 0; r < 8; ++r)
                            flag = flag || ((z[r] - m[r]) > LAZY_THR);

                        if (sycl::any_of_group(sg, flag)) {
                            // exact max update + rescale (rare)
#pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                float x = z[r];
                                x = sycl::fmax(x, sycl::permute_group_by_xor(sg, x, 1));
                                x = sycl::fmax(x, sycl::permute_group_by_xor(sg, x, 2));
                                x = sycl::fmax(x, sycl::permute_group_by_xor(sg, x, 4));
                                x = sycl::fmax(x, sycl::permute_group_by_xor(sg, x, 8));
                                const float mn = sycl::fmax(m[r], x);
                                const float alpha = sycl::native::exp2(m[r] - mn);
                                m[r] = mn;
                                lp[r] *= alpha;
#pragma unroll
                                for (int c = 0; c < 5; ++c) O[c][r] *= alpha;
                            }
                        }

                        short8_v pa;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float p = sycl::native::exp2(z[r] - m[r]);
                            lp[r] += p;
                            const sycl::half ph(p);
                            pa[r] = (short)sycl::bit_cast<uint16_t>(ph);
                        }
#pragma unroll
                        for (int c = 0; c < 5; ++c) {
                            const int vrow = (c * 16 + l) * VSLOT + t * 2;
                            const uint4_v u0 = vb[vrow];
                            const uint4_v u1 = vb[vrow + 1];
                            O[c] = dpas8(O[c], pa, make_b(u0, u1));
                        }
                    }
                }

                if (has_next) store_tile(cur ^ 1);
                it.barrier(sycl::access::fence_space::local_space);
                cur ^= 1;
            }

            // ---- finalize ----
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                float x = lp[r];
                x += sycl::permute_group_by_xor(sg, x, 1);
                x += sycl::permute_group_by_xor(sg, x, 2);
                x += sycl::permute_group_by_xor(sg, x, 4);
                x += sycl::permute_group_by_xor(sg, x, 8);
                lp[r] = 1.0f / x;
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = q0 + r;
                if (row < block_size) {
                    float* op = Out + (base_tok + row) * rowstride + hoff;
#pragma unroll
                    for (int c = 0; c < 5; ++c) {
                        const int col = c * 16 + l;
                        if (col < D) op[col] = O[c][r] * lp[r];
                    }
                }
            }
        });
    });
}

void run_generic(sycl::queue& q, const sycl::half* Q, const sycl::half* K, const sycl::half* V,
                 float* Out, int num_blocks, int block_size, int H, int D, float scale)
{
    const size_t total = (size_t)num_blocks * block_size * H;
    q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<GenericAttnKernel>(sycl::range<1>(total), [=](sycl::id<1> id) {
            const size_t i = id[0];
            const size_t tok = i / H;
            const int h = (int)(i % H);
            const size_t blk = tok / block_size;
            const size_t base = blk * block_size;
            const size_t rowstride = (size_t)H * D;
            float qv[128], acc[128];
            for (int d = 0; d < D; ++d) {
                qv[d] = (float)Q[tok * rowstride + (size_t)h * D + d];
                acc[d] = 0.f;
            }
            float mm = -1.0e30f, ll = 0.f;
            for (int j = 0; j < block_size; ++j) {
                const sycl::half* kr = K + (base + j) * rowstride + (size_t)h * D;
                float s = 0.f;
                for (int d = 0; d < D; ++d) s += qv[d] * (float)kr[d];
                s *= scale;
                const float mn = sycl::fmax(mm, s);
                const float alpha = sycl::exp(mm - mn);
                const float p = sycl::exp(s - mn);
                ll = ll * alpha + p;
                const sycl::half* vr = V + (base + j) * rowstride + (size_t)h * D;
                for (int d = 0; d < D; ++d) acc[d] = acc[d] * alpha + p * (float)vr[d];
                mm = mn;
            }
            const float inv = 1.0f / ll;
            for (int d = 0; d < D; ++d)
                Out[tok * rowstride + (size_t)h * D + d] = acc[d] * inv;
        });
    });
}

} // namespace

void launch_block_attention_d72(
    sycl::queue& q,
    const sycl::half* Q,
    const sycl::half* K,
    const sycl::half* V,
    float* Out,
    int num_blocks,
    int block_size,
    int H,
    int D,
    float scale)
{
    if (num_blocks <= 0 || block_size <= 0 || H <= 0 || D <= 0) return;

    if ((D & 7) != 0 || D > 80) {
        if (D > 128)
            throw std::runtime_error("launch_block_attention_d72: D must be <= 128");
        run_generic(q, Q, K, V, Out, num_blocks, block_size, H, D, scale);
        return;
    }

    if (block_size > 128)
        run_main<32>(q, Q, K, V, Out, num_blocks, block_size, H, D, scale);
    else
        run_main<16>(q, Q, K, V, Out, num_blocks, block_size, H, D, scale);
}
