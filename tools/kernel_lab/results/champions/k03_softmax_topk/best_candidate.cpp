#include "kernel_api.hpp"
#include <cstdint>
#include <cfloat>
#include <climits>
#include <limits>
#include <algorithm>

namespace {

using u32 = uint32_t;
using u64 = uint64_t;

constexpr int TRIGMAX = 192;  // >= max(3*k, 32) for k <= 64

inline u64 make_key(float x, int pos) {
    u32 b = sycl::bit_cast<u32>(x);
    if ((b << 1) == 0) b = 0;  // canonicalize -0.0
    u32 mask = (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    u32 u = b ^ mask;
    return ((u64)u << 32) | (u64)(0xFFFFFFFFu - (u32)pos);
}
inline float key_value(u64 key) {
    u32 u = (u32)(key >> 32);
    u32 b = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return sycl::bit_cast<float>(b);
}
inline int key_index(u64 key) { return (int)(0xFFFFFFFFu - (u32)key); }

using LAu64 = sycl::local_accessor<u64, 1>;
using LAint = sycl::local_accessor<int, 1>;

// Streams elements [c0,c1) (floats of a row if STAGE1, else candidate keys),
// leaving the sorted top-k keys in buf[0..cnt[0]).
template <int S, int U, bool STAGE1>
inline void run_stream(sycl::nd_item<1> it, const float* rowp, const u64* cand,
                       int c0, int c1, int k, const LAu64& buf,
                       const LAint& cnt, const LAu64& thr_s,
                       const LAint& flags, float& m_out, float& s_out) {
    constexpr int CAP = TRIGMAX + S * U;
    constexpr int NE = (CAP + S - 1) / S;
    const int tid = (int)it.get_local_id(0);
    auto grp = it.get_group();
    const int trig = sycl::max(3 * k, 32);

    if (tid == 0) {
        cnt[0] = 0;
        thr_s[0] = 0;
        flags[0] = 0;
        flags[1] = 0;
    }
    sycl::group_barrier(grp);

    auto compact = [&]() {
        const int n = cnt[0];
        u64 keys[NE];
        int rk[NE];
#pragma unroll
        for (int e = 0; e < NE; ++e) {
            const int idx = tid + e * S;
            rk[e] = INT_MAX;
            keys[e] = 0;
            if (idx < n) {
                const u64 key = buf[idx];
                int r = 0;
#pragma unroll 4
                for (int j = 0; j < n; ++j) {
                    const u64 kj = buf[j];
                    r += (kj > key) ? 1 : 0;
                }
                keys[e] = key;
                rk[e] = r;
            }
        }
        sycl::group_barrier(grp);
#pragma unroll
        for (int e = 0; e < NE; ++e) {
            if (rk[e] < k) {
                buf[rk[e]] = keys[e];
                if (rk[e] == k - 1) thr_s[0] = keys[e];
            }
        }
        if (tid == 0) cnt[0] = sycl::min(n, k);
        sycl::group_barrier(grp);
    };

    float m = -FLT_MAX, s = 0.f;
    int t = 0;
    int pos0 = c0;
    while (pos0 < c1) {
        int u_cur = (t < 2) ? 1 : (t < 4) ? 2 : (t < 6) ? 4 : U;
        if (u_cur > U) u_cur = U;
        const int lim = sycl::min(c1, pos0 + u_cur * S);
        const int p = t & 1;
        const u64 thr = thr_s[0];

        auto append = [&](u64 key) {
            sycl::atomic_ref<int, sycl::memory_order::relaxed,
                             sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>
                a(cnt[0]);
            const int pb = a.fetch_add(1);
            buf[pb] = key;
            if (pb >= trig) flags[p] = t + 1;
        };

        if constexpr (STAGE1) {
            const float thrf = (thr == 0)
                                   ? -std::numeric_limits<float>::infinity()
                                   : key_value(thr);
            float x[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int pos = pos0 + u * S + tid;
                x[u] = (pos < lim) ? rowp[pos] : -FLT_MAX;
            }
            float tmax = -FLT_MAX;
#pragma unroll
            for (int u = 0; u < U; ++u) tmax = sycl::max(tmax, x[u]);
            if (tmax > m) {
                s *= sycl::native::exp(m - tmax);
                m = tmax;
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int pos = pos0 + u * S + tid;
                if (pos < lim) {
                    const float xv = x[u];
                    s += sycl::native::exp(xv - m);
                    if (xv >= thrf) {
                        const u64 key = make_key(xv, pos);
                        if (key > thr) append(key);
                    }
                }
            }
        } else {
            u64 ks[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int pos = pos0 + u * S + tid;
                ks[u] = (pos < lim) ? cand[pos] : (u64)0;
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (ks[u] > thr) append(ks[u]);
            }
        }
        pos0 += u_cur * S;
        sycl::group_barrier(grp);
        if (flags[p] == t + 1) compact();
        ++t;
    }
    compact();
    m_out = m;
    s_out = s;
}

template <int S, int U>
void run_stage1(sycl::queue& q, const float* logits, float* values,
                int32_t* indices, u64* skeys, float* sstats, int rows,
                int width, int k, int nch, int L) {
    constexpr int CAP = TRIGMAX + S * U;
    q.submit([&](sycl::handler& h) {
        LAu64 buf(sycl::range<1>(CAP), h);
        LAint cnt(sycl::range<1>(1), h);
        LAu64 thr(sycl::range<1>(1), h);
        LAint flags(sycl::range<1>(2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)rows * nch * S),
                              sycl::range<1>(S)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int tid = (int)it.get_local_id(0);
                const int g = (int)it.get_group(0);
                const int row = g / nch;
                const int chunk = g - row * nch;
                const int c0 = chunk * L;
                const int c1 = sycl::min(width, c0 + L);
                const float* rowp = logits + (size_t)row * width;
                float m, s;
                run_stream<S, U, true>(it, rowp, nullptr, c0, c1, k, buf, cnt,
                                       thr, flags, m, s);
                auto grp = it.get_group();
                const float M =
                    sycl::reduce_over_group(grp, m, sycl::maximum<float>());
                const float sc = s * sycl::native::exp(m - M);
                const float Z =
                    sycl::reduce_over_group(grp, sc, sycl::plus<float>());
                const int n = cnt[0];
                if (nch == 1) {
                    for (int i = tid; i < k; i += S) {
                        const u64 key = buf[i];
                        const float v = key_value(key);
                        values[(size_t)row * k + i] = sycl::exp(v - M) / Z;
                        indices[(size_t)row * k + i] = key_index(key);
                    }
                } else {
                    const size_t base = (size_t)g * k;
                    for (int i = tid; i < k; i += S) {
                        skeys[base + i] = (i < n) ? buf[i] : (u64)0;
                    }
                    if (tid == 0) {
                        sstats[(size_t)g * 2 + 0] = M;
                        sstats[(size_t)g * 2 + 1] = Z;
                    }
                }
            });
    });
}

template <int S, int U>
void run_stage2(sycl::queue& q, float* values, int32_t* indices,
                const u64* skeys, const float* sstats, int rows, int k,
                int nch) {
    constexpr int CAP = TRIGMAX + S * U;
    q.submit([&](sycl::handler& h) {
        LAu64 buf(sycl::range<1>(CAP), h);
        LAint cnt(sycl::range<1>(1), h);
        LAu64 thr(sycl::range<1>(1), h);
        LAint flags(sycl::range<1>(2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)rows * S),
                              sycl::range<1>(S)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int tid = (int)it.get_local_id(0);
                const int row = (int)it.get_group(0);
                const u64* cand = skeys + (size_t)row * nch * k;
                const float* st = sstats + (size_t)row * nch * 2;
                float m, s;
                run_stream<S, U, false>(it, nullptr, cand, 0, nch * k, k, buf,
                                        cnt, thr, flags, m, s);
                float M = -FLT_MAX;
                for (int c = 0; c < nch; ++c) M = sycl::max(M, st[c * 2]);
                float Z = 0.f;
                for (int c = 0; c < nch; ++c)
                    Z += st[c * 2 + 1] * sycl::exp(st[c * 2] - M);
                for (int i = tid; i < k; i += S) {
                    const u64 key = buf[i];
                    const float v = key_value(key);
                    values[(size_t)row * k + i] = sycl::exp(v - M) / Z;
                    indices[(size_t)row * k + i] = key_index(key);
                }
            });
    });
}

// Persistent scratch for multi-chunk path.
void* g_scratch = nullptr;
size_t g_scratch_bytes = 0;
sycl::context* g_ctx = nullptr;

void* get_scratch(sycl::queue& q, size_t bytes) {
    if (g_scratch && g_scratch_bytes >= bytes && g_ctx &&
        *g_ctx == q.get_context())
        return g_scratch;
    q.wait();
    if (g_scratch && g_ctx) {
        sycl::free(g_scratch, *g_ctx);
        g_scratch = nullptr;
    }
    delete g_ctx;
    g_ctx = new sycl::context(q.get_context());
    g_scratch = sycl::malloc_device(bytes, q);
    g_scratch_bytes = bytes;
    return g_scratch;
}

}  // namespace

void launch_softmax_topk(sycl::queue& q, const float* logits, float* values,
                         int32_t* indices, int rows, int width, int k) {
    if (rows <= 0 || width <= 0 || k <= 0) return;

    const int MAXL = 16384;
    int nch = (width + MAXL - 1) / MAXL;
    const long target = 192;
    if ((long)rows * nch < target) {
        int want = (int)((target + rows - 1) / rows);
        int maxc = std::max(1, width / 2048);
        nch = std::max(nch, std::min(want, maxc));
    }
    int L = (width + nch - 1) / nch;
    nch = (width + L - 1) / L;

    u64* skeys = nullptr;
    float* sstats = nullptr;
    if (nch > 1) {
        size_t nkeys = (size_t)rows * nch * k;
        size_t nstat = (size_t)rows * nch * 2;
        size_t bytes = nkeys * sizeof(u64) + nstat * sizeof(float) + 64;
        char* base = (char*)get_scratch(q, bytes);
        skeys = (u64*)base;
        sstats = (float*)(base + nkeys * sizeof(u64));
    }

    if (L <= 1024) {
        run_stage1<64, 4>(q, logits, values, indices, skeys, sstats, rows,
                          width, k, nch, L);
    } else {
        run_stage1<256, 8>(q, logits, values, indices, skeys, sstats, rows,
                           width, k, nch, L);
    }
    if (nch > 1) {
        run_stage2<256, 4>(q, values, indices, skeys, sstats, rows, k, nch);
    }
}
