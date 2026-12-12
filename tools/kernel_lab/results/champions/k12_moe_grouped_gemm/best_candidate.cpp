#include "kernel_api.hpp"
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstddef>

namespace mat = sycl::ext::oneapi::experimental::matrix;

void launch_moe_grouped_gemm(
    sycl::queue& q,
    const float* x,
    const int32_t* expert_idx,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* out,
    void* scratch,
    size_t scratch_bytes,
    int tokens,
    int top_k,
    int E,
    int N,
    int K,
    int group_size)
{
    (void)scratch_bytes;
    const int pairs = tokens * top_k;
    const int max_passes = pairs / 32 + (pairs < E ? pairs : E);

    // Scratch layout (all int32)
    int32_t* base = reinterpret_cast<int32_t*>(scratch);
    int32_t* counts  = base;                 // E
    int32_t* offsets = counts + E;           // E
    int32_t* cursor  = offsets + E;          // E
    int32_t* order   = cursor + E;           // pairs
    int32_t* ptab    = order + pairs;        // 1 + 3*max_passes (passes[0] = total)

    // 1. zero counts
    sycl::event e0 = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(E), [=](sycl::id<1> i) { counts[i[0]] = 0; });
    });

    // 2. histogram
    sycl::event e1 = q.submit([&](sycl::handler& h) {
        h.depends_on(e0);
        h.parallel_for(sycl::range<1>(pairs), [=](sycl::id<1> i) {
            int e = expert_idx[i[0]];
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                             sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                a(counts[e]);
            a.fetch_add(1);
        });
    });

    // 3. scan + pass table (single work item)
    sycl::event e2 = q.submit([&](sycl::handler& h) {
        h.depends_on(e1);
        h.single_task([=]() {
            int off = 0;
            int np = 0;
            for (int e = 0; e < E; ++e) {
                int c = counts[e];
                offsets[e] = off;
                cursor[e] = 0;
                for (int s = 0; s < c; s += 32) {
                    int rem = c - s;
                    ptab[1 + 3 * np + 0] = e;
                    ptab[1 + 3 * np + 1] = off + s;
                    ptab[1 + 3 * np + 2] = rem < 32 ? rem : 32;
                    ++np;
                }
                off += c;
            }
            ptab[0] = np;
        });
    });

    // 4. permute
    sycl::event e3 = q.submit([&](sycl::handler& h) {
        h.depends_on(e2);
        h.parallel_for(sycl::range<1>(pairs), [=](sycl::id<1> i) {
            int p = (int)i[0];
            int e = expert_idx[p];
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                             sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                a(cursor[e]);
            int pos = offsets[e] + a.fetch_add(1);
            order[pos] = p;
        });
    });

    // 5. grouped GEMM
    const int nblk = (N + 127) / 128;
    const bool affine = (biases != nullptr);
    const int ngroups = K / group_size;
    const int khalf = K / 2;

    q.submit([&](sycl::handler& h) {
        h.depends_on(e3);
        sycl::local_accessor<sycl::half, 1> As(sycl::range<1>(32 * 32), h);
        sycl::local_accessor<sycl::half, 1> Bs(sycl::range<1>(8 * 512), h);
        sycl::local_accessor<float, 1> Cs(sycl::range<1>(8 * 512), h);
        sycl::local_accessor<int32_t, 1> ord(sycl::range<1>(32), h);

        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(max_passes, (size_t)nblk * 128),
                              sycl::range<2>(1, 128)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                const int pass_id = (int)it.get_group(0);
                if (pass_id >= ptab[0]) return;  // uniform across group
                const int e = ptab[1 + 3 * pass_id + 0];
                const int start = ptab[1 + 3 * pass_id + 1];
                const int cnt = ptab[1 + 3 * pass_id + 2];
                const int n0 = (int)it.get_group(1) * 128;
                const int t = (int)it.get_local_id(1);
                const int sgi = t >> 4;
                const int nl = t & 15;
                sycl::sub_group sg = it.get_sub_group();

                if (t < 32) ord[t] = (t < cnt) ? order[start + t] : -1;
                it.barrier(sycl::access::fence_space::local_space);

                const int n = n0 + t;
                const bool nvalid = n < N;
                const size_t row = (size_t)e * N + (n < N ? n : 0);
                const uint8_t* wrow = codes + row * (size_t)khalf;
                const sycl::half* srow = scales + row * (size_t)ngroups;
                const sycl::half* brow = affine ? biases + row * (size_t)ngroups : nullptr;

                mat::joint_matrix<sycl::sub_group, float, mat::use::accumulator, 8, 16> c[4];
                for (int i = 0; i < 4; ++i) mat::joint_matrix_fill(sg, c[i], 0.0f);

                auto As_p = As.template get_multi_ptr<sycl::access::decorated::no>();
                auto Bs_p = Bs.template get_multi_ptr<sycl::access::decorated::no>();
                auto Cs_p = Cs.template get_multi_ptr<sycl::access::decorated::no>();

                for (int k0 = 0; k0 < K; k0 += 32) {
                    // stage A tile (32 x 32)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int idx = t + i * 128;
                        int r = idx >> 5;
                        int kk = idx & 31;
                        int pr = ord[r];
                        float v = 0.0f;
                        if (pr >= 0) {
                            int tok = pr / top_k;
                            v = x[(size_t)tok * K + k0 + kk];
                        }
                        As[idx] = sycl::half(v);
                    }
                    // dequantize B column (n row of weight) into VNNI SLM
                    {
                        const int g = k0 / group_size;
                        float s = 0.0f, b = 0.0f;
                        if (nvalid) {
                            s = (float)srow[g];
                            b = affine ? (float)brow[g] : -8.0f * s;
                        }
                        const uint8_t* wp = wrow + (k0 >> 1);
                        const int sbase = sgi * 512 + nl * 2;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            float w0 = 0.0f, w1 = 0.0f;
                            if (nvalid) {
                                uint8_t by = wp[j];
                                w0 = s * (float)(by & 0x0F) + b;
                                w1 = s * (float)((by >> 4) & 0x0F) + b;
                            }
                            int idx = sbase + (j >> 3) * 256 + (j & 7) * 32;
                            Bs[idx] = sycl::half(w0);
                            Bs[idx + 1] = sycl::half(w1);
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    #pragma unroll
                    for (int kb = 0; kb < 2; ++kb) {
                        mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::b, 16, 16,
                                          mat::layout::ext_intel_packed> bm;
                        mat::joint_matrix_load(sg, bm, Bs_p + (sgi * 512 + kb * 256), 32);
                        #pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::a, 8, 16,
                                              mat::layout::row_major> am;
                            mat::joint_matrix_load(sg, am, As_p + (mi * 8 * 32 + kb * 16), 32);
                            mat::joint_matrix_mad(sg, c[mi], am, bm, c[mi]);
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

                // epilogue: store accumulators to SLM, then scatter
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mat::joint_matrix_store(sg, c[mi], Cs_p + (sgi * 512 + mi * 8 * 16), 16,
                                            mat::layout::row_major);
                }
                it.barrier(sycl::access::fence_space::local_space);

                if (nvalid) {
                    for (int r = 0; r < cnt; ++r) {
                        int pr = ord[r];
                        out[(size_t)pr * N + n] = Cs[sgi * 512 + r * 16 + nl];
                    }
                }
            });
    });
}
