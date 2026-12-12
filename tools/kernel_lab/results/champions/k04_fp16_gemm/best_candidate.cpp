#include "kernel_api.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace {

namespace sycl_mat = sycl::ext::oneapi::experimental::matrix;

template <int BM, int BN, int BK, int SG_M, int SG_N, bool ALIGNED_K8>
class Fp16GemmKernel;

template <int BM, int BN, int BK, int SG_M, int SG_N, bool ALIGNED_K8>
void launch_tiled_gemm(
    sycl::queue& q,
    const sycl::half* A,
    const sycl::half* B,
    float* C,
    int M,
    int N,
    int K) {
    constexpr int SG_SIZE = 16;
    constexpr int NUM_SG = SG_M * SG_N;
    constexpr int WG_SIZE = NUM_SG * SG_SIZE;

    constexpr int SUB_M = BM / SG_M;
    constexpr int SUB_N = BN / SG_N;
    constexpr int TM = SUB_M / 8;
    constexpr int TN = SUB_N / 16;
    constexpr int TK = BK / 16;

    static_assert(BM % SG_M == 0 && SUB_M % 8 == 0, "Invalid M tiling");
    static_assert(BN % SG_N == 0 && SUB_N % 16 == 0, "Invalid N tiling");
    static_assert(BK % 16 == 0, "Invalid K tiling");

    // SLM layout (double-buffered):
    // A: [2][BM][BK + 8] of sycl::half (16-byte aligned row stride)
    // B (VNNI ext_intel_packed): [2][BK / 2][BN + 4] of uint32_t (16-byte aligned row stride)
    constexpr int A_STRIDE = BK + 8;
    constexpr int A_STAGE_ELEMS = BM * A_STRIDE;
    constexpr std::size_t A_SLM_UINT4 =
        (static_cast<std::size_t>(2) * A_STAGE_ELEMS * sizeof(sycl::half) + 15) / 16;

    constexpr int B_STRIDE_U32 = BN + 4;
    constexpr int B_STRIDE_HALF = 2 * B_STRIDE_U32;
    constexpr int B_STAGE_U32 = (BK / 2) * B_STRIDE_U32;
    constexpr std::size_t B_SLM_UINT4 =
        (static_cast<std::size_t>(2) * B_STAGE_U32 * sizeof(std::uint32_t) + 15) / 16;

    // Boundary epilogue staging buffer (reuses the same SLM): NUM_SG * (8 * 16) floats
    constexpr std::size_t C_EPILOGUE_UINT4 =
        (static_cast<std::size_t>(NUM_SG) * 128 * sizeof(float) + 15) / 16;

    constexpr std::size_t TOTAL_SLM_UINT4 =
        (A_SLM_UINT4 + B_SLM_UINT4 > C_EPILOGUE_UINT4)
            ? (A_SLM_UINT4 + B_SLM_UINT4)
            : C_EPILOGUE_UINT4;

    // Vectorized load geometry for ALIGNED_K8 path (1 uint4 = 8 halfs = 4 uint32_t)
    constexpr int VECS_PER_ROW = BK / 8;
    constexpr int ROWS_PER_ITER = WG_SIZE / VECS_PER_ROW;
    constexpr int A_VECS_PER_WI = (BM * VECS_PER_ROW) / WG_SIZE;
    constexpr int B_VECS_PER_WI = (BN * VECS_PER_ROW) / WG_SIZE;

    static_assert(WG_SIZE % VECS_PER_ROW == 0, "WG_SIZE must divide VECS_PER_ROW");
    static_assert((BM * VECS_PER_ROW) % WG_SIZE == 0, "A tile must evenly divide across WG");
    static_assert((BN * VECS_PER_ROW) % WG_SIZE == 0, "B tile must evenly divide across WG");

    const int grid_m = (M + BM - 1) / BM;
    const int grid_n = (N + BN - 1) / BN;
    const int num_wgs = grid_m * grid_n;
    const int num_k_tiles = (K + BK - 1) / BK;
    const bool c_aligned16 = ((reinterpret_cast<std::uintptr_t>(C) & 15u) == 0u) && (N % 4 == 0);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::uint4, 1> slm_acc(sycl::range<1>(TOTAL_SLM_UINT4), cgh);

        cgh.parallel_for<Fp16GemmKernel<BM, BN, BK, SG_M, SG_N, ALIGNED_K8>>(
            sycl::nd_range<1>(
                static_cast<std::size_t>(num_wgs) * WG_SIZE,
                static_cast<std::size_t>(WG_SIZE)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                // 2D L2-cache-friendly work-group swizzling (bijective over grid_m x grid_n)
                const int wg_id = static_cast<int>(item.get_group(0));
                constexpr int GROUP_M = 8;
                const int num_wg_in_group = GROUP_M * grid_n;
                const int group_id = wg_id / num_wg_in_group;
                const int first_tile_m = group_id * GROUP_M;
                const int group_size_m = sycl::min(grid_m - first_tile_m, GROUP_M);
                const int in_group_id = wg_id - group_id * num_wg_in_group;
                const int tile_m = first_tile_m + (in_group_id % group_size_m);
                const int tile_n = in_group_id / group_size_m;

                const int m_base = tile_m * BM;
                const int n_base = tile_n * BN;
                const bool full_mn = (m_base + BM <= M) && (n_base + BN <= N);

                auto group = item.get_group();
                auto sg = item.get_sub_group();
                const int tid = static_cast<int>(item.get_local_id(0));
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int sg_m = sg_id / SG_N;
                const int sg_n = sg_id % SG_N;
                const int sg_m_off = sg_m * SUB_M;
                const int sg_n_off = sg_n * SUB_N;

                sycl::uint4* slm_raw = &slm_acc[0];
                sycl::half* a_slm_ptr = reinterpret_cast<sycl::half*>(slm_raw);
                std::uint32_t* b_slm_ptr = reinterpret_cast<std::uint32_t*>(slm_raw + A_SLM_UINT4);
                float* c_slm_ptr = reinterpret_cast<float*>(slm_raw);

                // FP32 XMX accumulators
                sycl_mat::joint_matrix<
                    sycl::sub_group, float, sycl_mat::use::accumulator, 8, 16>
                    acc[TM][TN];
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    #pragma unroll
                    for (int tn = 0; tn < TN; ++tn) {
                        sycl_mat::joint_matrix_fill(sg, acc[tm][tn], 0.0f);
                    }
                }

                // Compute one BK stage from SLM[buf] using XMX joint_matrix_mad
                auto compute_tile = [&](int buf) {
                    sycl::half* a_stage = a_slm_ptr + buf * A_STAGE_ELEMS;
                    sycl::half* b_stage =
                        reinterpret_cast<sycl::half*>(b_slm_ptr + buf * B_STAGE_U32);

                    #pragma unroll
                    for (int tk = 0; tk < TK; ++tk) {
                        const int k_sub = tk * 16;

                        sycl_mat::joint_matrix<
                            sycl::sub_group, sycl::half, sycl_mat::use::b, 16, 16,
                            sycl_mat::layout::ext_intel_packed>
                            mat_b[TN];
                        sycl_mat::joint_matrix<
                            sycl::sub_group, sycl::half, sycl_mat::use::a, 8, 16,
                            sycl_mat::layout::row_major>
                            mat_a[2];

                        // Issue first B and first A load early to hide SLM load latency
                        {
                            auto b0_ptr = sycl::address_space_cast<
                                sycl::access::address_space::local_space,
                                sycl::access::decorated::no>(
                                b_stage + (k_sub / 2) * B_STRIDE_HALF + 2 * sg_n_off);
                            sycl_mat::joint_matrix_load(
                                sg, mat_b[0], b0_ptr, static_cast<std::size_t>(B_STRIDE_HALF));
                        }
                        {
                            auto a0_ptr = sycl::address_space_cast<
                                sycl::access::address_space::local_space,
                                sycl::access::decorated::no>(
                                a_stage + sg_m_off * A_STRIDE + k_sub);
                            sycl_mat::joint_matrix_load(
                                sg, mat_a[0], a0_ptr, static_cast<std::size_t>(A_STRIDE));
                        }
                        #pragma unroll
                        for (int tn = 1; tn < TN; ++tn) {
                            auto b_ptr = sycl::address_space_cast<
                                sycl::access::address_space::local_space,
                                sycl::access::decorated::no>(
                                b_stage + (k_sub / 2) * B_STRIDE_HALF +
                                2 * (sg_n_off + tn * 16));
                            sycl_mat::joint_matrix_load(
                                sg, mat_b[tn], b_ptr, static_cast<std::size_t>(B_STRIDE_HALF));
                        }

                        // Ping-pong A tiles across TM rows
                        #pragma unroll
                        for (int tm = 0; tm < TM; ++tm) {
                            if (tm + 1 < TM) {
                                auto a_next_ptr = sycl::address_space_cast<
                                    sycl::access::address_space::local_space,
                                    sycl::access::decorated::no>(
                                    a_stage + (sg_m_off + (tm + 1) * 8) * A_STRIDE + k_sub);
                                sycl_mat::joint_matrix_load(
                                    sg, mat_a[(tm + 1) & 1], a_next_ptr,
                                    static_cast<std::size_t>(A_STRIDE));
                            }
                            #pragma unroll
                            for (int tn = 0; tn < TN; ++tn) {
                                sycl_mat::joint_matrix_mad(
                                    sg, acc[tm][tn], mat_a[tm & 1], mat_b[tn], acc[tm][tn]);
                            }
                        }
                    }
                };

                if constexpr (ALIGNED_K8) {
                    const int col_vec = tid & (VECS_PER_ROW - 1);
                    const int row0 = tid / VECS_PER_ROW;
                    const int k_off = col_vec * 8;
                    const int kp_off = col_vec * 4;

                    sycl::uint4 reg_a[A_VECS_PER_WI];
                    sycl::uint4 reg_b[B_VECS_PER_WI];

                    auto store_regs_to_slm = [&](int buf) {
                        sycl::half* a_stage = a_slm_ptr + buf * A_STAGE_ELEMS;
                        std::uint32_t* b_stage = b_slm_ptr + buf * B_STAGE_U32;

                        #pragma unroll
                        for (int v = 0; v < A_VECS_PER_WI; ++v) {
                            const int r = row0 + v * ROWS_PER_ITER;
                            *reinterpret_cast<sycl::uint4*>(a_stage + r * A_STRIDE + k_off) =
                                reg_a[v];
                        }
                        #pragma unroll
                        for (int v = 0; v < B_VECS_PER_WI; ++v) {
                            const int c = row0 + v * ROWS_PER_ITER;
                            b_stage[(kp_off + 0) * B_STRIDE_U32 + c] = reg_b[v].x();
                            b_stage[(kp_off + 1) * B_STRIDE_U32 + c] = reg_b[v].y();
                            b_stage[(kp_off + 2) * B_STRIDE_U32 + c] = reg_b[v].z();
                            b_stage[(kp_off + 3) * B_STRIDE_U32 + c] = reg_b[v].w();
                        }
                    };

                    if (full_mn && (K % BK == 0)) {
                        // Hot interior fast path: zero bounds checks inside K-loop
                        const std::size_t k_vec = static_cast<std::size_t>(K) / 8;
                        const std::size_t row_step_vec =
                            static_cast<std::size_t>(ROWS_PER_ITER) * k_vec;

                        const sycl::uint4* a_gptr =
                            reinterpret_cast<const sycl::uint4*>(A) +
                            static_cast<std::size_t>(m_base + row0) * k_vec + col_vec;
                        const sycl::uint4* b_gptr =
                            reinterpret_cast<const sycl::uint4*>(B) +
                            static_cast<std::size_t>(n_base + row0) * k_vec + col_vec;

                        // Prologue: load K-tile 0 into SLM[0]
                        #pragma unroll
                        for (int v = 0; v < A_VECS_PER_WI; ++v) {
                            reg_a[v] = a_gptr[static_cast<std::size_t>(v) * row_step_vec];
                        }
                        #pragma unroll
                        for (int v = 0; v < B_VECS_PER_WI; ++v) {
                            reg_b[v] = b_gptr[static_cast<std::size_t>(v) * row_step_vec];
                        }
                        a_gptr += VECS_PER_ROW;
                        b_gptr += VECS_PER_ROW;

                        store_regs_to_slm(0);
                        sycl::group_barrier(group);

                        int buf = 0;
                        for (int k_tile = 1; k_tile < num_k_tiles; ++k_tile) {
                            const int next_buf = buf ^ 1;

                            // Prefetch next K-tile into registers while XMX computes current tile
                            #pragma unroll
                            for (int v = 0; v < A_VECS_PER_WI; ++v) {
                                reg_a[v] = a_gptr[static_cast<std::size_t>(v) * row_step_vec];
                            }
                            #pragma unroll
                            for (int v = 0; v < B_VECS_PER_WI; ++v) {
                                reg_b[v] = b_gptr[static_cast<std::size_t>(v) * row_step_vec];
                            }
                            a_gptr += VECS_PER_ROW;
                            b_gptr += VECS_PER_ROW;

                            compute_tile(buf);

                            store_regs_to_slm(next_buf);
                            sycl::group_barrier(group);
                            buf = next_buf;
                        }

                        compute_tile(buf);
                    } else {
                        // Aligned boundary path (K % 8 == 0, arbitrary M/N or K % BK != 0)
                        const std::size_t k_vec = static_cast<std::size_t>(K) / 8;
                        const sycl::uint4* a_vec_base = reinterpret_cast<const sycl::uint4*>(A);
                        const sycl::uint4* b_vec_base = reinterpret_cast<const sycl::uint4*>(B);

                        auto load_regs_checked = [&](int k_base) {
                            const bool k_valid = (k_base + k_off) < K;
                            const std::size_t k_vec_idx =
                                static_cast<std::size_t>(k_base) / 8 + col_vec;

                            #pragma unroll
                            for (int v = 0; v < A_VECS_PER_WI; ++v) {
                                const int gm = m_base + row0 + v * ROWS_PER_ITER;
                                if (k_valid && gm < M) {
                                    reg_a[v] =
                                        a_vec_base[static_cast<std::size_t>(gm) * k_vec + k_vec_idx];
                                } else {
                                    reg_a[v] = sycl::uint4(0u, 0u, 0u, 0u);
                                }
                            }
                            #pragma unroll
                            for (int v = 0; v < B_VECS_PER_WI; ++v) {
                                const int gn = n_base + row0 + v * ROWS_PER_ITER;
                                if (k_valid && gn < N) {
                                    reg_b[v] =
                                        b_vec_base[static_cast<std::size_t>(gn) * k_vec + k_vec_idx];
                                } else {
                                    reg_b[v] = sycl::uint4(0u, 0u, 0u, 0u);
                                }
                            }
                        };

                        load_regs_checked(0);
                        store_regs_to_slm(0);
                        sycl::group_barrier(group);

                        int buf = 0;
                        for (int k_tile = 1; k_tile < num_k_tiles; ++k_tile) {
                            const int next_buf = buf ^ 1;
                            load_regs_checked(k_tile * BK);
                            compute_tile(buf);
                            store_regs_to_slm(next_buf);
                            sycl::group_barrier(group);
                            buf = next_buf;
                        }

                        compute_tile(buf);
                    }
                } else {
                    // Fully general path: handles arbitrary odd/unaligned M, N, K
                    auto load_tile_scalar = [&](int buf, int k_base) {
                        sycl::half* a_stage = a_slm_ptr + buf * A_STAGE_ELEMS;
                        std::uint32_t* b_stage = b_slm_ptr + buf * B_STAGE_U32;

                        for (int idx = tid; idx < BM * BK; idx += WG_SIZE) {
                            const int r = idx / BK;
                            const int kk = idx % BK;
                            const int gm = m_base + r;
                            const int gk = k_base + kk;
                            a_stage[r * A_STRIDE + kk] =
                                (gm < M && gk < K)
                                    ? A[static_cast<std::size_t>(gm) * K + gk]
                                    : sycl::half(0.0f);
                        }

                        for (int idx = tid; idx < BN * (BK / 2); idx += WG_SIZE) {
                            const int c = idx / (BK / 2);
                            const int kp = idx % (BK / 2);
                            const int gn = n_base + c;
                            const int gk0 = k_base + 2 * kp;
                            const int gk1 = gk0 + 1;
                            const sycl::half h0 =
                                (gn < N && gk0 < K)
                                    ? B[static_cast<std::size_t>(gn) * K + gk0]
                                    : sycl::half(0.0f);
                            const sycl::half h1 =
                                (gn < N && gk1 < K)
                                    ? B[static_cast<std::size_t>(gn) * K + gk1]
                                    : sycl::half(0.0f);
                            const std::uint16_t u0 = sycl::bit_cast<std::uint16_t>(h0);
                            const std::uint16_t u1 = sycl::bit_cast<std::uint16_t>(h1);
                            b_stage[kp * B_STRIDE_U32 + c] =
                                static_cast<std::uint32_t>(u0) |
                                (static_cast<std::uint32_t>(u1) << 16);
                        }
                    };

                    load_tile_scalar(0, 0);
                    sycl::group_barrier(group);

                    int buf = 0;
                    for (int k_tile = 1; k_tile < num_k_tiles; ++k_tile) {
                        const int next_buf = buf ^ 1;
                        compute_tile(buf);
                        load_tile_scalar(next_buf, k_tile * BK);
                        sycl::group_barrier(group);
                        buf = next_buf;
                    }

                    compute_tile(buf);
                }

                // Epilogue: store FP32 accumulators to C
                if (full_mn && c_aligned16) {
                    #pragma unroll
                    for (int tm = 0; tm < TM; ++tm) {
                        #pragma unroll
                        for (int tn = 0; tn < TN; ++tn) {
                            auto c_ptr = sycl::address_space_cast<
                                sycl::access::address_space::global_space,
                                sycl::access::decorated::no>(
                                C + static_cast<std::size_t>(m_base + sg_m_off + tm * 8) * N +
                                (n_base + sg_n_off + tn * 16));
                            sycl_mat::joint_matrix_store(
                                sg, acc[tm][tn], c_ptr, static_cast<std::size_t>(N),
                                sycl_mat::layout::row_major);
                        }
                    }
                } else {
                    // Safely stage each 8x16 accumulator tile through SLM for exact bounds checks
                    sycl::group_barrier(group);
                    float* my_c_slm = c_slm_ptr + sg_id * 128;
                    const int lane = static_cast<int>(sg.get_local_linear_id());

                    #pragma unroll
                    for (int tm = 0; tm < TM; ++tm) {
                        #pragma unroll
                        for (int tn = 0; tn < TN; ++tn) {
                            auto c_slm_mptr = sycl::address_space_cast<
                                sycl::access::address_space::local_space,
                                sycl::access::decorated::no>(my_c_slm);
                            sycl_mat::joint_matrix_store(
                                sg, acc[tm][tn], c_slm_mptr, static_cast<std::size_t>(16),
                                sycl_mat::layout::row_major);
                            sycl::group_barrier(sg);

                            const int c_col = n_base + sg_n_off + tn * 16 + lane;
                            if (c_col < N) {
                                const int row_start = m_base + sg_m_off + tm * 8;
                                #pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const int c_row = row_start + r;
                                    if (c_row < M) {
                                        C[static_cast<std::size_t>(c_row) * N + c_col] =
                                            my_c_slm[r * 16 + lane];
                                    }
                                }
                            }
                            sycl::group_barrier(sg);
                        }
                    }
                }
            });
    });
}

}  // namespace

void launch_fp16_gemm(
    sycl::queue& q,
    const sycl::half* A,
    const sycl::half* B,
    float* C,
    int M,
    int N,
    int K) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }

    const bool aligned_k8 =
        (K % 8 == 0) &&
        ((reinterpret_cast<std::uintptr_t>(A) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(B) & 15u) == 0u);

    if (aligned_k8) {
        const int tiles_128x256 = ((M + 127) / 128) * ((N + 255) / 256);
        const int tiles_128x128 = ((M + 127) / 128) * ((N + 127) / 128);
        const int tiles_64x128 = ((M + 63) / 64) * ((N + 127) / 128);

        if (tiles_128x256 >= 120) {
            launch_tiled_gemm<128, 256, 32, 4, 8, true>(q, A, B, C, M, N, K);
        } else if (tiles_128x128 >= 80) {
            launch_tiled_gemm<128, 128, 32, 4, 4, true>(q, A, B, C, M, N, K);
        } else if (tiles_64x128 >= 40) {
            launch_tiled_gemm<64, 128, 32, 2, 4, true>(q, A, B, C, M, N, K);
        } else {
            launch_tiled_gemm<64, 64, 32, 4, 2, true>(q, A, B, C, M, N, K);
        }
    } else {
        const int tiles_128x128 = ((M + 127) / 128) * ((N + 127) / 128);
        if (tiles_128x128 >= 80) {
            launch_tiled_gemm<128, 128, 32, 4, 4, false>(q, A, B, C, M, N, K);
        } else {
            launch_tiled_gemm<64, 64, 32, 4, 2, false>(q, A, B, C, M, N, K);
        }
    }
}
