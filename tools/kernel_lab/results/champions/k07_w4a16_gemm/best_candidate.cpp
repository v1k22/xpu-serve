#include "kernel_api.hpp"
#include <cstdint>

namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;

constexpr int KT = 32;   // K tile (divides every allowed group size)
constexpr int BN = 64;   // WG tile along N

template <int SGM>
void run_kernel(sycl::queue& q,
                const sycl::half* x,
                const uint8_t* codes,
                const sycl::half* scales,
                const sycl::half* biases,
                float* y,
                int M, int N, int K, int group) {
    constexpr int BM = 32 * SGM;
    constexpr int NSG = SGM * 2;
    constexpr int THREADS = NSG * 16;
    constexpr int BPT = 1024 / THREADS;   // weight bytes per thread per k-tile (16 or 8)
    constexpr int WPT = BPT / 4;          // 32-bit words per thread
    constexpr int A_BUF = BM * KT;        // halves per A buffer
    constexpr int B_BUF = KT * BN;        // halves per B buffer (packed)

    const int mTiles = (M + BM - 1) / BM;
    const int nTiles = (N + BN - 1) / BN;
    const int ng = K / group;
    const int nk = K / KT;
    const bool has_bias = (biases != nullptr);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> As(sycl::range<1>(2 * A_BUF), h);
        sycl::local_accessor<sycl::half, 1> Bs(sycl::range<1>(2 * B_BUF), h);
        sycl::local_accessor<float, 1> Cs(sycl::range<1>(NSG * 128), h);

        sycl::nd_range<2> ndr(sycl::range<2>(nTiles, (size_t)mTiles * THREADS),
                              sycl::range<2>(1, THREADS));

        h.parallel_for(ndr, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int lid = (int)it.get_local_id(1);
            const int sgid = lid >> 4;
            const int lane = (int)sg.get_local_id()[0];
            const int sgm = sgid >> 1;
            const int sgn = sgid & 1;
            const int nt = (int)it.get_group(0);
            const int mt = (int)it.get_group(1);
            const int m0 = mt * BM;
            const int n0 = nt * BN;

            auto Ap = As.get_multi_ptr<sycl::access::decorated::no>();
            auto Bp = Bs.get_multi_ptr<sycl::access::decorated::no>();
            auto Cp = Cs.get_multi_ptr<sycl::access::decorated::no>();
            sycl::half* Araw = Ap.get();
            sycl::half* Braw = Bp.get();

            mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, 8, 16> tc[4][2];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 2; j++)
                    mx::joint_matrix_fill(sg, tc[i][j], 0.0f);

            auto load_tile = [&](int kt, int buf) {
                const int k0 = kt * KT;
                // ---- A tile: BM rows x 32 halves, 16B chunks ----
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int c = lid + i * THREADS;
                    const int row = c >> 2;
                    const int part = c & 3;
                    const int gm = m0 + row;
                    uint32_t* dst = reinterpret_cast<uint32_t*>(
                        Araw + buf * A_BUF + row * KT + part * 8);
                    if (gm < M) {
                        const sycl::uint4 v = *reinterpret_cast<const sycl::uint4*>(
                            x + (size_t)gm * K + k0 + part * 8);
                        dst[0] = v.x();
                        dst[1] = v.y();
                        dst[2] = v.z();
                        dst[3] = v.w();
                    } else {
                        dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
                    }
                }
                // ---- B tile: dequantize, store VNNI-packed ----
                {
                    const int row = lid & 63;
                    const int part = lid >> 6;
                    const int n = n0 + row;
                    uint32_t* dstb = reinterpret_cast<uint32_t*>(Braw + buf * B_BUF);
                    if (n < N) {
                        const int gidx = n * ng + k0 / group;
                        const float s = (float)scales[gidx];
                        const float b = has_bias ? (float)biases[gidx] : -8.0f * s;
                        const uint32_t* src = reinterpret_cast<const uint32_t*>(
                            codes + (size_t)n * (K >> 1) + (size_t)kt * 16 + part * BPT);
#pragma unroll
                        for (int wi = 0; wi < WPT; wi++) {
                            const uint32_t w = src[wi];
#pragma unroll
                            for (int bi = 0; bi < 4; bi++) {
                                const uint32_t byte = (w >> (8 * bi)) & 0xFFu;
                                const float q0 = (float)(byte & 0xFu);
                                const float q1 = (float)(byte >> 4);
                                const sycl::half h0 = sycl::half(sycl::fma(s, q0, b));
                                const sycl::half h1 = sycl::half(sycl::fma(s, q1, b));
                                const uint32_t lo = sycl::bit_cast<uint16_t>(h0);
                                const uint32_t hi = sycl::bit_cast<uint16_t>(h1);
                                const int jb = part * BPT + wi * 4 + bi;
                                // halves index: jb*(BN*2) + row*2 -> uint32 index
                                dstb[jb * BN + row] = lo | (hi << 16);
                            }
                        }
                    } else {
#pragma unroll
                        for (int jb = 0; jb < BPT; jb++)
                            dstb[(part * BPT + jb) * BN + row] = 0u;
                    }
                }
            };

            load_tile(0, 0);
            sycl::group_barrier(it.get_group());

            for (int kt = 0; kt < nk; kt++) {
                const int cur = kt & 1;
                if (kt + 1 < nk) load_tile(kt + 1, cur ^ 1);

#pragma unroll
                for (int kk = 0; kk < 2; kk++) {
                    mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, 8, 16,
                                     mx::layout::row_major> ta[4];
                    mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, 16, 16,
                                     mx::layout::ext_intel_packed> tb[2];
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        mx::joint_matrix_load(
                            sg, ta[i],
                            Ap + (cur * A_BUF + (sgm * 32 + i * 8) * KT + kk * 16),
                            KT);
                    }
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        mx::joint_matrix_load(
                            sg, tb[j],
                            Bp + (cur * B_BUF + (kk * 8) * (BN * 2) + (sgn * 32 + j * 16) * 2),
                            BN * 2);
                    }
#pragma unroll
                    for (int i = 0; i < 4; i++)
#pragma unroll
                        for (int j = 0; j < 2; j++)
                            mx::joint_matrix_mad(sg, tc[i][j], ta[i], tb[j], tc[i][j]);
                }
                sycl::group_barrier(it.get_group());
            }

            // ---- Epilogue: stage through SLM, bounds-checked store ----
            float* Craw = Cp.get() + sgid * 128;
#pragma unroll
            for (int i = 0; i < 4; i++) {
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    mx::joint_matrix_store(sg, tc[i][j], Cp + sgid * 128, 16,
                                           mx::layout::row_major);
                    sycl::group_barrier(sg);
                    const int gn = n0 + sgn * 32 + j * 16 + lane;
#pragma unroll
                    for (int r = 0; r < 8; r++) {
                        const int gm = m0 + sgm * 32 + i * 8 + r;
                        if (gm < M && gn < N)
                            y[(size_t)gm * N + gn] = Craw[r * 16 + lane];
                    }
                    sycl::group_barrier(sg);
                }
            }
        });
    });
}

} // namespace

void launch_w4a16_gemm(
    sycl::queue& q,
    const sycl::half* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    int M,
    int N,
    int K,
    int group) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M <= 64) {
        run_kernel<2>(q, x, codes, scales, biases, y, M, N, K, group);
    } else {
        run_kernel<4>(q, x, codes, scales, biases, y, M, N, K, group);
    }
}
