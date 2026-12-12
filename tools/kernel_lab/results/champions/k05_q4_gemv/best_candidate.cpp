#include "kernel_api.hpp"
#include <cstdint>

namespace {

constexpr int SGS = 16;
constexpr int RPS = 4;   // rows per sub-group
constexpr int WG_SG = 4; // sub-groups per work-group

template <int M>
void run(sycl::queue& q, const float* x, const uint8_t* codes,
         const sycl::half* scales, const sycl::half* biases, float* y,
         int N, int K, int group) {
  const int nsg = (N + RPS - 1) / RPS;
  const int nwg = (nsg + WG_SG - 1) / WG_SG;
  const int nchunks = K / 32;
  const int gps = K / group;
  int gshift = 0;
  while ((32 << gshift) < group) ++gshift;
  const bool affine = (biases != nullptr);

  q.submit([&](sycl::handler& h) {
    h.parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t)nwg * WG_SG * SGS),
                          sycl::range<1>(WG_SG * SGS)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          auto sg = it.get_sub_group();
          const int lane = (int)sg.get_local_id()[0];
          const int sgid = (int)(it.get_global_id(0) / SGS);
          const int row0 = sgid * RPS;

          const sycl::vec<uint32_t, 4>* wp[RPS];
          const sycl::half* sp[RPS];
          const sycl::half* bp[RPS];
          for (int r = 0; r < RPS; ++r) {
            int row = row0 + r;
            if (row > N - 1) row = N - 1;
            wp[r] = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(
                codes + (size_t)row * (size_t)(K / 2));
            sp[r] = scales + (size_t)row * gps;
            bp[r] = affine ? (biases + (size_t)row * gps) : nullptr;
          }

          float acc[RPS][M];
#pragma unroll
          for (int r = 0; r < RPS; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m) acc[r][m] = 0.f;

          for (int c = lane; c < nchunks; c += SGS) {
            const int g = c >> gshift;
            sycl::vec<uint32_t, 4> wv[RPS];
            float sc[RPS], bi[RPS];
#pragma unroll
            for (int r = 0; r < RPS; ++r) {
              wv[r] = wp[r][c];
              sc[r] = static_cast<float>(sp[r][g]);
              bi[r] = affine ? static_cast<float>(bp[r][g]) : -8.0f * sc[r];
            }
            float dot[RPS][M];
            float sx[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
              sx[m] = 0.f;
#pragma unroll
              for (int r = 0; r < RPS; ++r) dot[r][m] = 0.f;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              uint32_t w[RPS];
#pragma unroll
              for (int r = 0; r < RPS; ++r) w[r] = wv[r][j];
#pragma unroll
              for (int m = 0; m < M; ++m) {
                const sycl::vec<float, 4>* xp =
                    reinterpret_cast<const sycl::vec<float, 4>*>(
                        x + (size_t)m * K + (size_t)c * 32 + j * 8);
                sycl::vec<float, 4> a = xp[0];
                sycl::vec<float, 4> b = xp[1];
                float xv[8] = {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
                float s = 0.f;
#pragma unroll
                for (int t = 0; t < 8; ++t) s += xv[t];
                sx[m] += s;
#pragma unroll
                for (int r = 0; r < RPS; ++r) {
                  float d = 0.f;
#pragma unroll
                  for (int t = 0; t < 8; ++t) {
                    float qf = static_cast<float>((w[r] >> (4 * t)) & 0xFu);
                    d = sycl::fma(qf, xv[t], d);
                  }
                  dot[r][m] += d;
                }
              }
            }
#pragma unroll
            for (int r = 0; r < RPS; ++r)
#pragma unroll
              for (int m = 0; m < M; ++m)
                acc[r][m] += sc[r] * dot[r][m] + bi[r] * sx[m];
          }

#pragma unroll
          for (int r = 0; r < RPS; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
              float v = sycl::reduce_over_group(sg, acc[r][m],
                                                sycl::plus<float>());
              if (lane == 0 && (row0 + r) < N)
                y[(size_t)m * N + row0 + r] = v;
            }
          }
        });
  });
}

}  // namespace

void launch_q4_gemv(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    int M,
    int N,
    int K,
    int group) {
  switch (M) {
    case 1: run<1>(q, x, codes, scales, biases, y, N, K, group); break;
    case 2: run<2>(q, x, codes, scales, biases, y, N, K, group); break;
    case 3: run<3>(q, x, codes, scales, biases, y, N, K, group); break;
    case 4: run<4>(q, x, codes, scales, biases, y, N, K, group); break;
    case 5: run<5>(q, x, codes, scales, biases, y, N, K, group); break;
    case 6: run<6>(q, x, codes, scales, biases, y, N, K, group); break;
    case 7: run<7>(q, x, codes, scales, biases, y, N, K, group); break;
    default: run<8>(q, x, codes, scales, biases, y, N, K, group); break;
  }
}
