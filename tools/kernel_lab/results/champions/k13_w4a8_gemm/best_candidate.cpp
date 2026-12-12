#include "kernel_api.hpp"
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstddef>

namespace {

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int KSTEP = 32;
constexpr int SLM_STRIDE = 36;  // padded row stride (bytes)
constexpr int WG_THREADS = 256;

}  // namespace

void launch_w4a8_gemm(
    sycl::queue& q,
    const float* x,
    const uint8_t* codes,
    const sycl::half* scales,
    const sycl::half* biases,
    float* y,
    void* scratch,
    size_t scratch_bytes,
    int M,
    int N,
    int K,
    int group_size) {
  (void)scratch_bytes;
  const int G = group_size;
  const int KG = K / G;
  const int Mp = (M + 31) / 32 * 32;

  // Scratch layout: xq [M,K] int8 | x_scales [KG, Mp] f32 | x_sums [KG, Mp] f32
  uint8_t* base = reinterpret_cast<uint8_t*>(scratch);
  size_t xq_bytes = (size_t)M * (size_t)K;
  size_t off1 = (xq_bytes + 63) / 64 * 64;
  size_t sc_bytes = (size_t)KG * (size_t)Mp * sizeof(float);
  size_t off2 = off1 + (sc_bytes + 63) / 64 * 64;
  int8_t* xq = reinterpret_cast<int8_t*>(base);
  float* xscale = reinterpret_cast<float*>(base + off1);
  float* xsum = reinterpret_cast<float*>(base + off2);

  // ---------------- Stage 1: quantization ----------------
  {
    const size_t total_sg = (size_t)M * (size_t)KG;
    const size_t sg_per_wg = 4;
    const size_t n_wg = (total_sg + sg_per_wg - 1) / sg_per_wg;
    q.submit([&](sycl::handler& h) {
      h.parallel_for(
          sycl::nd_range<1>(n_wg * sg_per_wg * 16, sg_per_wg * 16),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            sycl::sub_group sg = it.get_sub_group();
            const size_t sgid = it.get_global_id(0) / 16;
            if (sgid >= total_sg) return;
            const int lane = (int)sg.get_local_id()[0];
            const int r = (int)(sgid / (size_t)KG);
            const int g = (int)(sgid % (size_t)KG);
            const size_t b = (size_t)r * K + (size_t)g * G;
            const int nper = G / 16;
            float v[8];
            float amax = 0.f, s = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              if (i < nper) {
                float t = x[b + lane + 16 * i];
                v[i] = t;
                amax = sycl::fmax(amax, sycl::fabs(t));
                s += t;
              } else {
                v[i] = 0.f;
              }
            }
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            const float sc = amax / 127.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              if (i < nper) {
                int qv = 0;
                if (amax != 0.f) {
                  float f = sycl::rint(v[i] / sc);
                  f = sycl::fmin(sycl::fmax(f, -127.f), 127.f);
                  qv = (int)f;
                }
                xq[b + lane + 16 * i] = (int8_t)qv;
              }
            }
            if (lane == 0) {
              xscale[(size_t)g * Mp + r] = sc;
              xsum[(size_t)g * Mp + r] = s;
            }
          });
    });
  }

  // ---------------- Stage 2: GEMM ----------------
  {
    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = (N + BN - 1) / BN;
    const size_t total_tiles = (size_t)tiles_m * tiles_n;
    const int has_bias = (biases != nullptr) ? 1 : 0;
    const int half_K = K / 2;

    q.submit([&](sycl::handler& h) {
      sycl::local_accessor<int8_t, 1> xs_slm(sycl::range<1>(BM * SLM_STRIDE), h);
      sycl::local_accessor<int8_t, 1> ws_slm(sycl::range<1>(BN * SLM_STRIDE), h);
      h.parallel_for(
          sycl::nd_range<1>(total_tiles * WG_THREADS, WG_THREADS),
          [=](sycl::nd_item<1> it) {
            const int lid = (int)it.get_local_id(0);
            const int pid = (int)it.get_group(0);
            // L2-friendly swizzle
            constexpr int GROUP_M = 8;
            const int npg = GROUP_M * tiles_n;
            const int gid = pid / npg;
            const int first_m = gid * GROUP_M;
            int gsz = tiles_m - first_m;
            if (gsz > GROUP_M) gsz = GROUP_M;
            const int in_g = pid % npg;
            const int pid_m = first_m + in_g % gsz;
            const int pid_n = in_g / gsz;
            const int m0 = pid_m * BM;
            const int n0 = pid_n * BN;

            const int tx = lid & 15;
            const int ty = lid >> 4;

            // load mapping
            const int lrow = lid >> 2;   // 0..63
            const int lpart = lid & 3;   // 0..3

            float acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
              for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

            const int steps = G / KSTEP;

            for (int g = 0; g < KG; ++g) {
              int dot[4][4];
#pragma unroll
              for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) dot[i][j] = 0;

              for (int s = 0; s < steps; ++s) {
                const int kk = g * G + s * KSTEP;
                // load activations: 8 bytes per thread
                {
                  const int r = m0 + lrow;
                  int8_t* dst = &xs_slm[lrow * SLM_STRIDE + lpart * 8];
                  if (r < M) {
                    const uint64_t* p = reinterpret_cast<const uint64_t*>(
                        xq + (size_t)r * K + kk + lpart * 8);
                    uint64_t w = *p;
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                      dst[i] = (int8_t)((w >> (8 * i)) & 0xFF);
                  } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = 0;
                  }
                }
                // load + unpack weights: 4 bytes -> 8 values
                {
                  const int n = n0 + lrow;
                  int8_t* dst = &ws_slm[lrow * SLM_STRIDE + lpart * 8];
                  if (n < N) {
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(
                        codes + (size_t)n * half_K + (kk >> 1) + lpart * 4);
                    uint32_t w = *p;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                      int bb = (int)((w >> (8 * i)) & 0xFF);
                      dst[2 * i] = (int8_t)((bb & 0xF) - 8);
                      dst[2 * i + 1] = (int8_t)(((bb >> 4) & 0xF) - 8);
                    }
                  } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = 0;
                  }
                }
                it.barrier(sycl::access::fence_space::local_space);

#pragma unroll 8
                for (int k = 0; k < KSTEP; ++k) {
                  int a[4], b[4];
#pragma unroll
                  for (int i = 0; i < 4; ++i)
                    a[i] = (int)xs_slm[(ty * 4 + i) * SLM_STRIDE + k];
#pragma unroll
                  for (int j = 0; j < 4; ++j)
                    b[j] = (int)ws_slm[(tx + 16 * j) * SLM_STRIDE + k];
#pragma unroll
                  for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) dot[i][j] += a[i] * b[j];
                }
                it.barrier(sycl::access::fence_space::local_space);
              }

              // fold group results
              float xsc[4], xsm[4], wsc[4], wbc[4];
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                const int r = m0 + ty * 4 + i;
                if (r < M) {
                  xsc[i] = xscale[(size_t)g * Mp + r];
                  xsm[i] = xsum[(size_t)g * Mp + r];
                } else {
                  xsc[i] = 0.f;
                  xsm[i] = 0.f;
                }
              }
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const int n = n0 + tx + 16 * j;
                if (n < N) {
                  const float sc = (float)scales[(size_t)n * KG + g];
                  wsc[j] = sc;
                  wbc[j] = has_bias
                               ? ((float)biases[(size_t)n * KG + g] + 8.0f * sc)
                               : 0.0f;
                } else {
                  wsc[j] = 0.f;
                  wbc[j] = 0.f;
                }
              }
#pragma unroll
              for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                  acc[i][j] += (xsc[i] * wsc[j]) * (float)dot[i][j] +
                               xsm[i] * wbc[j];
            }

#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const int r = m0 + ty * 4 + i;
              if (r < M) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  const int n = n0 + tx + 16 * j;
                  if (n < N) y[(size_t)r * N + n] = acc[i][j];
                }
              }
            }
          });
    });
  }
}
