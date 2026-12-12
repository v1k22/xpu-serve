#include "kernel_api.hpp"
#include <cmath>
#include <cstdint>
#include <algorithm>

namespace {
constexpr double kPio2 = 1.57079632679489661923;
constexpr float kP1 = static_cast<float>(kPio2);
constexpr float kP2 = static_cast<float>(kPio2 - static_cast<double>(kP1));
constexpr float kP3 = static_cast<float>(kPio2 - static_cast<double>(kP1) -
                                         static_cast<double>(kP2));
constexpr float kTwoOverPi = 0.63661977236758134f;

// angle is the float32-rounded product (matches the specification's
// float(position) * inv_freq); reduce it accurately and take sin/cos.
inline void accurate_sincos(float angle, float& cs, float& sn) {
    float kf = sycl::rint(angle * kTwoOverPi);
    float r = sycl::fma(-kf, kP1, angle);
    r = sycl::fma(-kf, kP2, r);
    r = sycl::fma(-kf, kP3, r);
    int ki = static_cast<int>(kf);
    float s = sycl::sin(r);
    float c = sycl::cos(r);
    switch (ki & 3) {
        case 0: cs = c;  sn = s;  break;
        case 1: cs = -s; sn = c;  break;
        case 2: cs = -c; sn = -s; break;
        default: cs = s; sn = -c; break;
    }
}
}  // namespace

void launch_rope(
    sycl::queue& q,
    const float* x,
    const int32_t* positions,
    const float* inv_freq,
    float* y,
    int tokens,
    int heads,
    int dim,
    int rotary,
    int sections,
    const int32_t* pair_axes,
    bool interleaved) {
    if (tokens <= 0 || heads <= 0 || dim <= 0) return;

    const int row = heads * dim;
    const int wg = row >= 2048 ? 256 : (row >= 512 ? 128 : 64);
    const int pairs = rotary / 2;
    const bool has_axes = (pair_axes != nullptr);
    const int width = has_axes ? rotary : (sections > 0 ? rotary / sections : 0);
    const int half_w = has_axes ? pairs : width / 2;
    const int inter = interleaved ? 1 : 0;
    const int sd = wg % dim;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> tc(sycl::range<1>(dim), cgh);
        sycl::local_accessor<float, 1> ts(sycl::range<1>(dim), cgh);
        sycl::local_accessor<int, 1> to(sycl::range<1>(dim), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)tokens * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> it) {
                const int t = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));

                // tail columns
                for (int d = rotary + lid; d < dim; d += wg) {
                    tc[d] = 1.0f;
                    ts[d] = 0.0f;
                    to[d] = 0;
                }
                // rotated pairs
                for (int j = lid; j < pairs; j += wg) {
                    int sec, c0, axis;
                    if (has_axes) {
                        sec = 0; c0 = j; axis = pair_axes[j];
                    } else {
                        sec = j / half_w;
                        c0 = j - sec * half_w;
                        axis = sec;
                    }
                    int lo, hi;
                    if (inter) {
                        lo = sec * width + 2 * c0;
                        hi = lo + 1;
                    } else {
                        lo = sec * width + c0;
                        hi = lo + half_w;
                    }
                    float p = static_cast<float>(positions[(size_t)t * sections + axis]);
                    float angle = p * inv_freq[c0];
                    float cs, sn;
                    accurate_sincos(angle, cs, sn);
                    tc[lo] = cs;  ts[lo] = -sn; to[lo] = hi - lo;
                    tc[hi] = cs;  ts[hi] = sn;  to[hi] = lo - hi;
                }
                it.barrier(sycl::access::fence_space::local_space);

                const size_t base = (size_t)t * row;
                const float* xr = x + base;
                float* yr = y + base;
                int d = lid % dim;
                for (int idx = lid; idx < row; idx += wg) {
                    int off = to[d];
                    float v = xr[idx];
                    if (off == 0) {
                        yr[idx] = v;
                    } else {
                        float o = xr[idx + off];
                        yr[idx] = sycl::fma(v, tc[d], o * ts[d]);
                    }
                    d += sd;
                    if (d >= dim) d -= dim;
                }
            });
    });
}
