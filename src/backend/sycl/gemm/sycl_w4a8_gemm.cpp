// Opt-in W4A8 prefill GEMM on the Xe2 matrix engines (idpas s8 x s4): quantizes x per (row, group) to symmetric int8
// with transposed [groups, m_pad] scales and exact f32 group sums, then multiplies directly against the pack's q4
// nibbles via 2D transposed block loads (u32_k8: 16 features x 64 u4 columns per message) and 2D A loads
// (u16_m32k16v2: 32 rows x 64 int8 columns per message). Weight nibbles are centered (b ^ 0x88888888u -> q - 8 in s4)
// so affine q4 folds b_centered = bias + 8 * scale without mean-cancellation amplification, and symmetric q4 skips
// x_sums entirely.

#include "backend/sycl/core/sycl_xmx.h"
#include "backend/sycl/gemm/sycl_gemm.h"
#include "util/error.h"

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>

namespace xs::sycl_be {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

constexpr int kSg = 16;
constexpr int kMt = 4;       // 32 rows per sub-group
constexpr int kNt = 2;       // 32 columns per sub-group
constexpr int kWm = 4;       // row sub-groups per work-group (128 rows)
constexpr int kWn = 4;       // column sub-groups per work-group (128 columns)
constexpr int kQuantSgs = 8; // sub-groups per work-group in the quantizer

size_t align64(size_t v) {
    return (v + 63) / 64 * 64;
}

int64_t pad32(int64_t m) {
    return (m + 31) / 32 * 32;
}

template <typename X, int G, bool AWQ>
struct QuantA8Kernel {
    const X* x;
    const float* in_scales;
    int8_t* xq;
    float* x_scales;  // [groups, m_pad]
    float* x_sums;    // [groups, m_pad]
    int64_t m, m_pad, k;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t gid = static_cast<int64_t>(it.get_group(0)) * kQuantSgs +
                            static_cast<int64_t>(sg.get_group_linear_id());
        const int64_t groups = k / G;
        if (gid >= m_pad * groups) return;
        const int64_t r = gid / groups;
        const int64_t g = gid % groups;
        if (r >= m) {
            if (lane == 0) {
                x_scales[g * m_pad + r] = 0.0f;
                x_sums[g * m_pad + r] = 0.0f;
            }
            return;
        }
        constexpr int kPerLane = G / kSg;  // 2 (g32), 4 (g64), 8 (g128)
        const int64_t col = g * G + static_cast<int64_t>(lane) * kPerLane;
        const X* src = x + r * k + col;
        float v[kPerLane];
        float amax = 0.0f;
        float sum = 0.0f;
        if constexpr (std::is_same_v<X, float> && kPerLane >= 4) {
            typedef float float4_u __attribute__((ext_vector_type(4), aligned(4)));
#pragma unroll
            for (int c4 = 0; c4 < kPerLane / 4; ++c4) {
                float4_u fv = *reinterpret_cast<const float4_u*>(src + 4 * c4);
                if constexpr (AWQ) fv *= *reinterpret_cast<const float4_u*>(in_scales + col + 4 * c4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[4 * c4 + j] = fv[j];
                    amax = sycl::fmax(amax, sycl::fabs(fv[j]));
                    sum += fv[j];
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < kPerLane; ++j) {
                float fv = static_cast<float>(src[j]);
                if constexpr (AWQ) fv *= in_scales[col + j];
                v[j] = fv;
                amax = sycl::fmax(amax, sycl::fabs(fv));
                sum += fv;
            }
        }
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        const float scale = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        if (lane == 0) {
            x_scales[g * m_pad + r] = scale;
            x_sums[g * m_pad + r] = sum;
        }
        int8_t* dst = xq + r * k + col;
        if constexpr (kPerLane == 8) {
            uint64_t pack = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int qi = sycl::clamp(static_cast<int>(sycl::rint(v[j] * inv)), -127, 127);
                pack |= static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * j);
            }
            *reinterpret_cast<uint64_t*>(dst) = pack;
        } else if constexpr (kPerLane == 4) {
            uint32_t pack = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int qi = sycl::clamp(static_cast<int>(sycl::rint(v[j] * inv)), -127, 127);
                pack |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * j);
            }
            *reinterpret_cast<uint32_t*>(dst) = pack;
        } else {
            uint16_t pack = 0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int qi = sycl::clamp(static_cast<int>(sycl::rint(v[j] * inv)), -127, 127);
                pack |= static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * j);
            }
            *reinterpret_cast<uint16_t*>(dst) = pack;
        }
    }
};

template <QuantCode QC, int G, typename Y, bool ADD>
struct W4A8GemmKernel {
    static constexpr bool kAffine = QC == QuantCode::Q4;
    static constexpr uint32_t kSignFlip = 0x88888888u;

    const int8_t* xq;
    const float* x_scales;  // [groups, m_pad]
    const float* x_sums;    // [groups, m_pad]
    QuantWeight w;
    Y* y;
    int64_t m, m_pad, n, k;
    bool block_y;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    static inline float8_v load_f8(const float* p) {
        const float4_v lo = *reinterpret_cast<const float4_v*>(p);
        const float4_v hi = *reinterpret_cast<const float4_v*>(p + 4);
        return float8_v{lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
    }

    static inline void load_a64(long base, int width_m1, int height_m1, int col16, int r0, short8_v (&a0)[kMt],
                                short8_v (&a1)[kMt]) {
        const ushort64_v v =
            __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(base, width_m1, height_m1, width_m1, int2_v{col16, r0});
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
            ushort8_v u0, u1;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                u0[r] = v[mt * 8 + r];
                u1[r] = v[32 + mt * 8 + r];
            }
            a0[mt] = __builtin_bit_cast(short8_v, u0);
            a1[mt] = __builtin_bit_cast(short8_v, u1);
        }
    }

    static inline void load_b64(long base, int width_m1, int height_m1, int col_dw, int row0, int4_v& b0, int4_v& b1) {
        const uint8_v raw = __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(base, width_m1, height_m1, width_m1,
                                                                                   int2_v{col_dw, row0});
        const uint4_v u0{raw[0] ^ kSignFlip, raw[1] ^ kSignFlip, raw[2] ^ kSignFlip, raw[3] ^ kSignFlip};
        const uint4_v u1{raw[4] ^ kSignFlip, raw[5] ^ kSignFlip, raw[6] ^ kSignFlip, raw[7] ^ kSignFlip};
        b0 = __builtin_bit_cast(int4_v, u0);
        b1 = __builtin_bit_cast(int4_v, u1);
    }

    void fold_group(int64_t g, int64_t r0, int64_t n0, int lane, int64_t groups, const int8_v (&dot)[kMt][kNt],
                    float8_v (&acc)[kMt][kNt]) const {
        float8_v as[kMt], asum[kMt];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
            as[mt] = load_f8(x_scales + g * m_pad + r0 + mt * 8);
            if constexpr (kAffine) asum[mt] = load_f8(x_sums + g * m_pad + r0 + mt * 8);
        }
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
            const int64_t row = n0 + nt * kSg + lane;
            const float ws = row < n ? static_cast<float>(w.scales[row * groups + g]) : 0.0f;
            const float wb = kAffine && row < n ? static_cast<float>(w.biases[row * groups + g]) + 8.0f * ws : 0.0f;
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
                const float8_v df = __builtin_convertvector(dot[mt][nt], float8_v);
                if constexpr (kAffine) {
                    acc[mt][nt] = __builtin_elementwise_fma(
                        df * as[mt], float8_v(ws), __builtin_elementwise_fma(asum[mt], float8_v(wb), acc[mt][nt]));
                } else {
                    acc[mt][nt] = __builtin_elementwise_fma(df * as[mt], float8_v(ws), acc[mt][nt]);
                }
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int sgm = sgid % kWm;
        const int sgn = sgid / kWm;

        constexpr int64_t kWgM = kWm * kMt * 8;
        constexpr int64_t kWgN = kWn * kNt * kSg;
        const int64_t m_blocks = (m + kWgM - 1) / kWgM;
        const int64_t n_blocks = (n + kWgN - 1) / kWgN;
        const auto wg = static_cast<int64_t>(it.get_group(0));
        // L2-friendly 4-block N bands so A and B stay warm across waves
        constexpr int64_t kBand = 4;
        const int64_t band_sz = m_blocks * kBand;
        const int64_t band = wg / band_sz;
        const int64_t rem = wg % band_sz;
        const int64_t band_n = sycl::min<int64_t>(kBand, n_blocks - band * kBand);
        const int64_t nb = band * kBand + rem % band_n;
        const int64_t mb = rem / band_n;

        const int64_t r0 = mb * kWgM + static_cast<int64_t>(sgm) * (kMt * 8);
        const int64_t n0 = nb * kWgN + static_cast<int64_t>(sgn) * (kNt * kSg);
        if (r0 >= m || n0 >= n) return;

        const int64_t groups = k / G;
        const int a_w = static_cast<int>(k) - 1;
        const int a_h = static_cast<int>(m) - 1;
        const auto base_a = reinterpret_cast<long>(xq);
        const int b_w = static_cast<int>(k / 2) - 1;
        const int b_h = static_cast<int>(n) - 1;
        const auto base_b = reinterpret_cast<long>(w.codes);

        float8_v acc[kMt][kNt];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) acc[mt][nt] = 0.0f;

        if constexpr (G == 128) {
            for (int64_t kk = 0; kk < k; kk += 128) {
                int8_v dot[kMt][kNt];
#pragma unroll
                for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
                    for (int nt = 0; nt < kNt; ++nt) dot[mt][nt] = 0;
#pragma unroll
                for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    const int64_t kh = kk + half_idx * 64;
                    short8_v a0[kMt], a1[kMt];
                    load_a64(base_a, a_w, a_h, static_cast<int>(kh / 2), static_cast<int>(r0), a0, a1);
#pragma unroll
                    for (int nt = 0; nt < kNt; ++nt) {
                        int4_v b0, b1;
                        load_b64(base_b, b_w, b_h, static_cast<int>(kh / 8), static_cast<int>(n0 + nt * kSg), b0, b1);
#pragma unroll
                        for (int mt = 0; mt < kMt; ++mt) {
                            dot[mt][nt] = __builtin_IB_sub_group16_idpas_s8_s4_8_8(dot[mt][nt], a0[mt], b0);
                            dot[mt][nt] = __builtin_IB_sub_group16_idpas_s8_s4_8_8(dot[mt][nt], a1[mt], b1);
                        }
                    }
                }
                fold_group(kk >> 7, r0, n0, lane, groups, dot, acc);
            }
        } else {  // G == 64
            for (int64_t kk = 0; kk < k; kk += 64) {
                int8_v dot[kMt][kNt];
                short8_v a0[kMt], a1[kMt];
                load_a64(base_a, a_w, a_h, static_cast<int>(kk / 2), static_cast<int>(r0), a0, a1);
#pragma unroll
                for (int nt = 0; nt < kNt; ++nt) {
                    int4_v b0, b1;
                    load_b64(base_b, b_w, b_h, static_cast<int>(kk / 8), static_cast<int>(n0 + nt * kSg), b0, b1);
#pragma unroll
                    for (int mt = 0; mt < kMt; ++mt) {
                        const int8_v z = 0;
                        dot[mt][nt] = __builtin_IB_sub_group16_idpas_s8_s4_8_8(z, a0[mt], b0);
                        dot[mt][nt] = __builtin_IB_sub_group16_idpas_s8_s4_8_8(dot[mt][nt], a1[mt], b1);
                    }
                }
                fold_group(kk >> 6, r0, n0, lane, groups, dot, acc);
            }
        }

        if (!ADD && block_y) {
            const int y_w = static_cast<int>(n * static_cast<int64_t>(sizeof(Y))) - 1;
            const int y_h = static_cast<int>(m) - 1;
            const auto base_y = reinterpret_cast<long>(y);
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
                const int yr = static_cast<int>(r0 + mt * 8);
#pragma unroll
                for (int nt = 0; nt < kNt; ++nt) {
                    const int yc = static_cast<int>(n0 + nt * kSg);
                    if constexpr (std::is_same_v<Y, float>) {
                        __builtin_IB_subgroup_block_write_flat_u32_m8k16v1(
                            base_y, y_w, y_h, y_w, int2_v{yc, yr}, __builtin_bit_cast(uint8_v, acc[mt][nt]));
                    } else {
                        ushort8_v h8;
#pragma unroll
                        for (int r = 0; r < 8; ++r) h8[r] = sycl::bit_cast<uint16_t>(static_cast<half>(acc[mt][nt][r]));
                        __builtin_IB_subgroup_block_write_flat_u16_m8k16v1(base_y, y_w, y_h, y_w, int2_v{yc, yr}, h8);
                    }
                }
            }
            return;
        }
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int64_t rr = r0 + mt * 8 + r;
                if (rr >= m) continue;
#pragma unroll
                for (int nt = 0; nt < kNt; ++nt) {
                    const int64_t cc = n0 + nt * kSg + lane;
                    if (cc >= n) continue;
                    if constexpr (ADD) {
                        y[rr * n + cc] += acc[mt][nt][r];
                    } else {
                        y[rr * n + cc] = static_cast<Y>(acc[mt][nt][r]);
                    }
                }
            }
        }
    }
};

template <typename X, int G>
void launch_quant_a8(sycl::queue& q, const X* x, const float* in_scales, int8_t* xq, float* x_scales, float* x_sums,
                     int64_t m, int64_t m_pad, int64_t k) {
    const int64_t total_sgs = m_pad * (k / G);
    const size_t wgs = static_cast<size_t>((total_sgs + kQuantSgs - 1) / kQuantSgs);
    constexpr size_t local = kQuantSgs * kSg;
    if (in_scales != nullptr) {
        syclex::nd_launch(q, sycl::nd_range<1>(wgs * local, local),
                          QuantA8Kernel<X, G, true>{x, in_scales, xq, x_scales, x_sums, m, m_pad, k});
    } else {
        syclex::nd_launch(q, sycl::nd_range<1>(wgs * local, local),
                          QuantA8Kernel<X, G, false>{x, nullptr, xq, x_scales, x_sums, m, m_pad, k});
    }
}

template <QuantCode QC, int G, typename Y, bool ADD>
void launch_w4a8_gemm(sycl::queue& q, const int8_t* xq, const float* x_scales, const float* x_sums,
                      const QuantWeight& w, Y* y, int64_t m, int64_t m_pad, int64_t n, int64_t k) {
    constexpr int64_t kWgM = kWm * kMt * 8;
    constexpr int64_t kWgN = kWn * kNt * kSg;
    const int64_t m_blocks = (m + kWgM - 1) / kWgM;
    const int64_t n_blocks = (n + kWgN - 1) / kWgN;
    const size_t wgs = static_cast<size_t>(m_blocks * n_blocks);
    constexpr size_t local = kWm * kWn * kSg;
    const bool block_y = block_load_aligned(y) && (n * static_cast<int64_t>(sizeof(Y))) % 64 == 0 &&
                         n * static_cast<int64_t>(sizeof(Y)) < (int64_t{1} << 24);
    syclex::nd_launch(q, sycl::nd_range<1>(wgs * local, local),
                      W4A8GemmKernel<QC, G, Y, ADD>{xq, x_scales, x_sums, w, y, m, m_pad, n, k, block_y});
}

template <typename F>
void dispatch_q4_group(const QuantWeight& w, F&& f) {
    const auto by_group = [&]<QuantCode QC>() {
        if (w.group == 64) return f.template operator()<QC, 64>();
        return f.template operator()<QC, 128>();
    };
    if (w.biases != nullptr) {
        by_group.template operator()<QuantCode::Q4>();
    } else {
        by_group.template operator()<QuantCode::Q4Sym>();
    }
}

}  // namespace

bool w4a8_gemm_fits(int64_t m, int64_t n, int64_t k, const QuantWeight& w) {
    const auto aligned = [](const void* p, uintptr_t a) { return reinterpret_cast<uintptr_t>(p) % a == 0; };
    // Group 32 keeps the f16 tiled path (four times as many scale/bias folds per K column).
    return w.q4 && w.block == nullptr && m > 0 && n > 0 && n % kSg == 0 && k >= 128 && k % 128 == 0 &&
           (w.group == 64 || w.group == 128) && aligned(w.codes, 64) && aligned(w.input_scales, 16) &&
           k / 2 < (int64_t{1} << 24) && m < (int64_t{1} << 24);
}

size_t w4a8_gemm_scratch(int64_t m, int64_t k, int64_t group) {
    const int64_t m_pad = pad32(m);
    const int64_t groups = k / group;
    return align64(static_cast<size_t>(m * k)) + 2 * align64(static_cast<size_t>(groups * m_pad) * sizeof(float));
}

template <typename X, typename Y>
void w4a8_gemm(sycl::queue& q, const X* x, const QuantWeight& w, Y* y, int64_t m, int64_t n, int64_t k, void* scratch,
               bool add) {
    XS_CHECK(w4a8_gemm_fits(m, n, k, w) && reinterpret_cast<uintptr_t>(scratch) % 64 == 0,
             "sycl w4a8_gemm: shape [", m, ", ", n, ", ", k, "] group ", w.group);
    const int64_t m_pad = pad32(m);
    const int64_t groups = k / w.group;
    char* base = static_cast<char*>(scratch);
    auto* xq = reinterpret_cast<int8_t*>(base);
    const size_t xq_bytes = align64(static_cast<size_t>(m * k));
    const size_t sc_bytes = align64(static_cast<size_t>(groups * m_pad) * sizeof(float));
    auto* x_scales = reinterpret_cast<float*>(base + xq_bytes);
    auto* x_sums = reinterpret_cast<float*>(base + xq_bytes + sc_bytes);
    dispatch_q4_group(w, [&]<QuantCode QC, int G>() {
        launch_quant_a8<X, G>(q, x, w.input_scales, xq, x_scales, x_sums, m, m_pad, k);
        if (add) {
            if constexpr (std::is_same_v<Y, float>) {
                launch_w4a8_gemm<QC, G, float, true>(q, xq, x_scales, x_sums, w, y, m, m_pad, n, k);
            } else {
                fail("sycl w4a8_gemm: adding into f16 y");
            }
        } else {
            launch_w4a8_gemm<QC, G, Y, false>(q, xq, x_scales, x_sums, w, y, m, m_pad, n, k);
        }
    });
}

template <typename X, typename Y>
void w4a8_gemm_parts(sycl::queue& q, const X* x, const QuantPart<Y>* parts, int count, int64_t m, int64_t k,
                     void* scratch) {
    XS_CHECK(count >= 1 && count <= kQuantGemvParts && reinterpret_cast<uintptr_t>(scratch) % 64 == 0,
             "sycl w4a8_gemm_parts: invalid count or scratch alignment");
    const QuantWeight& w0 = parts[0].w;
    const int64_t m_pad = pad32(m);
    const int64_t groups = k / w0.group;
    char* base = static_cast<char*>(scratch);
    auto* xq = reinterpret_cast<int8_t*>(base);
    const size_t xq_bytes = align64(static_cast<size_t>(m * k));
    const size_t sc_bytes = align64(static_cast<size_t>(groups * m_pad) * sizeof(float));
    auto* x_scales = reinterpret_cast<float*>(base + xq_bytes);
    auto* x_sums = reinterpret_cast<float*>(base + xq_bytes + sc_bytes);
    // Quantize x once when all parts have no AWQ input scales; otherwise quantize per part.
    bool shared_x = true;
    for (int j = 0; j < count; ++j) {
        if (parts[j].w.input_scales != nullptr) shared_x = false;
    }
    if (shared_x) {
        dispatch_q4_group(w0, [&]<QuantCode QC, int G>() {
            launch_quant_a8<X, G>(q, x, nullptr, xq, x_scales, x_sums, m, m_pad, k);
        });
    }
    for (int j = 0; j < count; ++j) {
        const QuantPart<Y>& p = parts[j];
        dispatch_q4_group(p.w, [&]<QuantCode QC, int G>() {
            if (!shared_x) launch_quant_a8<X, G>(q, x, p.w.input_scales, xq, x_scales, x_sums, m, m_pad, k);
            launch_w4a8_gemm<QC, G, Y, false>(q, xq, x_scales, x_sums, p.w, p.y, m, m_pad, p.n, k);
        });
    }
}

template void w4a8_gemm<float, float>(sycl::queue&, const float*, const QuantWeight&, float*, int64_t, int64_t, int64_t,
                                      void*, bool);
template void w4a8_gemm<half, float>(sycl::queue&, const half*, const QuantWeight&, float*, int64_t, int64_t, int64_t,
                                     void*, bool);
template void w4a8_gemm<float, half>(sycl::queue&, const float*, const QuantWeight&, half*, int64_t, int64_t, int64_t,
                                     void*, bool);
template void w4a8_gemm<half, half>(sycl::queue&, const half*, const QuantWeight&, half*, int64_t, int64_t, int64_t,
                                    void*, bool);
template void w4a8_gemm_parts<float, float>(sycl::queue&, const float*, const QuantPart<float>*, int, int64_t, int64_t,
                                            void*);
template void w4a8_gemm_parts<half, float>(sycl::queue&, const half*, const QuantPart<float>*, int, int64_t, int64_t,
                                           void*);
template void w4a8_gemm_parts<float, half>(sycl::queue&, const float*, const QuantPart<half>*, int, int64_t, int64_t,
                                           void*);
template void w4a8_gemm_parts<half, half>(sycl::queue&, const half*, const QuantPart<half>*, int, int64_t, int64_t,
                                          void*);

}  // namespace xs::sycl_be
