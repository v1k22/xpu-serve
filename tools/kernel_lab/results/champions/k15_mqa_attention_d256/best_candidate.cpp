#include "kernel_api.hpp"
#include "xmx_intrinsics.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#include <sycl/sycl.hpp>

namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

using klab_xmx::float8_v;
using klab_xmx::h2_v;
using klab_xmx::int2_v;
using klab_xmx::int8_v;
using klab_xmx::short8_v;
using klab_xmx::uint16_v;
using klab_xmx::uint4_v;
using klab_xmx::uint8_v;
using klab_xmx::ushort32_v;

constexpr int kSg = 16;
constexpr int kD = 256;
constexpr int kBc = 128;

// 2D sub-group layout: 2 row-groups (16 rows each) x 4 col-groups (32 keys in QK^T, 64 cols in PV).
constexpr int kSgRows = 2;
constexpr int kSgCols = 4;
constexpr int kSgs = kSgRows * kSgCols;   // 8 sub-groups (128 work-items / WG)
constexpr int kRowsPerSg = 16;            // 1 lane-tile per sub-group
constexpr int kRows = kSgRows * kRowsPerSg;  // 32 query rows / WG
constexpr int kMt = kRowsPerSg / 8;       // 2 (8-row DPAS A tiles per SG)
constexpr int kKeys = kBc / kSgCols;      // 32 keys per SG in QK^T
constexpr int kKt = kKeys / 8;            // 4 (8-key DPAS A tiles of K)
constexpr int kCols = kD / kSgCols;       // 64 output cols per SG in PV
constexpr int kDt = kCols / 16;           // 4 (16-col DPAS B tiles of V)
constexpr int kPk = kBc / 16;             // 8 (16-key steps in PV)

// Conflict-free stride-17 SLM layout for P (separate slice per row-group).
constexpr int kPRowPairs = kRowsPerSg / 2;              // 8 row-pairs per SG row-group
constexpr int kPStride = 17;                            // 16 keys + 1 dword pad (0 bank conflicts)
constexpr int kPUintsPerRowGrp = kPk * kPRowPairs * kPStride;  // 1088 uint32
constexpr int kPUints = kSgRows * kPUintsPerRowGrp;     // 2176 uint32 = 8704 bytes
constexpr int kSmaxFloats = kSgRows * kSgCols * kSg;    // 128 floats = 512 bytes
constexpr int kSlmFloats = kPUints + kSmaxFloats;       // 2304 floats = 9216 bytes (9 KB)

constexpr float kLog2e = 1.4426950408889634f;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

struct Int8x2 {
    int8_v lo;
    int8_v hi;
};

struct Short8x4 {
    short8_v v0;
    short8_v v1;
    short8_v v2;
    short8_v v3;
};

inline int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

inline float8_v dpas_8_8(float8_v acc, short8_v a, int8_v b) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc, a, b);
#else
    (void)a;
    (void)b;
    return acc;
#endif
}

inline ushort32_v block_load_m32k16(long base, int width_m1, int height_m1, int pitch_m1, int x, int y) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(
        base, width_m1, height_m1, pitch_m1, int2_v{x, y});
#else
    (void)base; (void)width_m1; (void)height_m1; (void)pitch_m1; (void)x; (void)y;
    return ushort32_v(0);
#endif
}

inline int8_v block_load_transpose_u32_k8(long base, int width_m1, int height_m1, int pitch_m1, int x_u32, int y) {
#ifdef __SYCL_DEVICE_ONLY__
    uint8_v raw = __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
        base, width_m1, height_m1, pitch_m1, int2_v{x_u32, y});
    return sycl::bit_cast<int8_v>(raw);
#else
    (void)base; (void)width_m1; (void)height_m1; (void)pitch_m1; (void)x_u32; (void)y;
    return int8_v(0);
#endif
}

inline uint16_v block_load_vnni_k16n16v2(long base, int width_m1, int height_m1, int pitch_m1, int x_u16, int y) {
#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_subgroup_block_read_cacheopts_transform_u16_k16n16v2(
        base, width_m1, height_m1, pitch_m1, int2_v{x_u16, y}, 4);
#else
    (void)base; (void)width_m1; (void)height_m1; (void)pitch_m1; (void)x_u16; (void)y;
    return uint16_v(0);
#endif
}

inline uint32_t pack_h2(float a, float b) {
    h2_v h2{static_cast<_Float16>(a), static_cast<_Float16>(b)};
    return sycl::bit_cast<uint32_t>(h2);
}

struct MqaArgs {
    const sycl::half* q;
    const sycl::half* k1;
    const sycl::half* v1;
    int64_t n1;
    const sycl::half* k2;
    const sycl::half* v2;
    int64_t n2;
    const float* bias;
    float* out;
    float* part;       // [split, rows, 256]
    sycl::float2* ml;  // [split, rows] -> (m_log2, l_sum)
    int64_t rows;      // T * Hq
    int64_t row_blocks;
    int64_t split;
    int64_t blocks1;
    int64_t blocks;
    float qk2;         // scale * log2(e)
};

struct MqaKernelXe2 {
    MqaArgs a;
    sycl::local_accessor<float, 1> slm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int g = static_cast<int>(sg.get_group_linear_id());
        const int sg_r = g >> 2;  // 0..1 (16 query rows each)
        const int sg_c = g & 3;   // 0..3 (32 keys in QK^T, 64 cols in PV)

        // Map consecutive WGs to the same K/V split so WGs on the same Xe2 core share K/V in L1.
        const auto wg = static_cast<int64_t>(it.get_group(0));
        const int64_t rb = wg % a.row_blocks;
        const int64_t sp = wg / a.row_blocks;
        const int64_t r0 = rb * kRows;
        const int64_t r_sg = r0 + sg_r * kRowsPerSg;
        const bool sg_has_rows = (r_sg < a.rows);

        float* slm_base = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
        uint32_t* p_slm_r = reinterpret_cast<uint32_t*>(slm_base) + sg_r * kPUintsPerRowGrp;
        float* smax_r = slm_base + kPUints + sg_r * (kSgCols * kSg);

        const long q_base = reinterpret_cast<long>(a.q);
        const int q_h_m1 = static_cast<int>(a.rows - 1);
        constexpr int kRowBytesM1 = kD * 2 - 1;  // 511

        // Balanced block distribution placing remainder blocks on the tail splits (co-locating N1/N2 tails).
        const int64_t base_per = a.blocks / a.split;
        const int64_t rem = a.blocks % a.split;
        const int64_t first_big = a.split - rem;
        const int64_t b_begin = (sp < first_big)
            ? (sp * base_per)
            : (first_big * base_per + (sp - first_big) * (base_per + 1));
        const int64_t b_end = b_begin + base_per + (sp >= first_big ? 1 : 0);

        float m_old = kNegInf;
        float ls = 0.0f;

        float8_v o[kMt][kDt];
        #pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                o[mt][dt] = float8_v(0.0f);
            }
        }

        const bool is_odd = (lane & 1) != 0;
        const int col_base = (lane & 1) * 8;
        const int lane_half = lane >> 1;
        const int v_col0 = sg_c * kCols;
        const int v_col1 = v_col0 + 32;

        for (int64_t b = b_begin; b < b_end; ++b) {
            const bool first = b < a.blocks1;
            const sycl::half* kp = first ? a.k1 : a.k2;
            const sycl::half* vp = first ? a.v1 : a.v2;
            const int64_t n = first ? a.n1 : a.n2;
            const int64_t kb = first ? b * kBc : (b - a.blocks1) * kBc;
            const int64_t jb = first ? kb : a.n1 + kb;
            const int64_t k0 = kb + sg_c * kKeys;
            const long k_base = reinterpret_cast<long>(kp);
            const long v_base = reinterpret_cast<long>(vp);
            const int kv_h_m1 = static_cast<int>(n - 1);

            float8_v st[kKt];
            float mloc = kNegInf;

            const bool do_qkt = sg_has_rows && (k0 < n);
            if (do_qkt) {
                #pragma unroll
                for (int kt = 0; kt < kKt; ++kt) {
                    st[kt] = float8_v(0.0f);
                }

                // Software-pipelined QK^T: S^T [32 keys x 16 rows] = K [32 x 256] * Q^T [256 x 16].
                // Explicit two-variable ping-pong guarantees zero register spilling and full load hiding.
                ushort32_v k_cur = block_load_m32k16(
                    k_base, kRowBytesM1, kv_h_m1, kRowBytesM1, 0, static_cast<int>(k0));
                int8_v q_cur = block_load_transpose_u32_k8(
                    q_base, kRowBytesM1, q_h_m1, kRowBytesM1, 0, static_cast<int>(r_sg));

                #pragma unroll 1
                for (int kk = 0; kk < kD / 16; kk += 2) {
                    const ushort32_v k_nxt = block_load_m32k16(
                        k_base, kRowBytesM1, kv_h_m1, kRowBytesM1, (kk + 1) * 16, static_cast<int>(k0));
                    const int8_v q_nxt = block_load_transpose_u32_k8(
                        q_base, kRowBytesM1, q_h_m1, kRowBytesM1, (kk + 1) * 8, static_cast<int>(r_sg));

                    const Short8x4 ka0 = sycl::bit_cast<Short8x4>(k_cur);
                    st[0] = dpas_8_8(st[0], ka0.v0, q_cur);
                    st[1] = dpas_8_8(st[1], ka0.v1, q_cur);
                    st[2] = dpas_8_8(st[2], ka0.v2, q_cur);
                    st[3] = dpas_8_8(st[3], ka0.v3, q_cur);

                    if (kk + 2 < kD / 16) {
                        k_cur = block_load_m32k16(
                            k_base, kRowBytesM1, kv_h_m1, kRowBytesM1, (kk + 2) * 16, static_cast<int>(k0));
                        q_cur = block_load_transpose_u32_k8(
                            q_base, kRowBytesM1, q_h_m1, kRowBytesM1, (kk + 2) * 8, static_cast<int>(r_sg));
                    }

                    const Short8x4 ka1 = sycl::bit_cast<Short8x4>(k_nxt);
                    st[0] = dpas_8_8(st[0], ka1.v0, q_nxt);
                    st[1] = dpas_8_8(st[1], ka1.v1, q_nxt);
                    st[2] = dpas_8_8(st[2], ka1.v2, q_nxt);
                    st[3] = dpas_8_8(st[3], ka1.v3, q_nxt);
                }

                // Scale + optional bias/mask + local row max across 32 keys (lane = query row).
                if (a.bias == nullptr && k0 + kKeys <= n) {
                    #pragma unroll
                    for (int kt = 0; kt < kKt; ++kt) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float x = st[kt][i] * a.qk2;
                            st[kt][i] = x;
                            mloc = sycl::fmax(mloc, x);
                        }
                    }
                } else {
                    const int64_t key_lo = k0 + lane;
                    const int64_t key_hi = k0 + 16 + lane;
                    const float b_lo = (key_lo < n)
                        ? (a.bias != nullptr ? a.bias[jb + sg_c * kKeys + lane] * kLog2e : 0.0f)
                        : kNegInf;
                    const float b_hi = (key_hi < n)
                        ? (a.bias != nullptr ? a.bias[jb + sg_c * kKeys + 16 + lane] * kLog2e : 0.0f)
                        : kNegInf;

                    #pragma unroll
                    for (int kt = 0; kt < kKt; ++kt) {
                        const float b_src = (kt < 2) ? b_lo : b_hi;
                        const int base_idx = (kt & 1) * 8;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float bk = sycl::select_from_group(sg, b_src, base_idx + i);
                            const float x = st[kt][i] * a.qk2 + bk;
                            st[kt][i] = x;
                            mloc = sycl::fmax(mloc, x);
                        }
                    }
                }
            }

            // Share per-col-group row maxima within each row-group (Barrier 1).
            smax_r[sg_c * kSg + lane] = mloc;
            sycl::group_barrier(it.get_group());

            float m_new = m_old;
            float alpha = 1.0f;
            if (sg_has_rows) {
                float mb = smax_r[lane];
                mb = sycl::fmax(mb, smax_r[16 + lane]);
                mb = sycl::fmax(mb, smax_r[32 + lane]);
                mb = sycl::fmax(mb, smax_r[48 + lane]);
                m_new = sycl::fmax(m_old, mb);
                alpha = (m_old == kNegInf || m_new == kNegInf) ? 1.0f : sycl::native::exp2(m_old - m_new);
                m_old = m_new;
                ls *= alpha;
            }

            // Compute P = exp2(S - m_new), update ls, pack (row 2k, row 2k+1) via permute_group_by_xor(1),
            // and store directly into conflict-free stride-17 SLM in PV's DPAS A-tile layout.
            if (do_qkt) {
                const bool valid_m = (m_new != kNegInf);
                #pragma unroll
                for (int kt_pair = 0; kt_pair < 2; ++kt_pair) {
                    const int kstep = sg_c * 2 + kt_pair;
                    if (kb + kstep * 16 >= n) break;
                    const int kt_lo = kt_pair * 2;
                    const int kt_hi = kt_lo + 1;

                    uint32_t my_lo[4];
                    uint32_t my_hi[4];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float p0 = valid_m ? sycl::native::exp2(st[kt_lo][2 * p] - m_new) : 0.0f;
                        const float p1 = valid_m ? sycl::native::exp2(st[kt_lo][2 * p + 1] - m_new) : 0.0f;
                        ls += p0 + p1;
                        my_lo[p] = pack_h2(p0, p1);
                    }
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float p0 = valid_m ? sycl::native::exp2(st[kt_hi][2 * p] - m_new) : 0.0f;
                        const float p1 = valid_m ? sycl::native::exp2(st[kt_hi][2 * p + 1] - m_new) : 0.0f;
                        ls += p0 + p1;
                        my_hi[p] = pack_h2(p0, p1);
                    }

                    uint32_t* dst_row = p_slm_r + (kstep * kPRowPairs + lane_half) * kPStride + col_base;
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t send = is_odd ? my_lo[p] : my_hi[p];
                        const uint32_t recv = sycl::permute_group_by_xor(sg, send, 1u);
                        const uint32_t ra = is_odd ? recv : my_lo[p];
                        const uint32_t rb = is_odd ? my_hi[p] : recv;
                        dst_row[2 * p] = (ra & 0xFFFFu) | (rb << 16);
                        dst_row[2 * p + 1] = (ra >> 16) | (rb & 0xFFFF0000u);
                    }
                }
            }

            // Rescale O accumulators only when at least one row's running maximum increased.
            if (sg_has_rows && sycl::any_of_group(sg, alpha != 1.0f)) {
                #pragma unroll
                for (int mt = 0; mt < kMt; ++mt) {
                    const int base_idx = mt * 8;
                    float al[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        al[i] = sycl::select_from_group(sg, alpha, base_idx + i);
                    }
                    #pragma unroll
                    for (int dt = 0; dt < kDt; ++dt) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            o[mt][dt][i] *= al[i];
                        }
                    }
                }
            }

            // Barrier 2: ensure all col-groups finished writing P to SLM before PV reads it.
            sycl::group_barrier(it.get_group());

            // PV: O [16 rows x 64 cols] += P [16 x Bc] * V [Bc x 64].
            if (sg_has_rows) {
                if (kb + kBc <= n) {
                    // Full 128-key block fast path: explicit ping-pong double-buffered VNNI loads.
                    uint16_v vA01 = block_load_vnni_k16n16v2(
                        v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col0, static_cast<int>(kb));
                    uint16_v vA23 = block_load_vnni_k16n16v2(
                        v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col1, static_cast<int>(kb));

                    #pragma unroll 1
                    for (int ks = 0; ks < kPk; ks += 2) {
                        const int64_t row_nxt = kb + (ks + 1) * 16;
                        const uint16_v vB01 = block_load_vnni_k16n16v2(
                            v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col0, static_cast<int>(row_nxt));
                        const uint16_v vB23 = block_load_vnni_k16n16v2(
                            v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col1, static_cast<int>(row_nxt));

                        {
                            const uint32_t* p0 = p_slm_r + ks * kPRowPairs * kPStride + lane;
                            const uint32_t* p1 = p0 + 4 * kPStride;
                            const short8_v pa0 = sycl::bit_cast<short8_v>(
                                uint4_v{p0[0], p0[kPStride], p0[2 * kPStride], p0[3 * kPStride]});
                            const short8_v pa1 = sycl::bit_cast<short8_v>(
                                uint4_v{p1[0], p1[kPStride], p1[2 * kPStride], p1[3 * kPStride]});
                            const Int8x2 vb01 = sycl::bit_cast<Int8x2>(vA01);
                            const Int8x2 vb23 = sycl::bit_cast<Int8x2>(vA23);

                            o[0][0] = dpas_8_8(o[0][0], pa0, vb01.lo);
                            o[0][1] = dpas_8_8(o[0][1], pa0, vb01.hi);
                            o[0][2] = dpas_8_8(o[0][2], pa0, vb23.lo);
                            o[0][3] = dpas_8_8(o[0][3], pa0, vb23.hi);
                            o[1][0] = dpas_8_8(o[1][0], pa1, vb01.lo);
                            o[1][1] = dpas_8_8(o[1][1], pa1, vb01.hi);
                            o[1][2] = dpas_8_8(o[1][2], pa1, vb23.lo);
                            o[1][3] = dpas_8_8(o[1][3], pa1, vb23.hi);
                        }

                        if (ks + 2 < kPk) {
                            const int64_t row_nxt2 = kb + (ks + 2) * 16;
                            vA01 = block_load_vnni_k16n16v2(
                                v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col0, static_cast<int>(row_nxt2));
                            vA23 = block_load_vnni_k16n16v2(
                                v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col1, static_cast<int>(row_nxt2));
                        }

                        {
                            const uint32_t* p0 = p_slm_r + (ks + 1) * kPRowPairs * kPStride + lane;
                            const uint32_t* p1 = p0 + 4 * kPStride;
                            const short8_v pa0 = sycl::bit_cast<short8_v>(
                                uint4_v{p0[0], p0[kPStride], p0[2 * kPStride], p0[3 * kPStride]});
                            const short8_v pa1 = sycl::bit_cast<short8_v>(
                                uint4_v{p1[0], p1[kPStride], p1[2 * kPStride], p1[3 * kPStride]});
                            const Int8x2 vb01 = sycl::bit_cast<Int8x2>(vB01);
                            const Int8x2 vb23 = sycl::bit_cast<Int8x2>(vB23);

                            o[0][0] = dpas_8_8(o[0][0], pa0, vb01.lo);
                            o[0][1] = dpas_8_8(o[0][1], pa0, vb01.hi);
                            o[0][2] = dpas_8_8(o[0][2], pa0, vb23.lo);
                            o[0][3] = dpas_8_8(o[0][3], pa0, vb23.hi);
                            o[1][0] = dpas_8_8(o[1][0], pa1, vb01.lo);
                            o[1][1] = dpas_8_8(o[1][1], pa1, vb01.hi);
                            o[1][2] = dpas_8_8(o[1][2], pa1, vb23.lo);
                            o[1][3] = dpas_8_8(o[1][3], pa1, vb23.hi);
                        }
                    }
                } else {
                    // Partial tail block: exact bounds-checked VNNI packing on the final partial 16-key step.
                    const int kstep_end = static_cast<int>(ceil_div(n - kb, 16));
                    for (int ks = 0; ks < kstep_end; ++ks) {
                        const int64_t row_base = kb + ks * 16;
                        int8_v vb0, vb1, vb2, vb3;
                        if (row_base + 16 <= n) {
                            const Int8x2 v01 = sycl::bit_cast<Int8x2>(block_load_vnni_k16n16v2(
                                v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col0, static_cast<int>(row_base)));
                            const Int8x2 v23 = sycl::bit_cast<Int8x2>(block_load_vnni_k16n16v2(
                                v_base, kRowBytesM1, kv_h_m1, kRowBytesM1, v_col1, static_cast<int>(row_base)));
                            vb0 = v01.lo;
                            vb1 = v01.hi;
                            vb2 = v23.lo;
                            vb3 = v23.hi;
                        } else {
                            auto pack_col = [&](int col) {
                                int8_v v;
                                #pragma unroll
                                for (int p = 0; p < 8; ++p) {
                                    const int64_t r_even = row_base + 2 * p;
                                    const int64_t r_odd = r_even + 1;
                                    const uint16_t h0 = (r_even < n)
                                        ? *reinterpret_cast<const uint16_t*>(vp + r_even * kD + col) : 0u;
                                    const uint16_t h1 = (r_odd < n)
                                        ? *reinterpret_cast<const uint16_t*>(vp + r_odd * kD + col) : 0u;
                                    v[p] = static_cast<int>(static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16));
                                }
                                return v;
                            };
                            vb0 = pack_col(v_col0 + lane);
                            vb1 = pack_col(v_col0 + 16 + lane);
                            vb2 = pack_col(v_col1 + lane);
                            vb3 = pack_col(v_col1 + 16 + lane);
                        }

                        const uint32_t* p0 = p_slm_r + ks * kPRowPairs * kPStride + lane;
                        const uint32_t* p1 = p0 + 4 * kPStride;
                        const short8_v pa0 = sycl::bit_cast<short8_v>(
                            uint4_v{p0[0], p0[kPStride], p0[2 * kPStride], p0[3 * kPStride]});
                        const short8_v pa1 = sycl::bit_cast<short8_v>(
                            uint4_v{p1[0], p1[kPStride], p1[2 * kPStride], p1[3 * kPStride]});

                        o[0][0] = dpas_8_8(o[0][0], pa0, vb0);
                        o[0][1] = dpas_8_8(o[0][1], pa0, vb1);
                        o[0][2] = dpas_8_8(o[0][2], pa0, vb2);
                        o[0][3] = dpas_8_8(o[0][3], pa0, vb3);
                        o[1][0] = dpas_8_8(o[1][0], pa1, vb0);
                        o[1][1] = dpas_8_8(o[1][1], pa1, vb1);
                        o[1][2] = dpas_8_8(o[1][2], pa1, vb2);
                        o[1][3] = dpas_8_8(o[1][3], pa1, vb3);
                    }
                }
            }
        }

        // Reduce per-col-group row denominators within each row-group.
        smax_r[sg_c * kSg + lane] = ls;
        sycl::group_barrier(it.get_group());

        if (!sg_has_rows) return;

        const float l_tot = smax_r[lane] + smax_r[16 + lane] + smax_r[32 + lane] + smax_r[48 + lane];

        if (a.split == 1) {
            #pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
                const int64_t row_base = r_sg + mt * 8;
                if (row_base >= a.rows) break;
                const int base_idx = mt * 8;
                float inv[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float li = sycl::select_from_group(sg, l_tot, base_idx + i);
                    inv[i] = (li > 0.0f) ? (1.0f / li) : 0.0f;
                }
                const bool full_tile = (row_base + 8 <= a.rows);
                #pragma unroll
                for (int dt = 0; dt < kDt; ++dt) {
                    float* dst = a.out + row_base * kD + sg_c * kCols + dt * 16 + lane;
                    if (full_tile) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            dst[i * kD] = o[mt][dt][i] * inv[i];
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (row_base + i < a.rows) {
                                dst[i * kD] = o[mt][dt][i] * inv[i];
                            }
                        }
                    }
                }
            }
            return;
        }

        // Write partial O and (m, l) for split-K merge.
        float* part_base = a.part + (sp * a.rows + r_sg) * kD + sg_c * kCols + lane;
        #pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
            const int64_t row_base = r_sg + mt * 8;
            if (row_base >= a.rows) break;
            const bool full_tile = (row_base + 8 <= a.rows);
            #pragma unroll
            for (int dt = 0; dt < kDt; ++dt) {
                float* dst = part_base + mt * 8 * kD + dt * 16;
                if (full_tile) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dst[i * kD] = o[mt][dt][i];
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (row_base + i < a.rows) {
                            dst[i * kD] = o[mt][dt][i];
                        }
                    }
                }
            }
        }

        if (sg_c == 0) {
            const int64_t r = r_sg + lane;
            if (r < a.rows) {
                a.ml[sp * a.rows + r] = sycl::float2{m_old, l_tot};
            }
        }
    }
};

struct MqaCombineKernel {
    const float* part;
    const sycl::float2* ml;
    float* out;
    int64_t rows;
    int64_t split;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto r = static_cast<int64_t>(it.get_group(0));
        const int d = static_cast<int>(it.get_local_id(0)) * 4;
        float mm = kNegInf;
        for (int64_t s = 0; s < split; ++s) {
            mm = sycl::fmax(mm, ml[s * rows + r].x());
        }
        sycl::float4 acc(0.0f);
        float den = 0.0f;
        for (int64_t s = 0; s < split; ++s) {
            const sycl::float2 mls = ml[s * rows + r];
            if (mls.x() == kNegInf) continue;
            const float w = sycl::native::exp2(mls.x() - mm);
            den += w * mls.y();
            acc += w * *reinterpret_cast<const sycl::float4*>(part + (s * rows + r) * kD + d);
        }
        const sycl::float4 res = (den > 0.0f) ? (acc / den) : sycl::float4(0.0f);
        *reinterpret_cast<sycl::float4*>(out + r * kD + d) = res;
    }
};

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
    float scale) {
    const int64_t rows = static_cast<int64_t>(T) * static_cast<int64_t>(Hq);
    if (rows <= 0) return;

    const int64_t n1 = std::max(0, N1);
    const int64_t n2 = std::max(0, N2);
    if (n1 + n2 <= 0) {
        q.memset(Out, 0, static_cast<size_t>(rows) * kD * sizeof(float));
        return;
    }

    const int64_t blocks1 = n1 > 0 ? ceil_div(n1, kBc) : 0;
    const int64_t blocks2 = n2 > 0 ? ceil_div(n2, kBc) : 0;
    const int64_t blocks = blocks1 + blocks2;
    const int64_t eff_blocks = ceil_div(n1 + n2, kBc);
    const int64_t row_blocks = ceil_div(rows, kRows);

    // 8 SGs/WG in 256-GRF mode -> 4 WGs/Xe2-core (80 WGs/wave on B60).
    // Fill one wave without tail-wave quantization when row_blocks < wave.
    const auto dev = q.get_device();
    const int64_t cu = static_cast<int64_t>(dev.get_info<sycl::info::device::max_compute_units>());
    const int64_t xe_cores = std::max<int64_t>(1, cu / 8);
    const int64_t wave = xe_cores * 4;

    int64_t split = 1;
    if (row_blocks < wave && blocks > 1) {
        const int64_t max_split_1wave = std::max<int64_t>(1, wave / row_blocks);
        split = std::min(eff_blocks, max_split_1wave);
    }

    const int64_t max_split_scratch =
        (scratch != nullptr) ? static_cast<int64_t>(scratch_floats / static_cast<size_t>(rows * (kD + 2))) : 1;
    split = std::clamp<int64_t>(split, 1, std::min(blocks, std::max<int64_t>(1, max_split_scratch)));

    MqaArgs a{};
    a.q = Q;
    a.k1 = n1 > 0 ? K1 : K2;
    a.v1 = n1 > 0 ? V1 : V2;
    a.n1 = n1;
    a.k2 = n2 > 0 ? K2 : a.k1;
    a.v2 = n2 > 0 ? V2 : a.v1;
    a.n2 = n2;
    a.bias = key_bias;
    a.out = Out;
    a.part = scratch;
    a.ml = (scratch != nullptr) ? reinterpret_cast<sycl::float2*>(scratch + split * rows * kD) : nullptr;
    a.rows = rows;
    a.row_blocks = row_blocks;
    a.split = split;
    a.blocks1 = blocks1;
    a.blocks = blocks;
    a.qk2 = scale * kLog2e;

    const size_t wgs = static_cast<size_t>(row_blocks * split);
    syclex::submit(q, [&](sycl::handler& h) {
        MqaKernelXe2 kernel{a, sycl::local_accessor<float, 1>(sycl::range<1>(kSlmFloats), h)};
        syclex::nd_launch(h, sycl::nd_range<1>(wgs * kSgs * kSg, kSgs * kSg), kernel);
    });

    if (split > 1) {
        syclex::submit(q, [&](sycl::handler& h) {
            MqaCombineKernel comb{a.part, a.ml, a.out, rows, split};
            syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(rows) * 64, 64), comb);
        });
    }
}
