#include "kernel_api.hpp"
#include "xmx_intrinsics.hpp"

namespace {

constexpr int SG = 16;
constexpr int WG = 128;
constexpr int SGS = WG / SG;
constexpr int TILE_G = 8;
constexpr int SEED_TILE = 4 * WG;
constexpr int EXACT_WGS = 256;
constexpr int NDIGITS = 22;
constexpr int NWORDS = NDIGITS / 2;

using AtomicU32 =
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space>;

struct ExactScore {
    uint32_t word[NWORDS];
    int32_t index;
};

struct alignas(64) RowState {
    float norm;
    float step;
    float residual;
    float qnorm;

    uint32_t seed;
    uint32_t threshold;
    uint32_t count;
    uint32_t zero;

    // Upward-rounded L1 masses of the last 8,16,...,64 groups
    // of the quantized activation.
    float tail[8];

    ExactScore previous;
};

struct Candidate {
    uint32_t row;
    uint32_t upper;
};

struct Interval {
    uint32_t lower;
    uint32_t upper;
};

struct alignas(8) PackedDigits {
    klab_xmx::short4_v data;
};

template <int M>
struct GroupSums {
    float x[M];
};

template <int M>
struct Accumulator {
    float score[M];
    float magnitude;
};

inline size_t align64(size_t n) {
    return (n + 63u) & ~size_t(63u);
}

template <typename T>
inline T load_vector(const void* p) {
    T v;
    __builtin_memcpy(&v, p, sizeof(T));
    return v;
}

inline sycl::uint4 load_u4(const uint8_t* p) {
    return load_vector<sycl::uint4>(p);
}

inline sycl::float4 load_f4(const float* p) {
    return load_vector<sycl::float4>(p);
}

inline bool finite_float(float x) {
    return (sycl::bit_cast<uint32_t>(x) & 0x7f800000u) !=
           0x7f800000u;
}

inline float positive_infinity() {
    return sycl::bit_cast<float>(0x7f800000u);
}

inline float negative_infinity() {
    return sycl::bit_cast<float>(0xff800000u);
}

inline uint32_t ordered(float x) {
    uint32_t u = sycl::bit_cast<uint32_t>(x);

    if ((u & 0x7fffffffu) == 0u)
        u = 0u;

    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

inline float unordered_score(uint32_t key) {
    const uint32_t bits =
        (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;

    return sycl::bit_cast<float>(bits);
}

inline uint32_t ordered_estimate(float x) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    return (u & 0x7fffffffu) > 0x7f800000u ? 0u : ordered(x);
}

inline float binary_power(int exponent) {
    return sycl::bit_cast<float>(
        static_cast<uint32_t>(exponent + 127) << 23);
}

inline int activation_exponent(uint32_t maximum) {
    const int e = static_cast<int>((maximum >> 23) & 255u) - 127;
    return sycl::max(-90, sycl::min(90, e));
}

inline short pack_signed_bytes(int a, int b) {
    const uint16_t bits = static_cast<uint16_t>(
        (static_cast<uint32_t>(a) & 255u) |
        ((static_cast<uint32_t>(b) & 255u) << 8));

    return sycl::bit_cast<short>(bits);
}

inline void split_radix256(int q, int& high, int& low) {
    high = (q + 128) >> 8;
    low = q - 256 * high;
}

inline void initialize_state(
    RowState& s,
    float norm,
    float step,
    float residual,
    bool zero) {

    s.norm = norm * (1.0f + 0x1p-15f);
    s.step = step;
    s.residual = residual * (1.0f + 0x1p-14f);

    s.qnorm =
        (s.norm + s.residual) * (1.0f + 0x1p-16f);

    s.seed = 0u;
    s.threshold = 0u;
    s.count = 0u;
    s.zero = zero ? 1u : 0u;

    s.previous.index = -1;

    #pragma unroll
    for (int i = 0; i < NWORDS; ++i)
        s.previous.word[i] = 0u;
}

// ------------------------------------------------------------------
// Certified partial-K streaming.
//
// Write x = step*q + r, where q has two signed radix-256 digits.
//
// For a prefix P and its unvisited suffix T:
//
// x.W8 <= step*q[P].Q4[P]
//       + e_row * ||step*q||_1
//       + max(0,w_max-e_row) * ||step*q[T]||_1
//       + w_max * ||r||_1.
//
// Consequently an actual Q8 lower endpoint obtained from prefix
// winners permits rejecting a row WITHOUT reading its remaining Q4
// codes, scales, biases, group errors, or Q8 weights.
//
// The fixed-width paths initially stream half the head. The second
// half is consumed in 128-byte code spans, stopping when all sixteen
// vocabulary rows in a subgroup have been certified. This changes
// the bandwidth requirement itself rather than merely optimizing
// an already near-bandwidth-saturated full Q4 traversal.
// ------------------------------------------------------------------

inline float padded_prefix(
    float score,
    float magnitude,
    float qnorm,
    float rounding) {

    if (!(qnorm <= 0x1p90f) ||
        !finite_float(score) ||
        !finite_float(magnitude))
        return positive_infinity();

    const float radius =
        sycl::fma(magnitude, qnorm * rounding, 0x1p-57f);

    const float high =
        score + (radius + sycl::fabs(score) * 0x1p-20f);

    return finite_float(high) ? high : positive_infinity();
}

inline float padded_extension(
    float prefix,
    float score,
    float step,
    float magnitude,
    float qnorm,
    float rounding) {

    const float sum = sycl::fma(score, step, prefix);

    const float radius = sycl::fma(
        magnitude,
        qnorm * rounding,
        sycl::fabs(prefix) * 0x1p-19f + 0x1p-57f);

    const float high =
        sum + (radius + sycl::fabs(sum) * 0x1p-20f);

    return finite_float(high) ? high : positive_infinity();
}

inline uint32_t certified_upper(
    float padded,
    float mass,
    float e,
    float wmax,
    float residual) {

    if (!finite_float(padded) ||
        !finite_float(mass) ||
        !finite_float(e) ||
        !finite_float(wmax) ||
        !finite_float(residual) ||
        !(mass >= 0.0f) ||
        !(e >= 0.0f) ||
        !(wmax >= 0.0f))
        return 0xff800000u;

    const float radius = sycl::fma(e, mass, wmax * residual);

    const float high =
        padded + (radius * (1.0f + 0x1p-15f) +
                  sycl::fabs(padded) * 0x1p-21f +
                  0x1p-57f);

    if (!finite_float(radius) || !finite_float(high))
        return 0xff800000u;

    return ordered(high);
}

inline float partial_upper(
    float center,
    float base_radius,
    float slope,
    float tail_mass) {

    const float radius = sycl::fma(slope, tail_mass, base_radius);

    return center +
           (radius * (1.0f + 0x1p-14f) +
            sycl::fabs(center) * 0x1p-20f +
            0x1p-57f);
}

// ------------------------------------------------------------------
// Exact signed superaccumulator, with one unit equal to 2^-173.
// ------------------------------------------------------------------

inline bool better_exact(
    const ExactScore& a,
    const ExactScore& b) {

    if (a.index < 0) return false;
    if (b.index < 0) return true;

    bool better = a.index < b.index;

    #pragma unroll
    for (int i = 0; i < NWORDS; ++i) {
        const uint32_t sign =
            i == NWORDS - 1 ? 0x80000000u : 0u;

        const uint32_t av = a.word[i] ^ sign;
        const uint32_t bv = b.word[i] ^ sign;

        better = av == bv ? better : av > bv;
    }

    return better;
}

inline float exact_to_float(const ExactScore& a) {
    uint32_t mag[NWORDS];

    const bool negative = (a.word[NWORDS - 1] >> 31) != 0;
    const uint32_t invert = negative ? 0xffffffffu : 0u;

    uint32_t carry = negative ? 1u : 0u;
    int high = -1;

    #pragma unroll
    for (int i = 0; i < NWORDS; ++i) {
        const uint32_t t = a.word[i] ^ invert;
        const uint32_t v = t + carry;

        carry = v < t ? 1u : 0u;
        mag[i] = v;

        if (v != 0u)
            high = 32 * i + 31 - static_cast<int>(sycl::clz(v));
    }

    if (high < 0)
        return 0.0f;

    const uint32_t sign = negative ? 0x80000000u : 0u;

    if (high > 300)
        return sycl::bit_cast<float>(sign | 0x7f800000u);

    const int shift = sycl::max(24, high - 23);
    const int wi = shift >> 5;
    const int sb = shift & 31;

    uint32_t mant = mag[wi] >> sb;

    if (sb != 0 && wi + 1 < NWORDS)
        mant |= mag[wi + 1] << (32 - sb);

    const int round_pos = shift - 1;
    const int rw = round_pos >> 5;
    const int rb = round_pos & 31;

    const uint32_t round_bit = (mag[rw] >> rb) & 1u;
    uint32_t sticky = mag[rw] & ((1u << rb) - 1u);

    #pragma unroll
    for (int i = 0; i < NWORDS; ++i) {
        if (i < rw)
            sticky |= mag[i];
    }

    if (round_bit && (sticky != 0u || (mant & 1u)))
        ++mant;

    const uint32_t exponent =
        high >= 47 ? static_cast<uint32_t>(high - 47) << 23 : 0u;

    return sycl::bit_cast<float>(sign | (exponent + mant));
}

// ------------------------------------------------------------------
// Activation preparation. Each DPAS A operand contains two balanced
// signed digits per activation. The quantization residual is retained
// in the certificate and is never assumed to be negligible.
// ------------------------------------------------------------------

template <int M>
sycl::event prepare_activation(
    sycl::queue& q,
    const float* __restrict__ x,
    PackedDigits* __restrict__ packed,
    GroupSums<M>* __restrict__ sums,
    float* __restrict__ mass,
    RowState* __restrict__ state,
    int K,
    int groups) {

    return q.parallel_for(
        sycl::nd_range<1>(WG, WG),
        [=](sycl::nd_item<1> it)
            [[sycl::reqd_sub_group_size(16)]] {

            const sycl::sub_group sg = it.get_sub_group();

            const int lane =
                static_cast<int>(sg.get_local_linear_id());

            const int sid =
                static_cast<int>(sg.get_group_linear_id());

            const int lid = static_cast<int>(it.get_local_id(0));

            uint32_t maximum[M] = {};

            for (int c = 4 * lid; c < K; c += 4 * WG) {
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const sycl::float4 v = load_f4(x + m * K + c);

                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t bits =
                            sycl::bit_cast<uint32_t>(v[i]) &
                            0x7fffffffu;

                        maximum[m] = sycl::max(maximum[m], bits);
                    }
                }
            }

            float step[M];
            float inv[M];

            #pragma unroll
            for (int m = 0; m < M; ++m) {
                maximum[m] = sycl::reduce_over_group(
                    it.get_group(),
                    maximum[m],
                    sycl::maximum<uint32_t>());

                const int e = activation_exponent(maximum[m]);

                step[m] = binary_power(e - 13);
                inv[m] = binary_power(13 - e);
            }

            float norm[M] = {};
            float residual[M] = {};

            for (int g = sid; g < groups; g += SGS) {
                klab_xmx::short4_v digits = {};
                GroupSums<M> st = {};

                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float* p =
                        x + m * K + 32 * g + 2 * lane;

                    const float a = p[0];
                    const float b = p[1];

                    const float fa = sycl::max(
                        -16384.0f,
                        sycl::min(16384.0f, a * inv[m]));

                    const float fb = sycl::max(
                        -16384.0f,
                        sycl::min(16384.0f, b * inv[m]));

                    const int qa = static_cast<int>(sycl::rint(fa));
                    const int qb = static_cast<int>(sycl::rint(fb));

                    int ah, al, bh, bl;

                    split_radix256(qa, ah, al);
                    split_radix256(qb, bh, bl);

                    digits[2 * m] = pack_signed_bytes(ah, bh);
                    digits[2 * m + 1] = pack_signed_bytes(al, bl);

                    const int sum = sycl::reduce_over_group(
                        sg, qa + qb, sycl::plus<int>());

                    const int abs_sum = sycl::reduce_over_group(
                        sg,
                        (qa < 0 ? -qa : qa) +
                        (qb < 0 ? -qb : qb),
                        sycl::plus<int>());

                    st.x[m] = static_cast<float>(sum);

                    if (lane == 0) {
                        mass[m * groups + g] =
                            static_cast<float>(abs_sum) * step[m];
                    }

                    const float ra = sycl::fabs(
                        sycl::fma(-static_cast<float>(qa), step[m], a));

                    const float rb = sycl::fabs(
                        sycl::fma(-static_cast<float>(qb), step[m], b));

                    norm[m] += sycl::fabs(a) + sycl::fabs(b);
                    residual[m] += ra + rb;
                }

                packed[g * SG + lane].data = digits;

                if (lane == 0)
                    sums[g] = st;
            }

            #pragma unroll
            for (int m = 0; m < M; ++m) {
                norm[m] = sycl::reduce_over_group(
                    it.get_group(), norm[m], sycl::plus<float>());

                residual[m] = sycl::reduce_over_group(
                    it.get_group(), residual[m], sycl::plus<float>());

                if (lid == 0) {
                    initialize_state(
                        state[m],
                        norm[m],
                        step[m],
                        residual[m],
                        maximum[m] == 0u);
                }
            }

            it.barrier(sycl::access::fence_space::global_and_local);

            // One subgroup computes each suffix mass. The common
            // G=64 case has four suffix checkpoints; G=128 has eight.
            const int extent = sycl::min(groups, 8 * (sid + 1));

            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float tail = 0.0f;

                for (int j = lane; j < extent; j += SG)
                    tail += mass[m * groups + groups - 1 - j];

                tail = sycl::reduce_over_group(
                    sg, tail, sycl::plus<float>());

                if (lane == 0)
                    state[m].tail[sid] = tail * (1.0f + 0x1p-14f);
            }
        });
}

// ------------------------------------------------------------------
// W4A8 DPAS microkernel.
//
// Every lane owns a vocabulary row. The subgroup's sixteen lanes
// supply the sixteen activation pairs for one 32-element group.
// Both M=1 and M=2 share the same code stream and instruction form.
// ------------------------------------------------------------------

inline klab_xmx::int8_v xmx_dot(
    klab_xmx::short4_v packed_a,
    const sycl::uint4& code) {

    klab_xmx::short8_v a = {};
    klab_xmx::int4_v b;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] = packed_a[i];
        b[i] = sycl::bit_cast<int>(code[i] ^ 0x88888888u);
    }

    klab_xmx::int8_v zero = {};

#ifdef __SYCL_DEVICE_ONLY__
    return __builtin_IB_sub_group16_idpas_s8_s4_8_8(zero, a, b);
#else
    (void)a;
    (void)b;
    return zero;
#endif
}

template <int M>
inline void xmx_accumulate(
    Accumulator<M>& acc,
    const sycl::uint4& code,
    float scale,
    float bias,
    klab_xmx::short4_v digits,
    const GroupSums<M>& st) {

    const klab_xmx::int8_v d = xmx_dot(digits, code);

    const float shifted_bias = sycl::fma(8.0f, scale, bias);

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const int dot = d[2 * m] * 256 + d[2 * m + 1];

        acc.score[m] = sycl::fma(
            scale,
            static_cast<float>(dot),
            sycl::fma(shifted_bias, st.x[m], acc.score[m]));
    }

    acc.magnitude = sycl::fmax(
        acc.magnitude,
        sycl::fma(16.0f, sycl::fabs(scale), sycl::fabs(bias)));
}

template <bool Aligned>
inline sycl::uint16 load_code_span(const uint8_t* p) {
    if constexpr (Aligned) {
        sycl::ulong8 bits;

        __builtin_memcpy(
            &bits, __builtin_assume_aligned(p, 8), sizeof(bits));

        return sycl::bit_cast<sycl::uint16>(bits);
    } else {
        return load_vector<sycl::uint16>(p);
    }
}

template <bool Aligned>
inline sycl::half8 load_scale_span(const sycl::half* p) {
    if constexpr (Aligned) {
        sycl::ulong2 bits;

        __builtin_memcpy(
            &bits, __builtin_assume_aligned(p, 8), sizeof(bits));

        return sycl::bit_cast<sycl::half8>(bits);
    } else {
        return load_vector<sycl::half8>(p);
    }
}

template <int J>
inline sycl::uint4 extract_group(const sycl::uint16& words) {
    return sycl::uint4(
        words[4 * J],
        words[4 * J + 1],
        words[4 * J + 2],
        words[4 * J + 3]);
}

template <int T, int M>
inline void xmx_group(
    Accumulator<M>& acc,
    const sycl::uint16& words,
    const sycl::half8& scales,
    const sycl::half8& biases,
    const PackedDigits* __restrict__ packed,
    const GroupSums<M>* __restrict__ sums,
    int g,
    int lane) {

    const sycl::uint4 code = extract_group<T & 3>(words);

    const klab_xmx::short4_v digits =
        packed[(g + T) * SG + lane].data;

    const GroupSums<M> st = sums[g + T];

    xmx_accumulate<M>(
        acc,
        code,
        static_cast<float>(scales[T]),
        static_cast<float>(biases[T]),
        digits,
        st);
}

template <int M, bool Aligned>
inline void xmx_tile8(
    Accumulator<M>& acc,
    const uint8_t* __restrict__ codes,
    const sycl::half* __restrict__ scales,
    const sycl::half* __restrict__ biases,
    const PackedDigits* __restrict__ packed,
    const GroupSums<M>* __restrict__ sums,
    size_t p,
    int g,
    int lane) {

    const sycl::half8 sc = load_scale_span<Aligned>(scales + p);
    const sycl::half8 bi = load_scale_span<Aligned>(biases + p);

    {
        const sycl::uint16 words =
            load_code_span<Aligned>(codes + 16 * p);

        xmx_group<0>(acc, words, sc, bi, packed, sums, g, lane);
        xmx_group<1>(acc, words, sc, bi, packed, sums, g, lane);
        xmx_group<2>(acc, words, sc, bi, packed, sums, g, lane);
        xmx_group<3>(acc, words, sc, bi, packed, sums, g, lane);
    }

    {
        const sycl::uint16 words =
            load_code_span<Aligned>(codes + 16 * p + 64);

        xmx_group<4>(acc, words, sc, bi, packed, sums, g, lane);
        xmx_group<5>(acc, words, sc, bi, packed, sums, g, lane);
        xmx_group<6>(acc, words, sc, bi, packed, sums, g, lane);
        xmx_group<7>(acc, words, sc, bi, packed, sums, g, lane);
    }
}

// ------------------------------------------------------------------
// Dense prefix.
//
// On the aligned common shapes each subgroup performs exactly eight
// groups and a work-group owns sixteen vocabulary rows:
//
// G=64:  4 subgroups,  32 prefix groups.
// G=128: 8 subgroups,  64 prefix groups.
//
// The dynamic path streams the whole Q4 representation and shares
// the same subsequent interval and exact-refinement machinery.
// ------------------------------------------------------------------

template <int M, int FixedGroups>
sycl::event stream_prefix(
    sycl::queue& q,
    const sycl::event& dependency,
    const uint8_t* __restrict__ codes,
    const sycl::half* __restrict__ scales,
    const sycl::half* __restrict__ biases,
    const PackedDigits* __restrict__ packed,
    const GroupSums<M>* __restrict__ sums,
    const RowState* __restrict__ state,
    float* __restrict__ prefix,
    int first,
    int n,
    int dynamic_groups) {

    constexpr int PREFIX_SGS = FixedGroups == 64 ? 4 : 8;
    constexpr int PREFIX_WG = PREFIX_SGS * SG;

    const int groups =
        FixedGroups != 0 ? FixedGroups : dynamic_groups;

    const int full_groups = groups & ~7;

    const size_t wgs =
        (static_cast<size_t>(n) + SG - 1) / SG;

    const float rounding =
        (96.0f + 32.0f *
         static_cast<float>((groups + 63) / 64)) * 0x1p-23f;

    return q.submit([&](sycl::handler& h) {
        h.depends_on(dependency);

        sycl::local_accessor<float, 1> slm(
            sycl::range<1>((M + 1) * PREFIX_WG), h);

        h.parallel_for(
            sycl::nd_range<1>(
                wgs * PREFIX_WG, static_cast<size_t>(PREFIX_WG)),
            [=](sycl::nd_item<1> it)
                [[sycl::reqd_sub_group_size(16)]] {

                const sycl::sub_group sg = it.get_sub_group();

                const int lane =
                    static_cast<int>(sg.get_local_linear_id());

                const int sid =
                    static_cast<int>(sg.get_group_linear_id());

                const int lid = sid * SG + lane;

                const int r =
                    static_cast<int>(it.get_group(0)) * SG + lane;

                const int valid_r = sycl::min(r, n - 1);

                const size_t row =
                    static_cast<size_t>(first) + valid_r;

                const size_t base =
                    row * static_cast<size_t>(groups);

                Accumulator<M> acc = {};

                if constexpr (FixedGroups != 0) {
                    const int g = TILE_G * sid;

                    xmx_tile8<M, true>(
                        acc, codes, scales, biases, packed, sums,
                        base + static_cast<size_t>(g),
                        g, lane);
                } else {
                    #pragma unroll 1
                    for (int g = TILE_G * sid;
                         g < full_groups;
                         g += TILE_G * PREFIX_SGS) {

                        xmx_tile8<M, false>(
                            acc, codes, scales, biases, packed, sums,
                            base + static_cast<size_t>(g),
                            g, lane);
                    }

                    const int tail = full_groups + sid;

                    if (tail < groups) {
                        const size_t p =
                            base + static_cast<size_t>(tail);

                        xmx_accumulate<M>(
                            acc,
                            load_u4(codes + 16 * p),
                            static_cast<float>(scales[p]),
                            static_cast<float>(biases[p]),
                            packed[tail * SG + lane].data,
                            sums[tail]);
                    }
                }

                #pragma unroll
                for (int m = 0; m < M; ++m)
                    slm[m * PREFIX_WG + lid] = acc.score[m];

                slm[M * PREFIX_WG + lid] = acc.magnitude;

                it.barrier(sycl::access::fence_space::local_space);

                if (sid == 0 && r < n) {
                    float score[M] = {};
                    float magnitude = 0.0f;

                    #pragma unroll
                    for (int t = 0; t < PREFIX_SGS; ++t) {
                        const int p = t * SG + lane;

                        #pragma unroll
                        for (int m = 0; m < M; ++m)
                            score[m] += slm[m * PREFIX_WG + p];

                        magnitude = sycl::fmax(
                            magnitude, slm[M * PREFIX_WG + p]);
                    }

                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const float scaled = score[m] * state[m].step;

                        prefix[static_cast<size_t>(m) * n + r] =
                            padded_prefix(
                                scaled,
                                magnitude,
                                state[m].qnorm,
                                rounding);
                    }
                }
            });
    });
}

// ------------------------------------------------------------------
// Fast Q8 score intervals.
// ------------------------------------------------------------------

template <int Threads>
inline float q8_partial(
    int tid,
    const float* __restrict__ xr,
    const int8_t* __restrict__ wr,
    const sycl::half* __restrict__ sr,
    int K) {

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    #pragma unroll 1
    for (int k0 = tid * 16; k0 < K; k0 += Threads * 16) {
        const sycl::uint4 packed =
            load_u4(reinterpret_cast<const uint8_t*>(wr + k0));

        const float scale = static_cast<float>(sr[k0 >> 5]);

        float d0 = 0.0f;
        float d1 = 0.0f;

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const sycl::float4 v = load_f4(xr + k0 + 4 * t);
            const uint32_t u = packed[t];

            const float w0 =
                static_cast<float>(static_cast<int8_t>(u));

            const float w1 =
                static_cast<float>(static_cast<int8_t>(u >> 8));

            const float w2 =
                static_cast<float>(static_cast<int8_t>(u >> 16));

            const float w3 =
                static_cast<float>(static_cast<int8_t>(u >> 24));

            d0 = sycl::fma(w0, v[0], d0);
            d1 = sycl::fma(w1, v[1], d1);
            d0 = sycl::fma(w2, v[2], d0);
            d1 = sycl::fma(w3, v[3], d1);
        }

        acc0 = sycl::fma(scale, d0, acc0);
        acc1 = sycl::fma(scale, d1, acc1);
    }

    return acc0 + acc1;
}

inline Interval interval_from_score(
    float score,
    float norm,
    float wmax,
    int K,
    bool work_group_reduction) {

    const float budget = work_group_reduction ? 192.0f : 48.0f;

    const float eps =
        (budget + static_cast<float>(K) * (1.0f / 256.0f)) *
        0x1p-23f;

    const float radius =
        sycl::fma(eps * norm, wmax, 0x1p-57f) +
        sycl::fabs(score) * 0x1p-21f;

    if (!(norm <= 0x1p90f) ||
        !(wmax >= 0.0f) ||
        !finite_float(score) ||
        !finite_float(radius))
        return Interval{0x007fffffu, 0xff800000u};

    return Interval{
        ordered(score - radius),
        ordered(score + radius)
    };
}

inline Interval q8_interval(
    sycl::sub_group sg,
    int lane,
    const float* __restrict__ xr,
    const int8_t* __restrict__ w8,
    const sycl::half* __restrict__ scales,
    const float* __restrict__ rows_info,
    size_t row,
    int K,
    int groups,
    float norm) {

    if (!(norm <= 0x1p90f))
        return Interval{0x007fffffu, 0xff800000u};

    const int8_t* wr =
        w8 + row * static_cast<size_t>(K);

    const sycl::half* sr =
        scales + row * static_cast<size_t>(groups);

    const float partial = q8_partial<SG>(
        lane, xr, wr, sr, K);

    const float score = sycl::reduce_over_group(
        sg, partial, sycl::plus<float>());

    return interval_from_score(
        score, norm, rows_info[2 * row + 1], K, false);
}

// The prefix is used only for selecting seed rows. Every threshold
// is the lower endpoint of an actual complete-K Q8 score. Missing
// the best seed therefore changes performance, not correctness.
template <int M>
sycl::event seed_threshold(
    sycl::queue& q,
    const sycl::event& dependency,
    const float* __restrict__ x,
    const int8_t* __restrict__ w8,
    const sycl::half* __restrict__ scales,
    const float* __restrict__ rows_info,
    const float* __restrict__ prefix,
    RowState* __restrict__ state,
    int first,
    int n,
    int K,
    int groups) {

    const size_t tiles =
        (static_cast<size_t>(n) + SEED_TILE - 1) / SEED_TILE;

    return q.parallel_for(
        sycl::nd_range<2>(
            sycl::range<2>(M, tiles * WG),
            sycl::range<2>(1, WG)),
        dependency,
        [=](sycl::nd_item<2> it)
            [[sycl::reqd_sub_group_size(16)]] {

            const int m = static_cast<int>(it.get_group(0));
            const int lid = static_cast<int>(it.get_local_id(1));

            if (state[m].zero != 0u)
                return;

            const size_t begin = it.get_group(1) * SEED_TILE;
            const size_t r = begin + 4 * lid;

            const float* scores =
                prefix + static_cast<size_t>(m) * n;

            uint32_t best = 0u;

            if (r + 3 < static_cast<size_t>(n)) {
                const sycl::float4 v = load_f4(scores + r);

                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint32_t local =
                        static_cast<uint32_t>(4 * lid + t);

                    const uint32_t key =
                        (ordered_estimate(v[t]) & 0xfffffe00u) |
                        (511u - local);

                    best = sycl::max(best, key);
                }
            } else {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (r + t < static_cast<size_t>(n)) {
                        const uint32_t local =
                            static_cast<uint32_t>(4 * lid + t);

                        const uint32_t key =
                            (ordered_estimate(scores[r + t]) &
                             0xfffffe00u) |
                            (511u - local);

                        best = sycl::max(best, key);
                    }
                }
            }

            const uint32_t maximum = sycl::reduce_over_group(
                it.get_group(), best, sycl::maximum<uint32_t>());

            const size_t chosen =
                begin + static_cast<size_t>(511u - (maximum & 511u));

            const size_t row = static_cast<size_t>(first) + chosen;

            const int8_t* wr =
                w8 + row * static_cast<size_t>(K);

            const sycl::half* sr =
                scales + row * static_cast<size_t>(groups);

            const float partial = q8_partial<WG>(
                lid, x + m * K, wr, sr, K);

            const float score = sycl::reduce_over_group(
                it.get_group(), partial, sycl::plus<float>());

            if (lid == 0) {
                const Interval interval = interval_from_score(
                    score,
                    state[m].norm,
                    rows_info[2 * row + 1],
                    K,
                    true);

                AtomicU32(state[m].seed).fetch_max(interval.lower);
            }
        });
}

// ------------------------------------------------------------------
// Deferred group-error refinement.
// ------------------------------------------------------------------

inline float weighted_error4(
    const sycl::uchar4& er,
    const sycl::float4& a,
    float acc) {

    acc = sycl::fma(static_cast<float>(er[0]), a[0], acc);
    acc = sycl::fma(static_cast<float>(er[1]), a[1], acc);
    acc = sycl::fma(static_cast<float>(er[2]), a[2], acc);
    acc = sycl::fma(static_cast<float>(er[3]), a[3], acc);

    return acc;
}

template <int M, int FixedGroups>
inline void group_error_mass(
    sycl::sub_group sg,
    int lane,
    const uint8_t* __restrict__ er,
    const float* __restrict__ mass,
    int dynamic_groups,
    float (&result)[M]) {

    const int groups =
        FixedGroups != 0 ? FixedGroups : dynamic_groups;

    float acc[M] = {};

    if constexpr (FixedGroups == 64 || FixedGroups == 128) {
        #pragma unroll
        for (int p = 0; p < FixedGroups; p += 4 * SG) {
            const int g = p + 4 * lane;

            const sycl::uchar4 e =
                load_vector<sycl::uchar4>(er + g);

            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const sycl::float4 a =
                    load_f4(mass + m * FixedGroups + g);

                acc[m] = weighted_error4(e, a, acc[m]);
            }
        }
    } else {
        const int full = groups & ~3;

        #pragma unroll 1
        for (int g = 4 * lane; g < full; g += 4 * SG) {
            const sycl::uchar4 e =
                load_vector<sycl::uchar4>(er + g);

            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const sycl::float4 a =
                    load_f4(mass + m * groups + g);

                acc[m] = weighted_error4(e, a, acc[m]);
            }
        }

        const int g = full + lane;

        if (g < groups) {
            const float e = static_cast<float>(er[g]);

            #pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] = sycl::fma(
                    e, mass[m * groups + g], acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float total = sycl::reduce_over_group(
            sg, acc[m], sycl::plus<float>());

        result[m] =
            total * ((1.0f + 0x1p-14f) / 255.0f);
    }
}

// ------------------------------------------------------------------
// Compact the surviving lane masks into cooperative Q8 dot products.
// All comparisons that discard a row require strict separation.
// ------------------------------------------------------------------

inline void rescore_mask(
    sycl::sub_group sg,
    int lane,
    int begin,
    int m,
    int first,
    int n,
    int K,
    int groups,
    uint32_t mask,
    uint32_t my_bound,
    uint32_t seed,
    const float* __restrict__ x,
    const int8_t* __restrict__ w8,
    const sycl::half* __restrict__ scales,
    const float* __restrict__ rows_info,
    Candidate* __restrict__ candidates,
    RowState* __restrict__ state) {

    if (mask == 0u)
        return;

    const float norm = state[m].norm;
    const uint32_t bit = 1u << lane;

    uint32_t lower = seed;
    uint32_t my_upper = 0u;

    bool scored = false;

    while (mask != 0u) {
        const int chosen = static_cast<int>(sycl::ctz(mask));

        mask &= mask - 1u;

        const uint32_t chosen_bound =
            sycl::select_from_group(
                sg, my_bound, sycl::id<1>(chosen));

        if (chosen_bound < lower)
            continue;

        const size_t row =
            static_cast<size_t>(first) + begin + chosen;

        const Interval interval = q8_interval(
            sg,
            lane,
            x + m * K,
            w8,
            scales,
            rows_info,
            row,
            K,
            groups,
            norm);

        lower = sycl::max(lower, interval.lower);

        if (lane == chosen) {
            my_upper = interval.upper;
            scored = true;
        }
    }

    if (lane == 0 && lower > seed)
        AtomicU32(state[m].threshold).fetch_max(lower);

    const bool keep = scored && my_upper >= lower;

    const uint32_t survivors = sycl::reduce_over_group(
        sg, keep ? bit : 0u, sycl::plus<uint32_t>());

    if (survivors == 0u)
        return;

    uint32_t base = 0u;

    if (lane == 0) {
        base = AtomicU32(state[m].count).fetch_add(
            static_cast<uint32_t>(sycl::popcount(survivors)));
    }

    base = sycl::group_broadcast(sg, base, 0);

    if (keep) {
        const uint32_t rank =
            static_cast<uint32_t>(
                sycl::popcount(survivors & (bit - 1u)));

        const size_t offset = static_cast<size_t>(m) * n;

        candidates[offset + base + rank] = Candidate{
            static_cast<uint32_t>(first + begin + lane),
            my_upper
        };
    }
}

// ------------------------------------------------------------------
// Adaptive suffix streaming.
//
// Each subgroup independently owns sixteen vocabulary rows. No SLM
// or work-group barrier is necessary on this pass. A subgroup-wide
// predicate guards DPAS so every instruction has all sixteen lanes.
//
// The first test is before the first suffix load. Subsequent tests
// happen between complete eight-group spans. The final Q4 center
// flows directly into error refinement and Q8 interval rescoring.
// No second dense score/upper-bound array is materialized.
// ------------------------------------------------------------------

template <int M, int FixedGroups>
sycl::event complete_and_rescore(
    sycl::queue& q,
    const sycl::event& dependency,
    const float* __restrict__ x,
    const int8_t* __restrict__ w8,
    const sycl::half* __restrict__ w8_scales,
    const uint8_t* __restrict__ codes,
    const sycl::half* __restrict__ q4_scales,
    const sycl::half* __restrict__ biases,
    const uint8_t* __restrict__ errors,
    const float* __restrict__ rows_info,
    const PackedDigits* __restrict__ packed,
    const GroupSums<M>* __restrict__ sums,
    const float* __restrict__ prefix,
    const float* __restrict__ mass,
    Candidate* __restrict__ candidates,
    RowState* __restrict__ state,
    int first,
    int n,
    int K,
    int dynamic_groups) {

    const int groups =
        FixedGroups != 0 ? FixedGroups : dynamic_groups;

    constexpr int SUFFIX_WG = 64;
    constexpr int SUFFIX_SGS = SUFFIX_WG / SG;

    const size_t wgs =
        (static_cast<size_t>(n) + SUFFIX_WG - 1) / SUFFIX_WG;

    return q.parallel_for(
        sycl::nd_range<1>(
            wgs * SUFFIX_WG, static_cast<size_t>(SUFFIX_WG)),
        dependency,
        [=](sycl::nd_item<1> it)
            [[sycl::reqd_sub_group_size(16)]] {

            const sycl::sub_group sg = it.get_sub_group();

            const int lane =
                static_cast<int>(sg.get_local_linear_id());

            const int sid =
                static_cast<int>(sg.get_group_linear_id());

            const int begin =
                (static_cast<int>(it.get_group(0)) * SUFFIX_SGS +
                 sid) * SG;

            if (begin >= n)
                return;

            const int r = begin + lane;
            const bool valid = r < n;
            const int safe_r = sycl::min(r, n - 1);

            const size_t row =
                static_cast<size_t>(first) + safe_r;

            const sycl::float2 info =
                load_vector<sycl::float2>(rows_info + 2 * row);

            const float e = info[0];
            const float wmax = info[1];

            float center[M];
            uint32_t seed[M];
            bool enabled[M];

            #pragma unroll
            for (int m = 0; m < M; ++m) {
                center[m] =
                    prefix[static_cast<size_t>(m) * n + safe_r];

                seed[m] = state[m].seed;

                enabled[m] = valid && state[m].zero == 0u;
            }

            if constexpr (FixedGroups != 0) {
                constexpr int PREFIX_G = FixedGroups / 2;
                constexpr int SUFFIX_TILES = PREFIX_G / TILE_G;

                // The serial suffix accumulation has at most 128
                // floating-point multiply-adds on a score path.
                constexpr float ROUNDING =
                    (128.0f + 4.0f * static_cast<float>(PREFIX_G)) *
                    0x1p-23f;

                const size_t group_base =
                    row * static_cast<size_t>(FixedGroups);

                const float slope = sycl::fmax(0.0f, wmax - e);

                const bool valid_info =
                    finite_float(e) && finite_float(wmax) &&
                    e >= 0.0f && wmax >= 0.0f;

                float original[M];
                float base_radius[M];
                float cutoff[M];

                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    original[m] = center[m];

                    base_radius[m] = sycl::fma(
                        e,
                        state[m].qnorm,
                        wmax * state[m].residual);

                    cutoff[m] =
                        seed[m] != 0u
                            ? unordered_score(seed[m])
                            : negative_infinity();
                }

                Accumulator<M> acc = {};

                // One rolled outer loop keeps the live DPAS
                // operands bounded independently of K.
                #pragma unroll 1
                for (int tile = 0; tile < SUFFIX_TILES; ++tile) {
                    const int remaining = SUFFIX_TILES - tile;

                    bool need_tile = false;

                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const float upper = partial_upper(
                            center[m],
                            base_radius[m],
                            slope,
                            state[m].tail[remaining - 1]);

                        // Nonfinite arithmetic is always handled
                        // conservatively by retaining the row.
                        const bool rejected =
                            valid_info &&
                            finite_float(upper) &&
                            upper < cutoff[m];

                        enabled[m] = enabled[m] && !rejected;

                        need_tile = need_tile || enabled[m];
                    }

                    if (!sycl::any_of_group(sg, need_tile))
                        return;

                    const int g = PREFIX_G + TILE_G * tile;

                    xmx_tile8<M, true>(
                        acc,
                        codes,
                        q4_scales,
                        biases,
                        packed,
                        sums,
                        group_base + static_cast<size_t>(g),
                        g,
                        lane);

                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        center[m] = padded_extension(
                            original[m],
                            acc.score[m],
                            state[m].step,
                            acc.magnitude,
                            state[m].qnorm,
                            ROUNDING);
                    }
                }
            }

            const uint32_t bit = 1u << lane;

            uint32_t bound[M];
            bool active[M];

            bool any = false;

            #pragma unroll
            for (int m = 0; m < M; ++m) {
                bound[m] = certified_upper(
                    center[m],
                    state[m].qnorm,
                    e,
                    wmax,
                    state[m].residual);

                active[m] = enabled[m] && bound[m] >= seed[m];

                any = any || active[m];
            }

            if (!sycl::any_of_group(sg, any))
                return;

            const uint32_t refine_bits =
                any && e > 0.0f && finite_float(e) ? bit : 0u;

            uint32_t refine_mask = sycl::reduce_over_group(
                sg, refine_bits, sycl::plus<uint32_t>());

            while (refine_mask != 0u) {
                const int chosen =
                    static_cast<int>(sycl::ctz(refine_mask));

                refine_mask &= refine_mask - 1u;

                const size_t chosen_row =
                    static_cast<size_t>(first) + begin + chosen;

                const uint8_t* er =
                    errors + chosen_row * static_cast<size_t>(groups);

                float weighted[M];

                group_error_mass<M, FixedGroups>(
                    sg, lane, er, mass, groups, weighted);

                if (lane == chosen) {
                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        if (active[m]) {
                            const uint32_t fine = certified_upper(
                                center[m],
                                weighted[m],
                                e,
                                wmax,
                                state[m].residual);

                            bound[m] = sycl::min(bound[m], fine);

                            active[m] = bound[m] >= seed[m];
                        }
                    }
                }
            }

            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint32_t mask = sycl::reduce_over_group(
                    sg,
                    active[m] ? bit : 0u,
                    sycl::plus<uint32_t>());

                rescore_mask(
                    sg,
                    lane,
                    begin,
                    m,
                    first,
                    n,
                    K,
                    groups,
                    mask,
                    bound[m],
                    seed[m],
                    x,
                    w8,
                    w8_scales,
                    rows_info,
                    candidates,
                    state);
            }
        });
}

// ------------------------------------------------------------------
// Exact evaluation of all Q8 intervals still overlapping the global
// lower endpoint. There is no candidate-count limit or top-k
// assumption. The worst case evaluates every vocabulary row.
// ------------------------------------------------------------------

template <int M>
sycl::event exact_refinement(
    sycl::queue& q,
    const sycl::event& dependency,
    const float* __restrict__ x,
    const int8_t* __restrict__ w8,
    const sycl::half* __restrict__ scales,
    const Candidate* __restrict__ candidates,
    const RowState* __restrict__ state,
    ExactScore* __restrict__ partial,
    int n,
    int K,
    int groups) {

    return q.submit([&](sycl::handler& h) {
        h.depends_on(dependency);

        sycl::local_accessor<int32_t, 1> bins(
            sycl::range<1>(NDIGITS * WG + NDIGITS), h);

        h.parallel_for(
            sycl::nd_range<2>(
                sycl::range<2>(M, EXACT_WGS * WG),
                sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> it)
                [[sycl::reqd_sub_group_size(16)]] {

                const int m = static_cast<int>(it.get_group(0));
                const int gid = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));

                const sycl::sub_group sg = it.get_sub_group();

                const int lane =
                    static_cast<int>(sg.get_local_linear_id());

                const int sid =
                    static_cast<int>(sg.get_group_linear_id());

                const uint32_t count = state[m].count;

                const uint32_t threshold =
                    sycl::max(state[m].seed, state[m].threshold);

                const size_t out =
                    static_cast<size_t>(m) * EXACT_WGS + gid;

                if (static_cast<uint32_t>(gid) >= count) {
                    if (lid == 0)
                        partial[out].index = -1;

                    return;
                }

                const float* xr = x + m * K;

                const Candidate* list =
                    candidates + static_cast<size_t>(m) * n;

                ExactScore best = {};
                best.index = -1;

                for (uint32_t p = static_cast<uint32_t>(gid);
                     p < count;
                     p += EXACT_WGS) {

                    const Candidate candidate = list[p];

                    if (candidate.upper < threshold)
                        continue;

                    const size_t row = candidate.row;

                    const int8_t* wr =
                        w8 + row * static_cast<size_t>(K);

                    const sycl::half* sr =
                        scales + row * static_cast<size_t>(groups);

                    #pragma unroll
                    for (int d = 0; d < NDIGITS; ++d)
                        bins[d * WG + lid] = 0;

                    #pragma unroll 1
                    for (int c = lid; c < K; c += WG) {
                        const uint32_t xb =
                            sycl::bit_cast<uint32_t>(xr[c]);

                        const uint32_t hb =
                            static_cast<uint32_t>(
                                sycl::bit_cast<uint16_t>(sr[c >> 5]));

                        const int32_t code =
                            static_cast<int32_t>(wr[c]);

                        const uint32_t xe = (xb >> 23) & 255u;
                        const uint32_t he = (hb >> 10) & 31u;

                        const uint32_t xm =
                            (xb & 0x007fffffu) |
                            (xe != 0u ? 0x00800000u : 0u);

                        const uint32_t hm =
                            (hb & 0x03ffu) |
                            (he != 0u ? 0x0400u : 0u);

                        const uint32_t shift =
                            sycl::max(xe, 1u) +
                            sycl::max(he, 1u) - 2u;

                        const int d = static_cast<int>(shift >> 4);

                        const uint32_t magnitude =
                            static_cast<uint32_t>(
                                code < 0 ? -code : code);

                        const uint64_t product =
                            (static_cast<uint64_t>(xm) *
                             static_cast<uint64_t>(hm * magnitude))
                            << (shift & 15u);

                        const uint32_t negative =
                            (xb >> 31) ^ (hb >> 15) ^
                            static_cast<uint32_t>(code < 0);

                        const int sign = negative ? -1 : 1;

                        const int v0 =
                            static_cast<int>(product & 0xffffu);

                        const int v1 =
                            static_cast<int>((product >> 16) & 0xffffu);

                        const int v2 =
                            static_cast<int>((product >> 32) & 0xffffu);

                        const int v3 =
                            static_cast<int>((product >> 48) & 0xffffu);

                        bins[(d + 0) * WG + lid] += sign * v0;
                        bins[(d + 1) * WG + lid] += sign * v1;
                        bins[(d + 2) * WG + lid] += sign * v2;
                        bins[(d + 3) * WG + lid] += sign * v3;
                    }

                    it.barrier(sycl::access::fence_space::local_space);

                    for (int d = sid; d < NDIGITS; d += SGS) {
                        int sum = 0;

                        #pragma unroll
                        for (int t = 0; t < SGS; ++t)
                            sum += bins[d * WG + lane + t * SG];

                        sum = sycl::reduce_over_group(
                            sg, sum, sycl::plus<int>());

                        if (lane == 0)
                            bins[NDIGITS * WG + d] = sum;
                    }

                    it.barrier(sycl::access::fence_space::local_space);

                    if (lid == 0) {
                        ExactScore current = {};

                        current.index =
                            static_cast<int32_t>(candidate.row);

                        int carry = 0;

                        #pragma unroll
                        for (int i = 0; i < NWORDS; ++i) {
                            const int low =
                                bins[NDIGITS * WG + 2 * i] + carry;

                            carry = low >> 16;

                            const int high =
                                bins[NDIGITS * WG + 2 * i + 1] + carry;

                            carry = high >> 16;

                            current.word[i] =
                                (static_cast<uint32_t>(low) & 0xffffu) |
                                (static_cast<uint32_t>(high) << 16);
                        }

                        if (better_exact(current, best))
                            best = current;
                    }

                    it.barrier(sycl::access::fence_space::local_space);
                }

                if (lid == 0)
                    partial[out] = best;
            });
    });
}

// ------------------------------------------------------------------
// Exact winner selection and cross-chunk merge.
// ------------------------------------------------------------------

template <int M>
sycl::event finish_argmax(
    sycl::queue& q,
    const sycl::event& dependency,
    const ExactScore* __restrict__ partial,
    RowState* __restrict__ state,
    float* __restrict__ values,
    int32_t* __restrict__ indices,
    int32_t* __restrict__ ok,
    bool last) {

    return q.parallel_for(
        sycl::nd_range<1>(
            static_cast<size_t>(M * EXACT_WGS),
            static_cast<size_t>(EXACT_WGS)),
        dependency,
        [=](sycl::nd_item<1> it)
            [[sycl::reqd_sub_group_size(16)]] {

            const int m = static_cast<int>(it.get_group(0));
            const int lid = static_cast<int>(it.get_local_id(0));

            if (state[m].zero != 0u) {
                if (lid == 0 && last) {
                    indices[m] = 0;
                    values[m] = 0.0f;
                    ok[m] = 1;
                }

                return;
            }

            const ExactScore* block =
                partial + static_cast<size_t>(m) * EXACT_WGS;

            const int idx = block[lid].index;
            bool active = idx >= 0;

            const int first_valid = sycl::reduce_over_group(
                it.get_group(),
                active ? lid : EXACT_WGS,
                sycl::minimum<int>());

            const int last_valid = sycl::reduce_over_group(
                it.get_group(),
                active ? lid : -1,
                sycl::maximum<int>());

            int winner = first_valid;

            if (first_valid < last_valid) {
                #pragma unroll
                for (int i = NWORDS - 1; i >= 0; --i) {
                    const uint32_t sign =
                        i == NWORDS - 1 ? 0x80000000u : 0u;

                    const uint32_t v =
                        active ? (block[lid].word[i] ^ sign) : 0u;

                    const uint32_t best = sycl::reduce_over_group(
                        it.get_group(), v, sycl::maximum<uint32_t>());

                    active = active && v == best;
                }

                const int best_index = sycl::reduce_over_group(
                    it.get_group(),
                    active ? idx : 0x7fffffff,
                    sycl::minimum<int>());

                winner = sycl::reduce_over_group(
                    it.get_group(),
                    active && idx == best_index ? lid : EXACT_WGS,
                    sycl::minimum<int>());
            }

            if (lid == 0) {
                ExactScore best = state[m].previous;

                if (winner < EXACT_WGS) {
                    const ExactScore current = block[winner];

                    if (better_exact(current, best))
                        best = current;
                }

                if (last) {
                    indices[m] = best.index;

                    values[m] =
                        best.index >= 0 ? exact_to_float(best) : 0.0f;

                    ok[m] = best.index >= 0 ? 1 : 0;
                } else {
                    state[m].previous = best;
                    state[m].seed = 0u;
                    state[m].threshold = 0u;
                    state[m].count = 0u;
                }
            }
        });
}

// ------------------------------------------------------------------
// Shape-specialized pipeline.
// ------------------------------------------------------------------

template <int M, int FixedGroups>
sycl::event process_chunk(
    sycl::queue& q,
    const sycl::event& ready,
    const float* x,
    const int8_t* w8_codes,
    const sycl::half* w8_scales,
    const uint8_t* q4_codes,
    const sycl::half* q4_scales,
    const sycl::half* q4_biases,
    const uint8_t* err,
    const float* rows_info,
    const PackedDigits* packed,
    const GroupSums<M>* sums,
    const float* mass,
    float* prefix,
    Candidate* candidates,
    RowState* state,
    ExactScore* partial,
    float* values,
    int32_t* indices,
    int32_t* ok,
    int first,
    int n,
    int K,
    int groups,
    bool last) {

    const sycl::event streamed = stream_prefix<M, FixedGroups>(
        q,
        ready,
        q4_codes,
        q4_scales,
        q4_biases,
        packed,
        sums,
        state,
        prefix,
        first,
        n,
        groups);

    const sycl::event seeded = seed_threshold<M>(
        q,
        streamed,
        x,
        w8_codes,
        w8_scales,
        rows_info,
        prefix,
        state,
        first,
        n,
        K,
        groups);

    const sycl::event filtered = complete_and_rescore<M, FixedGroups>(
        q,
        seeded,
        x,
        w8_codes,
        w8_scales,
        q4_codes,
        q4_scales,
        q4_biases,
        err,
        rows_info,
        packed,
        sums,
        prefix,
        mass,
        candidates,
        state,
        first,
        n,
        K,
        groups);

    const sycl::event refined = exact_refinement<M>(
        q,
        filtered,
        x,
        w8_codes,
        w8_scales,
        candidates,
        state,
        partial,
        n,
        K,
        groups);

    return finish_argmax<M>(
        q,
        refined,
        partial,
        state,
        values,
        indices,
        ok,
        last);
}

// ------------------------------------------------------------------
// Scratch layout.
//
// No allocations or host synchronization. Each row has one prefix
// score and one worst-case candidate slot per activation. Vocabulary
// sizes exceeding scratch capacity are certified in independent
// chunks whose exact maxima are merged by finish_argmax.
// ------------------------------------------------------------------

template <int M>
void launch_impl(
    sycl::queue& q,
    const float* x,
    const int8_t* w8_codes,
    const sycl::half* w8_scales,
    const uint8_t* q4_codes,
    const sycl::half* q4_scales,
    const sycl::half* q4_biases,
    const uint8_t* err,
    const float* rows_info,
    float* values,
    int32_t* indices,
    int32_t* ok,
    void* scratch,
    size_t scratch_bytes,
    int N,
    int K) {

    const int groups = K / 32;

    char* base = static_cast<char*>(scratch);
    size_t off = 0;

    auto* state = reinterpret_cast<RowState*>(base + off);

    off += align64(static_cast<size_t>(M) * sizeof(RowState));

    auto* packed = reinterpret_cast<PackedDigits*>(base + off);

    off += align64(
        static_cast<size_t>(groups) * SG * sizeof(PackedDigits));

    auto* sums = reinterpret_cast<GroupSums<M>*>(base + off);

    off += align64(
        static_cast<size_t>(groups) * sizeof(GroupSums<M>));

    auto* mass = reinterpret_cast<float*>(base + off);

    off += align64(
        static_cast<size_t>(M) * groups * sizeof(float));

    auto* partial = reinterpret_cast<ExactScore*>(base + off);

    off += align64(
        static_cast<size_t>(M) * EXACT_WGS * sizeof(ExactScore));

    const size_t bytes_per_row =
        static_cast<size_t>(M) *
        (sizeof(float) + sizeof(Candidate));

    size_t capacity = (scratch_bytes - off) / bytes_per_row;

    capacity &= ~size_t(511);

    if (capacity > static_cast<size_t>(N))
        capacity = (static_cast<size_t>(N) + 511) & ~size_t(511);

    if (capacity > 0x7ffffc00u)
        capacity = 0x7ffffc00u;

    auto* prefix = reinterpret_cast<float*>(base + off);

    off += capacity * M * sizeof(float);

    auto* candidates = reinterpret_cast<Candidate*>(base + off);

    sycl::event ready = prepare_activation<M>(
        q,
        x,
        packed,
        sums,
        mass,
        state,
        K,
        groups);

    const bool aligned =
        ((reinterpret_cast<uintptr_t>(q4_codes) |
          reinterpret_cast<uintptr_t>(q4_scales) |
          reinterpret_cast<uintptr_t>(q4_biases)) & 7u) == 0u;

    int first = 0;

    while (first < N) {
        const size_t remaining = static_cast<size_t>(N - first);

        const int n = static_cast<int>(
            remaining < capacity ? remaining : capacity);

        const bool last = n == N - first;

        if (groups == 64 && aligned) {
            ready = process_chunk<M, 64>(
                q, ready,
                x, w8_codes, w8_scales,
                q4_codes, q4_scales, q4_biases,
                err, rows_info,
                packed, sums, mass,
                prefix, candidates, state, partial,
                values, indices, ok,
                first, n, K, groups, last);
        } else if (groups == 128 && aligned) {
            ready = process_chunk<M, 128>(
                q, ready,
                x, w8_codes, w8_scales,
                q4_codes, q4_scales, q4_biases,
                err, rows_info,
                packed, sums, mass,
                prefix, candidates, state, partial,
                values, indices, ok,
                first, n, K, groups, last);
        } else {
            ready = process_chunk<M, 0>(
                q, ready,
                x, w8_codes, w8_scales,
                q4_codes, q4_scales, q4_biases,
                err, rows_info,
                packed, sums, mass,
                prefix, candidates, state, partial,
                values, indices, ok,
                first, n, K, groups, last);
        }

        first += n;
    }
}

} // namespace

void launch_two_stage_head_argmax(
    sycl::queue& q,
    const float* x,
    const int8_t* w8_codes,
    const sycl::half* w8_scales,
    const uint8_t* q4_codes,
    const sycl::half* q4_scales,
    const sycl::half* q4_biases,
    const uint8_t* err,
    const float* rows_info,
    float* values,
    int32_t* indices,
    int32_t* ok,
    void* scratch,
    size_t scratch_bytes,
    int M,
    int N,
    int K) {

    if (M == 1) {
        launch_impl<1>(
            q,
            x,
            w8_codes,
            w8_scales,
            q4_codes,
            q4_scales,
            q4_biases,
            err,
            rows_info,
            values,
            indices,
            ok,
            scratch,
            scratch_bytes,
            N,
            K);
    } else {
        launch_impl<2>(
            q,
            x,
            w8_codes,
            w8_scales,
            q4_codes,
            q4_scales,
            q4_biases,
            err,
            rows_info,
            values,
            indices,
            ok,
            scratch,
            scratch_bytes,
            N,
            K);
    }
}
