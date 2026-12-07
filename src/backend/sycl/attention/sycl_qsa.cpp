// QSA kernels: the indexer's top-512 group selection and the sparse attention over the selected tokens.
// See sycl_qsa.h for the interface; docs/decisions/0045-qwen4.md for how the selection stays exact and its limits.

#include "backend/sycl/attention/sycl_qsa.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>

#include "backend/sycl/attention/sycl_qsa_xe.h"

namespace xs::sycl_be {
namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;
using half = sycl::half;

constexpr int kSg = 16;
constexpr int kK = QsaDims::kBudgetGroups;  // groups a query keeps
constexpr int kIH = QsaDims::kIndexHeads;
constexpr int kID = QsaDims::kIndexDim;
constexpr int kKs = kID / 16;      // DPAS depth steps over the index head dim
constexpr int kQiRow = kIH * kID;  // qi row stride
constexpr int kStep = 64;          // the most groups a step of the score kernel appends to a row (its buffer margin)

// Rigorous bound on |approximate dot - exact dot| for one (index head, group): kC1 * ||q_h|| * ||k_g||.
// q enters the matrix engines as two f16 parts of q * 2^e (e per row: the row's largest |q| lands in [2^14, 2^15)):
// the products are exact, and the f32 accumulation of the 256 of them (and the 32 DPAS accumulator inputs) errs by
// at most ~288 * 2^-23 * sum |q_i k_i| even if the adder truncated; the split leaves 2^-23 |q_i| (plus absolute terms
// 2^-39 max|q| that are far below). Both bounded by ||q|| ||k|| (Cauchy-Schwarz), then a safety factor 2. DPAS and
// the f32 -> f16 conversion keep subnormals (measured, probe/), so nothing is flushed.
constexpr float kC1 = 8.0e-5f;
constexpr float kLoShrink = 1.0f - 9.5367431640625e-7f;  // 1 - 2^-20: the f32 epilogue's own rounding
constexpr float kHiGrow = 1.0f + 9.5367431640625e-7f;

#if defined(__FAST_MATH__)
#error "sycl_qsa.cpp needs IEEE arithmetic (-fp-model=precise): the f16 splits and the fp64 rescoring rely on it"
#endif

// x = hi + lo with hi holding 11 significant bits (exact in f16 for |x| in the f16 normal range) and lo = x - hi
// exactly (Veltkamp). Not half(x) and x - float(half(x)): IGC folds float(half(x)) back to x, so that lo is 0.
struct F16Pair {
    short hi, lo;
};
inline F16Pair split_f16(float x) {
    const float t = x * 8193.0f;
    const float h = t - (t - x);
    return {sycl::bit_cast<short>(static_cast<half>(h)), sycl::bit_cast<short>(static_cast<half>(x - h))};
}
// 2^e with the largest magnitude m landing in [2^14, 2^15) (1 for m == 0).
inline int f16_exponent(float m) {
    return m > 0.0f ? 14 - sycl::ilogb(m) : 0;
}

constexpr int kUcapWg = 512;  // band members a resolving work-group holds in local memory

int g_dbg_cap = 0;
int g_dbg_ucap = 0;
uint32_t* g_dbg_stats = nullptr;
std::vector<std::pair<const char*, sycl::event>>* g_dbg_events = nullptr;  // kernel events (tests only)
inline sycl::event note(const char* name, sycl::event e) {
    if (g_dbg_events != nullptr) g_dbg_events->emplace_back(name, e);
    return e;
}  // device counters: rows by path, band sizes, compactions (tests only)

enum Stat {
    kStatBand = 0,
    kStatBandFallback,
    kStatOverflow,
    kStatBandSum,
    kStatBandMax,
    kStatCompactions,
    kStatZeroTies,
    kStatCount
};
inline void stat_add(uint32_t* st, int i, uint32_t x) {
    if (st != nullptr)
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(st[i]).fetch_add(x);
}
inline void stat_max(uint32_t* st, int i, uint32_t x) {
    if (st != nullptr)
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(st[i]).fetch_max(x);
}

int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}
int64_t round_up(int64_t a, int64_t b) {
    return ceil_div(a, b) * b;
}
size_t align64(size_t x) {
    return (x + 63) & ~size_t{63};
}

inline uint32_t fbits(float x) {
    return sycl::bit_cast<uint32_t>(x);
}
inline float bitsf(uint32_t x) {
    return sycl::bit_cast<float>(x);
}
inline uint32_t lanes_below(int lane) {
    return (1u << lane) - 1u;
}
inline uint32_t ballot(sycl::sub_group sg, bool p) {
    uint32_t m = 0;
    sycl::ext::oneapi::group_ballot(sg, p).extract_bits(m);
    return m;
}

using LocalAtomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>;

// ----------------------------------------------------------------------------------------------------------------
// The exact score key of a group: S = sum_h relu(dot_h), dot_h = sum_b p_b, p_b = sum_{i < 16} q[h][16 b + i] k[16 b +
// i] (b = 0..7), every sum in double in that fixed order (each product of an f32 and an f16 value is exact in double,
// so a fused multiply-add rounds the same). The reference (qsa_ref.hpp) evaluates the same expression. The division by
// sqrt(128) of the model's score is a positive scale that leaves the order unchanged, so it is left out of the key.
// (Blocks of 16 let a sub-group compute the 8 partial sums of many dots side by side: fp64 latency is ~130 cycles.)
constexpr int kExBlk = 16;
constexpr int kExBlocks = kID / kExBlk;
template <typename QPtr>
inline double exact_key(QPtr q, const half* kg, int64_t g) {
    const half* k = kg + g * kID;
    double s = 0.0;
    for (int h = 0; h < kIH; ++h) {
        double d = 0.0;
        for (int b = 0; b < kExBlocks; ++b) {
            double p = 0.0;
            for (int i = 0; i < kExBlk; ++i) {
                const int x = b * kExBlk + i;
                p += static_cast<double>(q[h * kID + x]) * static_cast<double>(static_cast<float>(k[x]));
            }
            d += p;
        }
        s += d > 0.0 ? d : 0.0;
    }
    return s;
}

// The same expression (identical rounding) with its 32 independent block sums (4 heads x 8 blocks) interleaved: the
// dependent chain is 16 + 8 + 4 operations instead of 512 (fp64 latency ~130 cycles).
template <typename QPtr>
inline double exact_key_ilp(QPtr q, const half* kg, int64_t g) {
    const half* k = kg + g * kID;
    double p[kIH][kExBlocks];
#pragma unroll
    for (int h = 0; h < kIH; ++h)
#pragma unroll
        for (int b = 0; b < kExBlocks; ++b)
            p[h][b] = 0.0;
#pragma unroll 4
    for (int i = 0; i < kExBlk; ++i) {
        sycl::vec<half, 8> kv;  // k[b * 16 + i] for b = 0..7
#pragma unroll
        for (int b = 0; b < kExBlocks; ++b)
            kv[b] = k[b * kExBlk + i];
#pragma unroll
        for (int h = 0; h < kIH; ++h)
#pragma unroll
            for (int b = 0; b < kExBlocks; ++b)
                p[h][b] +=
                    static_cast<double>(q[h * kID + b * kExBlk + i]) * static_cast<double>(static_cast<float>(kv[b]));
    }
    double s = 0.0;
#pragma unroll
    for (int h = 0; h < kIH; ++h) {
        double d = 0.0;
#pragma unroll
        for (int b = 0; b < kExBlocks; ++b)
            d += p[h][b];
        s += d > 0.0 ? d : 0.0;
    }
    return s;
}

// ----------------------------------------------------------------------------------------------------------------
// A row's retained candidates: `nseg` segments (one per split of the score kernel) of `cap` entries (lo, hi, g),
// each in ascending g, segment s holding groups below segment s + 1's.
struct BufView {
    const float* lo;
    const float* hi;
    const int32_t* gid;
    const int32_t* hdr;  // per segment: n, tau (float bits), overflow, unused
    int64_t cap;
    int nseg;
    int n0;      // >= 0: the count of a single segment (hdr not read)
    float tau0;  // ... and its tau
    int n(int s) const { return n0 >= 0 ? n0 : hdr[s * 4]; }
    bool certain_zero(int s, int j) const { return hi[at(s, j)] == 0.0f; }
    float tau(int s) const { return n0 >= 0 ? tau0 : sycl::bit_cast<float>(hdr[s * 4 + 1]); }
    int64_t at(int s, int j) const { return s * cap + j; }
    int32_t g(int s, int j) const { return gid[at(s, j)]; }
};
// Every visible group: segments of 256 consecutive groups.
struct AllView {
    int64_t vis;
    int nseg;
    int n(int s) const { return static_cast<int>(std::min<int64_t>(256, vis - int64_t{s} * 256)); }
    int32_t g(int s, int j) const { return s * 256 + j; }
    bool certain_zero(int, int) const { return false; }
};

// A team: a sub-group, or a work-group of 16-lane sub-groups. Its sub-groups take the segments round robin, their
// lanes the entries of a segment.
template <typename Grp>
struct Team {
    Grp grp;
    sycl::sub_group sg;
    int id, size, lane, sgid, nsg;
    void barrier() const { sycl::group_barrier(grp); }
    template <typename T>
    T sum(T x) const {
        return sycl::reduce_over_group(grp, x, sycl::plus<T>());
    }
    template <typename T>
    T max(T x) const {
        return sycl::reduce_over_group(grp, x, sycl::maximum<T>());
    }
    template <typename T>
    T excl(T x) const {
        return sycl::exclusive_scan_over_group(grp, x, sycl::plus<T>());
    }
};
inline Team<sycl::sub_group> sub_group_team(sycl::nd_item<1> it) {
    const sycl::sub_group sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    return {sg, sg, lane, kSg, lane, 0, 1};
}
inline Team<sycl::group<1>> work_group_team(sycl::nd_item<1> it) {
    const sycl::sub_group sg = it.get_sub_group();
    return {it.get_group(),
            sg,
            static_cast<int>(it.get_local_linear_id()),
            static_cast<int>(it.get_local_range(0)),
            static_cast<int>(sg.get_local_linear_id()),
            static_cast<int>(sg.get_group_linear_id()),
            static_cast<int>(sg.get_group_linear_range())};
}

constexpr int kBatch = 4;  // entries a lane loads before using them (global scans are latency-bound)

// For every entry of the view: use(load(s, j)), shared by the team, in no order. Each lane issues kBatch loads before
// using their results.
template <typename TeamT, typename View, typename Load, typename Use>
inline void team_each(const TeamT& tm, const View& v, Load&& load, Use&& use) {
    using X = decltype(load(0, 0));
    for (int s = tm.sgid; s < v.nseg; s += tm.nsg) {
        const int n = v.n(s);
        for (int j0 = tm.lane; j0 < n; j0 += kBatch * kSg) {
            X x[kBatch];
            bool ok[kBatch];
#pragma unroll
            for (int b = 0; b < kBatch; ++b) {
                const int j = j0 + b * kSg;
                ok[b] = j < n;
                x[b] = ok[b] ? load(s, j) : X{};
            }
#pragma unroll
            for (int b = 0; b < kBatch; ++b)
                if (ok[b]) use(x[b]);
        }
    }
}

template <typename Key>
struct KeyIf {
    Key key;
    bool member;
};

// The k-th largest (k >= 1, counting multiplicity) of the unsigned keys key(s, j) of the entries with member(s, j),
// by radix select on 8-bit digits; *above: how many keys are greater. `hist`: 256 words of local memory.
template <typename Key, typename TeamT, typename View, typename Member, typename KeyF>
Key team_kth(const TeamT& tm, uint32_t* hist, const View& v, int64_t k, Member&& member, KeyF&& key, int64_t* above) {
    constexpr int kBits = sizeof(Key) * 8;
    const int64_t k0 = k;
    Key prefix = 0, mask = 0;
    const int bpi = 256 / tm.size;  // bins per team member (team sizes divide 256)
    for (int shift = kBits - 8; shift >= 0; shift -= 8) {
        for (int b = tm.id; b < 256; b += tm.size)
            hist[b] = 0;
        tm.barrier();
        team_each(
            tm, v,
            [&](int s, int j) {
                const bool m = member(s, j);
                return KeyIf<Key>{m ? key(s, j) : Key{0}, m};
            },
            [&](const KeyIf<Key>& x) {
                if (x.member && (x.key & mask) == prefix)
                    LocalAtomic(hist[static_cast<int>((x.key >> shift) & 255)]).fetch_add(1u);
            });
        tm.barrier();
        // bins in descending order: member i holds bins 255 - i * bpi .. 255 - i * bpi - bpi + 1
        int64_t local = 0;
        for (int e = 0; e < bpi; ++e)
            local += hist[255 - tm.id * bpi - e];
        const int64_t before = tm.excl(local);
        int digit = -1;
        int64_t knew = 0;
        if (before < k && k <= before + local) {
            int64_t acc = before;
            for (int e = 0; e < bpi; ++e) {
                const int64_t c = hist[255 - tm.id * bpi - e];
                if (acc + c >= k) {
                    digit = 255 - tm.id * bpi - e;
                    knew = k - acc;
                    break;
                }
                acc += c;
            }
        }
        digit = tm.max(digit);
        k = tm.max(knew);
        tm.barrier();
        prefix |= static_cast<Key>(digit) << shift;
        mask |= static_cast<Key>(255) << shift;
    }
    *above = k0 - k;
    return prefix;
}

// Calls emit(s, j, i) for the entries with flag(s, j), i counting them in view order (segment, then entry).
// `counts`: nseg + 1 words of local memory. Returns how many were flagged.
template <typename TeamT, typename View, typename Flag, typename Emit>
int team_ordered(const TeamT& tm, int32_t* counts, const View& v, Flag&& flag, Emit&& emit) {
    for (int s = tm.sgid; s < v.nseg; s += tm.nsg) {
        const int n = v.n(s);
        int c = 0;
        for (int j0 = 0; j0 < n; j0 += kBatch * kSg) {
            bool f[kBatch];
#pragma unroll
            for (int b = 0; b < kBatch; ++b) {
                const int j = j0 + b * kSg + tm.lane;
                f[b] = j < n && flag(s, j);
            }
#pragma unroll
            for (int b = 0; b < kBatch; ++b)
                c += sycl::popcount(ballot(tm.sg, f[b]));
        }
        if (tm.lane == 0) counts[s] = c;
    }
    tm.barrier();
    {
        const int per = static_cast<int>(ceil_div(v.nseg, tm.size));
        const int b = std::min(v.nseg, tm.id * per), e = std::min(v.nseg, b + per);
        int local = 0;
        for (int s = b; s < e; ++s)
            local += counts[s];
        int run = tm.excl(local);
        const int total = tm.sum(local);
        tm.barrier();
        for (int s = b; s < e; ++s) {
            const int c = counts[s];
            counts[s] = run;
            run += c;
        }
        if (tm.id == 0) counts[v.nseg] = total;
    }
    tm.barrier();
    for (int s = tm.sgid; s < v.nseg; s += tm.nsg) {
        const int n = v.n(s);
        int base = counts[s];
        for (int j0 = 0; j0 < n; j0 += kBatch * kSg) {
            bool f[kBatch];
#pragma unroll
            for (int b = 0; b < kBatch; ++b) {
                const int j = j0 + b * kSg + tm.lane;
                f[b] = j < n && flag(s, j);
            }
#pragma unroll
            for (int b = 0; b < kBatch; ++b) {
                const uint32_t m = ballot(tm.sg, f[b]);
                if (f[b]) emit(s, j0 + b * kSg + tm.lane, base + sycl::popcount(m & lanes_below(tm.lane)));
                base += sycl::popcount(m);
            }
        }
    }
    tm.barrier();
    const int total = counts[v.nseg];
    tm.barrier();
    return total;
}

// Local memory of a resolving team: the histogram, segment counts and the band list.
struct ResolveSlm {
    uint32_t* hist;   // 256
    int32_t* counts;  // nseg + 1
    double* us;       // ucap: exact keys of the band
    int32_t* ug;      // ucap: their groups (ascending)
    int32_t* uc;      // ucap: chosen
    int ucap;
};
// Writes the r entries of the view's members that rank highest by (exact key desc, group asc), together with the
// entries with must(s, j), in ascending group order to out[0..). The exact keys are recomputed (fp64) on every pass:
// the path for rows whose band does not fit in local memory, or whose candidate buffer overflowed.
template <typename TeamT, typename View, typename Member, typename Must>
void select_exact_fallback(const TeamT& tm, const ResolveSlm& m, const View& v, const float* qrow, const half* kg,
                           int64_t r, Member&& member, Must&& must, int32_t* out) {
    const auto key = [&](int s, int j) {
        return v.certain_zero(s, j) ? uint64_t{0} : sycl::bit_cast<uint64_t>(exact_key(qrow, kg, v.g(s, j)));
    };
    int64_t above = 0;
    uint64_t th = 0;
    uint32_t gstar = 0;
    if (r > 0) {
        th = team_kth<uint64_t>(tm, m.hist, v, r, member, key, &above);
        // ties at the threshold: the first r - above of them by group, i.e. up to the (r - above)-th smallest group
        int64_t unused = 0;
        const auto eq = [&](int s, int j) { return member(s, j) && key(s, j) == th; };
        gstar = ~team_kth<uint32_t>(
            tm, m.hist, v, r - above, eq, [&](int s, int j) { return ~static_cast<uint32_t>(v.g(s, j)); }, &unused);
    }
    const auto chosen = [&](int s, int j) {
        if (must(s, j)) return true;
        if (r == 0 || !member(s, j)) return false;
        const uint64_t x = key(s, j);
        return x > th || (x == th && static_cast<uint32_t>(v.g(s, j)) <= gstar);
    };
    team_ordered(tm, m.counts, v, chosen, [&](int s, int j, int i) { out[i] = v.g(s, j); });
}

// Resolves one row (visible > 512) from its retained candidates and writes its 512 groups ascending to out.
template <typename TeamT>
void resolve_row(const TeamT& tm, const ResolveSlm& m, const BufView& v, const float* qrow, const half* kg, int64_t vis,
                 bool overflow, int32_t* out, uint32_t* stats) {
    if (overflow) {
        if (tm.id == 0) stat_add(stats, kStatOverflow, 1);
        const AllView all{vis, static_cast<int>(ceil_div(vis, 256))};
        select_exact_fallback(
            tm, m, all, qrow, kg, kK, [](int, int) { return true; }, [](int, int) { return false; }, out);
        return;
    }
    int64_t ntot = 0;
    float taumax = -1.0f;
    for (int s = 0; s < v.nseg; ++s) {
        ntot += v.n(s);
        taumax = sycl::fmax(taumax, v.tau(s));
    }
    const auto all = [](int, int) { return true; };
    int64_t above = 0;
    const float theta_lo = bitsf(
        team_kth<uint32_t>(tm, m.hist, v, kK, all, [&](int s, int j) { return fbits(v.lo[v.at(s, j)]); }, &above));
    float theta_hi = -1.0f;
    if (ntot > kK) {
        theta_hi = bitsf(team_kth<uint32_t>(
            tm, m.hist, v, kK + 1, all, [&](int s, int j) { return fbits(v.hi[v.at(s, j)]); }, &above));
    }
    theta_hi = sycl::fmax(theta_hi, taumax);
    const auto in_a = [&](int s, int j) { return v.lo[v.at(s, j)] > theta_hi; };
    const auto in_u = [&](int s, int j) { return !in_a(s, j) && v.hi[v.at(s, j)] >= theta_lo; };
    // the band splits into U_x (keys to compute) and U_0 (hi == 0: the key is exactly 0)
    const auto in_ux = [&](int s, int j) { return in_u(s, j) && v.hi[v.at(s, j)] > 0.0f; };
    int na = 0, nux = 0;
    team_each(
        tm, v, [&](int s, int j) { return (in_a(s, j) ? 1 : 0) + (in_ux(s, j) ? 2 : 0); },
        [&](int x) {
            na += x & 1;
            nux += x >> 1;
        });
    na = tm.sum(na);
    nux = tm.sum(nux);
    const int64_t r = kK - na;
    if (nux > m.ucap) {
        if (tm.id == 0) stat_add(stats, kStatBandFallback, 1);
        select_exact_fallback(tm, m, v, qrow, kg, r, in_u, in_a, out);
        return;
    }
    if (tm.id == 0) {
        stat_add(stats, kStatBand, 1);
        stat_add(stats, kStatBandSum, static_cast<uint32_t>(nux));
        stat_max(stats, kStatBandMax, static_cast<uint32_t>(nux));
    }
    // U_x: exact keys in local memory (ascending group)
    team_ordered(tm, m.counts, v, in_ux, [&](int s, int j, int i) { m.ug[i] = v.g(s, j); });
    for (int i = tm.id; i < nux; i += tm.size)
        m.us[i] = exact_key(qrow, kg, m.ug[i]);
    tm.barrier();
    int npos = 0;
    for (int i = tm.id; i < nux; i += tm.size)
        npos += m.us[i] > 0.0 ? 1 : 0;
    npos = tm.sum(npos);
    const auto find = [&](int32_t g) {
        int lo = 0, hi = nux;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (m.ug[mid] < g)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    };
    if (r <= npos) {
        // the r best of the positive keys, by (key desc, group asc)
        for (int i = tm.id; i < nux; i += tm.size) {
            const double x = m.us[i];
            int rank = 0;
            for (int j = 0; j < nux; ++j) {
                const double y = m.us[j];
                rank += (y > x || (y == x && j < i)) ? 1 : 0;
            }
            m.uc[i] = x > 0.0 && rank < r ? 1 : 0;
        }
        tm.barrier();
        team_ordered(
            tm, m.counts, v, [&](int s, int j) { return in_a(s, j) || (in_ux(s, j) && m.uc[find(v.g(s, j))]); },
            [&](int s, int j, int i) { out[i] = v.g(s, j); });
        return;
    }
    // every positive key, then the first r - npos groups whose key is exactly 0 (a tie broken by group)
    if (tm.id == 0) stat_add(stats, kStatZeroTies, 1);
    const auto zero = [&](int s, int j) {
        return in_u(s, j) && (v.hi[v.at(s, j)] == 0.0f || m.us[find(v.g(s, j))] == 0.0);
    };
    int64_t unused = 0;
    const uint32_t gstar = ~team_kth<uint32_t>(
        tm, m.hist, v, r - npos, zero, [&](int s, int j) { return ~static_cast<uint32_t>(v.g(s, j)); }, &unused);
    team_ordered(
        tm, m.counts, v,
        [&](int s, int j) {
            if (in_a(s, j)) return true;
            if (!in_u(s, j)) return false;
            if (zero(s, j)) return static_cast<uint32_t>(v.g(s, j)) <= gstar;
            return true;  // a positive key of U_x
        },
        [&](int s, int j, int i) { out[i] = v.g(s, j); });
}

// ----------------------------------------------------------------------------------------------------------------
// The k-th largest (1 <= k <= n <= 16 * kRegCap) of n non-negative floats x[0..n) in global memory, by a sub-group:
// the keys go to registers, the answer is built bit by bit from the highest bit in which the keys differ (a count of
// keys >= the candidate per bit). No atomics, no local memory.
constexpr int kRegCap = 68;  // 1088 entries
inline float sg_kth_largest(sycl::sub_group sg, int lane, const float* x, int n, int k) {
    uint32_t v[kRegCap];
    uint32_t vmin = 0xffffffffu, vmax = 0u;
#pragma unroll
    for (int e = 0; e < kRegCap; ++e) {
        const int j = e * kSg + lane;
        v[e] = j < n ? fbits(x[j]) : 0u;  // padding: 0, below or equal to every key, never changes the answer
        if (j < n) {
            vmin = sycl::min(vmin, v[e]);
            vmax = sycl::max(vmax, v[e]);
        }
    }
    vmin = sycl::reduce_over_group(sg, vmin, sycl::minimum<uint32_t>());
    vmax = sycl::reduce_over_group(sg, vmax, sycl::maximum<uint32_t>());
    const uint32_t diff = vmin ^ vmax;
    if (diff == 0) return bitsf(vmax);
    const int top = 31 - sycl::clz(diff);
    uint32_t t = vmax & ~((2u << top) - 1u);  // the bits all keys share
    for (int bit = top; bit >= 0; --bit) {
        const uint32_t cand = t | (1u << bit);
        int c = 0;
#pragma unroll
        for (int e = 0; e < kRegCap; ++e)
            c += v[e] >= cand ? 1 : 0;
        if (sycl::reduce_over_group(sg, c, sycl::plus<int>()) >= k) t = cand;
    }
    return bitsf(t);
}

// ----------------------------------------------------------------------------------------------------------------
// Score kernel: a sub-group owns two query tokens (8 rows: token x 4 index heads) and a chunk of groups. Per step of
// 16 * kTiles groups, S [8 rows x groups] = (q_hi + q_lo) K^T on the matrix engines: q in registers as A tiles (two
// f16 parts of q * 2^e), K^T tiles by transposed 2D block loads of kg (lane = group, K in pairs). A lane then holds
// its group's 4 head dots of both tokens and turns them into an interval [lo, hi] holding the exact key, from a bound
// kC1 * sum_i |q_i| |k_i| on each dot's error: kMode 0 bounds the sum by ||q|| ||k|| (norms of kg from a pre-pass),
// kMode 1 computes it with a third DPAS on |q| and |k| (small T, where the kernel waits on memory). Groups whose hi
// exceeds tau (the 512-th largest lo kept so far, from groups of lower index) are appended to the row's candidate
// buffer in global memory; a full buffer is compacted to hi >= its 512-th largest lo.
struct ScoreArgs {
    const float* qi;
    const half* kg;
    const int32_t* pos;
    const float* knorm;  // kMode 0
    int32_t* hdr;
    float* lo;
    float* hi;
    int32_t* gid;
    int64_t T, G, pairs, splits, chunk, cap;
    int msamp;  // splits > 1: each split reports its msamp-th largest lo (resolve's lower bound)
    uint32_t* stats;
};

template <int kMode, int kTiles>
struct ScoreKernel {
    ScoreArgs a;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int nsg = static_cast<int>(sg.get_group_linear_range());
        const auto w = static_cast<int64_t>(it.get_group(0));
        const int64_t split = w % a.splits;
        const int64_t pair = (w / a.splits) * nsg + sgid;
        if (pair >= a.pairs) return;

        int64_t tok[2], vis[2], gend[2], rowb[2];
        bool valid[2], act[2];
        const int64_t g_begin = split * a.chunk;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            tok[u] = 2 * pair + u;
            valid[u] = tok[u] < a.T;
            vis[u] = valid[u] ? (a.pos[tok[u]] + 1) / 4 : 0;
            act[u] = valid[u] && vis[u] > kK;
            gend[u] = act[u] ? std::min(g_begin + a.chunk, vis[u]) : g_begin;
            rowb[u] = (tok[u] * a.splits + split);
        }
        float tau[2] = {-1.0f, -1.0f};
        int n[2] = {0, 0};
        bool ovf[2] = {false, false};
        const int64_t g_stop = std::max(gend[0], gend[1]);

        if (g_stop > g_begin) {
            // q rows (token u, head h) = row 4u + h; lane l holds column l of each row of a 16-wide K step
            short8_v ahi[kKs], alo[kKs], aab[kKs];
            float ef[8], unscale[8];
            {
                float qv[kKs][8], qn2[8], qmx[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    qn2[i] = 0.0f;
                    qmx[i] = 0.0f;
                }
#pragma unroll
                for (int ks = 0; ks < kKs; ++ks) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int u = i / 4, h = i % 4;
                        const float x = valid[u] ? a.qi[tok[u] * kQiRow + h * kID + ks * 16 + lane] : 0.0f;
                        qv[ks][i] = x;
                        qn2[i] = sycl::fma(x, x, qn2[i]);
                        qmx[i] = sycl::fmax(qmx[i], sycl::fabs(x));
                    }
                }
                int qexp[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float qn = sycl::sqrt(sycl::reduce_over_group(sg, qn2[i], sycl::plus<float>()));
                    qexp[i] = f16_exponent(sycl::reduce_over_group(sg, qmx[i], sycl::maximum<float>()));
                    unscale[i] = sycl::ldexp(1.0f, -qexp[i]);
                    // kMode 0: the bound's factor of ||k||; kMode 1: of the |q| . |k| DPAS (|q| rounded to f16
                    // may lose 2^-11 relatively, the sum then 2^-11 more: 2^-9 covers both)
                    ef[i] = kMode == 0 ? kC1 * qn : kC1 * unscale[i] * (1.0f + 1.953125e-3f);
                }
#pragma unroll
                for (int ks = 0; ks < kKs; ++ks) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float xs = sycl::ldexp(qv[ks][i], qexp[i]);
                        const F16Pair pp = split_f16(xs);
                        ahi[ks][i] = pp.hi;
                        alo[ks][i] = pp.lo;
                        if constexpr (kMode == 1) aab[ks][i] = sycl::bit_cast<short>(static_cast<half>(sycl::fabs(xs)));
                    }
                }
            }
            constexpr int kGroups = 16 * kTiles;
            for (int64_t g0 = g_begin; g0 < g_stop; g0 += kGroups) {
                float8_v acc[kTiles], acb[kTiles];
#pragma unroll
                for (int j = 0; j < kTiles; ++j) {
                    acc[j] = 0.0f;
                    acb[j] = 0.0f;
                }
#pragma unroll
                for (int ks = 0; ks < kKs; ++ks) {
                    uint8_v b[kTiles];
#pragma unroll
                    for (int j = 0; j < kTiles; ++j) {
                        // lane = group: its 16 dims of this K step, a per-lane load (cached in L1, which the 8
                        // sub-groups of a work-group share: 12% faster than transposed 2D block loads); rows past G
                        // read the last row, masked later
                        const int64_t gr = std::min<int64_t>(g0 + 16 * j + lane, a.G - 1);
                        b[j] = *reinterpret_cast<const uint8_v*>(a.kg + gr * kID + ks * 16);
                    }
#pragma unroll
                    for (int j = 0; j < kTiles; ++j) {
                        const int8_v bi = sycl::bit_cast<int8_v>(b[j]);
                        acc[j] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[j], ahi[ks], bi);
                        acc[j] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acc[j], alo[ks], bi);
                        if constexpr (kMode == 1) {
                            const int8_v ba = bi & 0x7fff7fff;
                            acb[j] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(acb[j], aab[ks], ba);
                        }
                    }
                }
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    if (!act[u] || ovf[u] || g0 >= gend[u]) continue;
                    const int64_t rb = rowb[u] * a.cap;
#pragma unroll
                    for (int j = 0; j < kTiles; ++j) {
                        const int64_t g = g0 + 16 * j + lane;
                        float kn = 1.0f;
                        if constexpr (kMode == 0) kn = a.knorm[std::min<int64_t>(g, a.G - 1)];
                        float lo = 0.0f, hi = 0.0f;
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            const float d = acc[j][4 * u + h] * unscale[4 * u + h];
                            const float e = kMode == 0 ? ef[4 * u + h] * kn : ef[4 * u + h] * acb[j][4 * u + h];
                            const float dl = d - e, dh = d + e;
                            lo += dl > 0.0f ? dl : 0.0f;
                            hi += dh > 0.0f ? dh : 0.0f;
                        }
                        lo *= kLoShrink;
                        hi *= kHiGrow;
                        // hi == 0: the key is exactly 0 and loses to groups 0..511 (keys >= 0, lower index)
                        const bool keep = g < gend[u] && hi > tau[u] && !(hi == 0.0f && g >= kK);
                        const uint32_t mk = ballot(sg, keep);
                        if (keep) {
                            const int64_t at = rb + n[u] + sycl::popcount(mk & lanes_below(lane));
                            a.lo[at] = lo;
                            a.hi[at] = hi;
                            a.gid[at] = static_cast<int32_t>(g);
                        }
                        n[u] += sycl::popcount(mk);
                    }
                    if (n[u] > a.cap - kGroups) compact(sg, lane, rowb[u], n[u], tau[u], ovf[u], kGroups);
                }
            }
        }
        float samp[2] = {0.0f, 0.0f};
        if (a.splits > 1) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (!act[u] || ovf[u] || n[u] < a.msamp) continue;
                sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::sub_group);
                samp[u] = sg_kth_largest(sg, lane, a.lo + rowb[u] * a.cap, n[u], a.msamp);
            }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (!valid[u] || lane != 0) continue;
            a.hdr[rowb[u] * 4 + 0] = n[u];
            a.hdr[rowb[u] * 4 + 1] = static_cast<int32_t>(fbits(tau[u]));
            a.hdr[rowb[u] * 4 + 2] = ovf[u] ? 1 : 0;
            a.hdr[rowb[u] * 4 + 3] = static_cast<int32_t>(fbits(samp[u]));
        }
    }

    // Keeps the entries with hi >= the 512-th largest lo (in order) and raises tau to it. (Inlined: out of line its
    // register arrays went to a private stack and the kernel lost 20%.)
    void compact(sycl::sub_group sg, int lane, int64_t row, int& n, float& tau, bool& ovf, int margin) const {
        sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::sub_group);
        if (lane == 0) stat_add(a.stats, kStatCompactions, 1);
        float* lo = a.lo + row * a.cap;
        float* hi = a.hi + row * a.cap;
        int32_t* gid = a.gid + row * a.cap;
        tau = sycl::fmax(tau, sg_kth_largest(sg, lane, lo, n, kK));
        int m = 0;
        for (int j0 = 0; j0 < n; j0 += kBatch * kSg) {
            float l[kBatch], h[kBatch];
            int32_t g[kBatch];
            bool keep[kBatch];
#pragma unroll
            for (int b = 0; b < kBatch; ++b) {
                const int j = j0 + b * kSg + lane;
                const bool in = j < n;
                l[b] = in ? lo[j] : 0.0f;
                h[b] = in ? hi[j] : 0.0f;
                g[b] = in ? gid[j] : 0;
                // a key of exactly 0 (hi == 0) past group 511 loses to groups 0..511 (keys >= 0, lower index)
                keep[b] = in && h[b] >= tau && !(h[b] == 0.0f && g[b] >= kK);
            }
#pragma unroll
            for (int b = 0; b < kBatch; ++b) {
                const uint32_t mk = ballot(sg, keep[b]);
                if (keep[b]) {
                    const int at = m + sycl::popcount(mk & lanes_below(lane));
                    lo[at] = l[b];
                    hi[at] = h[b];
                    gid[at] = g[b];
                }
                m += sycl::popcount(mk);
            }
        }
        n = m;
        if (n > a.cap - margin) ovf = true;
        sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::sub_group);
    }
};

// One work-group per row. The row's candidates (its split buffers concatenated, in group order) are staged in local
// memory, then resolved there:
//   theta_lo = the 512-th largest lo (radix select, digits of 11, 11 and 10 bits);
//   theta_hi = theta_lo + max(hi - lo): no candidate's hi exceeds its lo by more, so at most 512 hi exceed it, and it
//              bounds the 513-th largest hi from above (raised to the largest hi a split dropped);
//   A = lo > theta_hi (certainly kept), U = the rest with hi >= theta_lo (the band). U_x (hi > 0) is rescored exactly
//   in fp64 (one work-item per member and head), U_0 (hi == 0) has key 0; the r = 512 - |A| best of U by (key desc,
//   group asc) join A, written in group order.
// With several splits (small T) only the candidates whose hi reaches a lower bound on the 512-th largest lo are
// staged: each split reported its msamp-th largest lo v_s, and since every split has msamp groups at or above its v_s,
// the ceil(512 / msamp)-th largest v_s is at most the 512-th largest lo of the row. Rows that do not fit (too many
// candidates or band members, a split that overflowed) take the generic path (resolve_row) from global memory.
struct ResolveArgs {
    int64_t T;
    const float* qi;
    const half* kg;
    const int32_t* pos;
    int32_t* sel;
    const int32_t* hdr;
    const float* lo;
    const float* hi;
    const int32_t* gid;
    int64_t splits, cap;
    int ucap, msamp, scap;
    uint32_t* stats;
    int xcap;  // band members the fast paths rescore in local memory (kXcap / kXcapSg; smaller under the test knob)
};
// The splits' samples v_s as a view (segments of 256 splits).
struct SampleView {
    const int32_t* hdr;
    int nsplit, nseg;
    int n(int s) const { return std::min(256, nsplit - s * 256); }
    uint32_t key(int s, int j) const { return static_cast<uint32_t>(hdr[(s * 256 + j) * 4 + 3]); }
};
constexpr int kXcap = 256;  // band members with a key to compute
constexpr int kHistBins = 2048;
constexpr int kChunk = 64;  // staging: a sub-group reads 64 entries (4 a lane) at a time
struct ResolveLayout {
    int hist, segoff, chpre, chcnt, qrow, stage, xlist, total;  // word offsets
};
inline ResolveLayout resolve_layout(int nseg, int cap, int scap, int ucap) {
    ResolveLayout l;
    const int nch = nseg * static_cast<int>(ceil_div(cap, kChunk));
    l.hist = 0;
    l.segoff = kHistBins;
    l.chpre = l.segoff + static_cast<int>(round_up(nseg + 8, 2));
    l.chcnt = l.chpre + static_cast<int>(round_up(nseg + 2, 2));
    l.qrow = l.chcnt + static_cast<int>(round_up(nch + 2, 2));
    l.stage = l.qrow + kQiRow;
    l.xlist = l.stage + static_cast<int>(round_up(3 * scap, 2));
    const int generic = static_cast<int>(256 + round_up(nseg + 1, 2) + 4 * ucap);  // the generic path reuses it all
    l.total = std::max(l.xlist + kXcap * (2 + 2 * kIH + 1), generic);
    return l;
}

// The k-th largest (1 <= k <= n) of n non-negative floats x[0..n) in local memory: radix select over the bits below
// the prefix all keys share (so that the first digit spreads them: no pile-up of atomics on a few bins).
template <typename G>
float wg_kth_largest(const G& grp, int id, int size, const QSA_SLM float* x, int n, int k, QSA_SLM uint32_t* hist,
                     QSA_SLM int32_t* bc) {
    uint32_t umin = 0xffffffffu, umax = 0u;
    for (int i = id; i < n; i += size) {
        const uint32_t u = fbits(x[i]);
        umin = sycl::min(umin, u);
        umax = sycl::max(umax, u);
    }
    umin = sycl::reduce_over_group(grp, umin, sycl::minimum<uint32_t>());
    umax = sycl::reduce_over_group(grp, umax, sycl::maximum<uint32_t>());
    const uint32_t diff = umin ^ umax;
    if (diff == 0) return bitsf(umax);
    int remaining = 32 - sycl::clz(diff);  // bits still open: [remaining - 1 .. 0]
    uint32_t mask = ~((remaining >= 32 ? 0u : (1u << remaining)) - 1u);
    uint32_t prefix = umax & mask;
#pragma unroll 1
    while (remaining > 0) {
        const int nbits = std::min(11, remaining);
        const int shift = remaining - nbits;
        const int nb = 1 << nbits;
        for (int b = id; b < nb; b += size)
            hist[b] = 0;
        sycl::group_barrier(grp);
        for (int i = id; i < n; i += size) {
            const uint32_t u = fbits(x[i]);
            if ((u & mask) == prefix) LocalAtomic(hist[(u >> shift) & (nb - 1)]).fetch_add(1u);
        }
        sycl::group_barrier(grp);
        const int per = (nb + size - 1) / size;  // bins an item owns, in descending order
        int local = 0;
        for (int e = 0; e < per; ++e) {
            const int bin = nb - 1 - id * per - e;
            if (bin >= 0) local += static_cast<int>(hist[bin]);
        }
        const int before = sycl::exclusive_scan_over_group(grp, local, sycl::plus<int>());
        if (before < k && k <= before + local) {
            int acc = before;
            for (int e = 0; e < per; ++e) {
                const int bin = nb - 1 - id * per - e;
                const int c = bin >= 0 ? static_cast<int>(hist[bin]) : 0;
                if (acc + c >= k) {
                    bc[0] = bin;
                    bc[1] = k - acc;
                    break;
                }
                acc += c;
            }
        }
        sycl::group_barrier(grp);
        const auto digit = static_cast<uint32_t>(bc[0]);
        k = bc[1];
        prefix |= digit << shift;
        mask |= static_cast<uint32_t>(nb - 1) << shift;
        remaining = shift;
    }
    return bitsf(prefix);
}

// The generic path, kept out of line: rows that need it are rare.
template <typename TeamT>
[[clang::noinline]] void resolve_row_generic(const TeamT& tm, const ResolveSlm& m, const BufView& v, const float* qrow,
                                             const half* kg, int64_t vis, bool overflow, int32_t* out,
                                             uint32_t* stats) {
    resolve_row(tm, m, v, qrow, kg, vis, overflow, out, stats);
}

struct ResolveKernel {
    ResolveArgs a;
    sycl::local_accessor<uint32_t, 1> slm;
    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::group<1> grp = it.get_group();
        const sycl::sub_group sg = it.get_sub_group();
        const int id = static_cast<int>(it.get_local_linear_id());
        const int size = static_cast<int>(it.get_local_range(0));
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int nsg = static_cast<int>(sg.get_group_linear_range());
        const auto t = static_cast<int64_t>(it.get_group(0));
        const int64_t vis = (a.pos[t] + 1) / 4;
        int32_t* out = a.sel + t * kK;
        if (vis <= kK) {
            for (int i = id; i < kK; i += size)
                out[i] = i < vis ? i : -1;
            return;
        }
        const int nseg = static_cast<int>(a.splits);
        const ResolveLayout lay = resolve_layout(nseg, static_cast<int>(a.cap), a.scap, a.ucap);
        QSA_SLM uint32_t* base = slm.get_multi_ptr<sycl::access::decorated::yes>().get_decorated();
        QSA_SLM uint32_t* hist = base + lay.hist;
        QSA_SLM int32_t* segoff = reinterpret_cast<QSA_SLM int32_t*>(base + lay.segoff);
        QSA_SLM int32_t* bc = segoff + nseg + 2;
        QSA_SLM int32_t* chpre = reinterpret_cast<QSA_SLM int32_t*>(base + lay.chpre);
        QSA_SLM int32_t* chcnt = reinterpret_cast<QSA_SLM int32_t*>(base + lay.chcnt);
        QSA_SLM float* sq = reinterpret_cast<QSA_SLM float*>(base + lay.qrow);
        QSA_SLM float* slo = reinterpret_cast<QSA_SLM float*>(base + lay.stage);
        QSA_SLM float* shi = slo + a.scap;
        QSA_SLM int32_t* sgid_ = reinterpret_cast<QSA_SLM int32_t*>(shi + a.scap);
        QSA_SLM double* xdot = reinterpret_cast<QSA_SLM double*>(base + lay.xlist);  // [kXcap][4]
        QSA_SLM double* xkey = xdot + kXcap * kIH;                                   // [kXcap]
        QSA_SLM int32_t* xidx = reinterpret_cast<QSA_SLM int32_t*>(xkey + kXcap);    // [kXcap]
        uint32_t* gbase = slm.get_multi_ptr<sycl::access::decorated::no>().get();    // generic, for the cold path

        const int64_t rb = t * a.splits;
        const float* glo = a.lo + rb * a.cap;
        const float* ghi = a.hi + rb * a.cap;
        const int32_t* ggid = a.gid + rb * a.cap;
        const int32_t* ghdr = a.hdr + rb * 4;
        const float* qrow = a.qi + t * kQiRow;
        const auto generic = [&](bool overflow) {
            const Team<sycl::group<1>> tm = work_group_team(it);
            const BufView gv{glo, ghi, ggid, ghdr, a.cap, nseg, -1, 0.0f};
            ResolveSlm m;
            m.hist = gbase;
            m.counts = reinterpret_cast<int32_t*>(gbase + 256);
            uint32_t* p = gbase + 256 + round_up(nseg + 1, 2);
            m.us = reinterpret_cast<double*>(p);
            m.ug = reinterpret_cast<int32_t*>(p + 2 * a.ucap);
            m.uc = reinterpret_cast<int32_t*>(p + 3 * a.ucap);
            m.ucap = a.ucap;
            sycl::group_barrier(grp);
            resolve_row_generic(tm, m, gv, qrow, a.kg, vis, overflow, out, a.stats);
        };

        // the splits: overflow, the largest tau, counts and chunk prefixes; q to local memory
        int ovf = 0;
        float taumax = -1.0f;
        for (int s = id; s < nseg; s += size) {
            ovf |= ghdr[s * 4 + 2];
            taumax = sycl::fmax(taumax, bitsf(static_cast<uint32_t>(ghdr[s * 4 + 1])));
        }
        for (int i = id; i < kQiRow; i += size)
            sq[i] = qrow[i];
        ovf = sycl::reduce_over_group(grp, ovf, sycl::maximum<int>());
        taumax = sycl::reduce_over_group(grp, taumax, sycl::maximum<float>());
        if (ovf != 0) {
            generic(true);
            return;
        }
        {
            const int per = static_cast<int>(ceil_div(nseg, size));
            const int b = std::min(nseg, id * per), e = std::min(nseg, b + per);
            int ln = 0, lc = 0;
            for (int s = b; s < e; ++s) {
                ln += ghdr[s * 4];
                lc += static_cast<int>(ceil_div(ghdr[s * 4], kChunk));
            }
            int rn = sycl::exclusive_scan_over_group(grp, ln, sycl::plus<int>());
            int rc = sycl::exclusive_scan_over_group(grp, lc, sycl::plus<int>());
            for (int s = b; s < e; ++s) {
                segoff[s] = rn;
                chpre[s] = rc;
                rn += ghdr[s * 4];
                rc += static_cast<int>(ceil_div(ghdr[s * 4], kChunk));
            }
            const int tn = sycl::reduce_over_group(grp, ln, sycl::plus<int>());
            const int tc = sycl::reduce_over_group(grp, lc, sycl::plus<int>());
            if (id == 0) {
                segoff[nseg] = tn;
                chpre[nseg] = tc;
            }
        }
        // the lower bound from the splits' samples
        float tau_g = -1.0f;
        if (nseg > 1) {
            const int64_t j = ceil_div(kK, a.msamp);
            if (j <= nseg) {
                const Team<sycl::group<1>> tm = work_group_team(it);
                const SampleView sv{ghdr, nseg, static_cast<int>(ceil_div(nseg, 256))};
                int64_t above = 0;
                tau_g = bitsf(team_kth<uint32_t>(
                    tm, gbase, sv, j, [](int, int) { return true; }, [&](int s, int jj) { return sv.key(s, jj); },
                    &above));
            }
        }
        sycl::group_barrier(grp);
        // stage, in order, the candidates that can still be chosen. Sub-groups take chunks of 64 entries round robin;
        // pass 1 counts each chunk's survivors, pass 2 writes them at the chunk's offset.
        const int nch = chpre[nseg];
        const auto stage_pass = [&](bool write) {
            int s = 0;
            for (int c0 = sgid; c0 < nch; c0 += 2 * nsg) {
                float h4[2][4], l4[2][4];
                int32_t g4[2][4];
                int cnt4[2], ss[2], cc[2];
                bool live[2];
#pragma unroll
                for (int bq = 0; bq < 2; ++bq) {
                    const int c = c0 + bq * nsg;
                    live[bq] = c < nch;
                    cnt4[bq] = 0;
                    if (!live[bq]) continue;
                    while (chpre[s + 1] <= c)
                        ++s;
                    ss[bq] = s;
                    cc[bq] = c - chpre[s];
                    const int nseg_s = segoff[s + 1] - segoff[s];
                    const int64_t at = int64_t{s} * a.cap;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int j = cc[bq] * kChunk + 4 * lane + e;
                        const bool in = j < nseg_s;
                        h4[bq][e] = in ? ghi[at + j] : -2.0f;
                        if (write) {
                            l4[bq][e] = in ? glo[at + j] : 0.0f;
                            g4[bq][e] = in ? ggid[at + j] : 0;
                        } else {
                            g4[bq][e] = (in && h4[bq][e] == 0.0f) ? ggid[at + j] : 0;
                        }
                    }
                }
#pragma unroll
                for (int bq = 0; bq < 2; ++bq) {
                    if (!live[bq]) continue;
                    bool k4[4];
                    int lc = 0;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        k4[e] = h4[bq][e] >= tau_g && h4[bq][e] >= 0.0f && !(h4[bq][e] == 0.0f && g4[bq][e] >= kK);
                        lc += k4[e] ? 1 : 0;
                    }
                    const int c = c0 + bq * nsg;
                    if (!write) {
                        const int tot = sycl::reduce_over_group(sg, lc, sycl::plus<int>());
                        if (lane == 0) chcnt[c] = tot;
                    } else {
                        int w = chcnt[c] + sycl::exclusive_scan_over_group(sg, lc, sycl::plus<int>());
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            if (k4[e] && w < a.scap) {
                                slo[w] = l4[bq][e];
                                shi[w] = h4[bq][e];
                                sgid_[w] = g4[bq][e];
                            }
                            w += k4[e] ? 1 : 0;
                        }
                    }
                }
            }
        };
        stage_pass(false);
        sycl::group_barrier(grp);
        int cnt = 0;
        {
            const int per = static_cast<int>(ceil_div(nch, size));
            const int b = std::min(nch, id * per), e = std::min(nch, b + per);
            int lc = 0;
            for (int c = b; c < e; ++c)
                lc += chcnt[c];
            int run = sycl::exclusive_scan_over_group(grp, lc, sycl::plus<int>());
            cnt = sycl::reduce_over_group(grp, lc, sycl::plus<int>());
            for (int c = b; c < e; ++c) {
                const int x = chcnt[c];
                chcnt[c] = run;
                run += x;
            }
        }
        if (cnt > a.scap || cnt < kK) {
            generic(false);
            return;
        }
        sycl::group_barrier(grp);
        stage_pass(true);
        sycl::group_barrier(grp);
        const int n = cnt;
        // theta_lo, theta_hi
        const float theta_lo = wg_kth_largest(grp, id, size, slo, n, kK, hist, bc);
        float wmax = 0.0f;
        for (int i = id; i < n; i += size)
            wmax = sycl::fmax(wmax, shi[i] - slo[i]);
        wmax = sycl::reduce_over_group(grp, wmax, sycl::maximum<float>());
        const float theta_hi = sycl::fmax(sycl::fmax(taumax, tau_g), (theta_lo + wmax) * kHiGrow);
        // classify (contiguous ranges): A, U_x, U_0
        const int per = static_cast<int>(ceil_div(n, size));
        const int b = std::min(n, id * per), e = std::min(n, b + per);
        const auto in_a = [&](int i) { return slo[i] > theta_hi; };
        const auto in_u = [&](int i) { return !in_a(i) && shi[i] >= theta_lo; };
        int la = 0, lx = 0;
        for (int i = b; i < e; ++i) {
            la += in_a(i) ? 1 : 0;
            lx += (in_u(i) && shi[i] > 0.0f) ? 1 : 0;
        }
        const int na = sycl::reduce_over_group(grp, la, sycl::plus<int>());
        const int xbase = sycl::exclusive_scan_over_group(grp, lx, sycl::plus<int>());
        const int nx = sycl::reduce_over_group(grp, lx, sycl::plus<int>());
        if (nx > std::min(kXcap, a.xcap)) {
            generic(false);
            return;
        }
        if (id == 0) {
            stat_add(a.stats, kStatBand, 1);
            stat_add(a.stats, kStatBandSum, static_cast<uint32_t>(nx));
            stat_max(a.stats, kStatBandMax, static_cast<uint32_t>(nx));
        }
        {
            int w = xbase;
            for (int i = b; i < e; ++i)
                if (in_u(i) && shi[i] > 0.0f) xidx[w++] = i;
        }
        sycl::group_barrier(grp);
        // exact keys: one work-item per (member, head), its key row loaded at once, the blocks in the reference's
        // order (a work-item per member with exact_key_ilp measured slower here: fewer work-items run)
        for (int w = id; w < nx * kIH; w += size) {
            const int mbr = w / kIH, h = w % kIH;
            const auto* k8 = reinterpret_cast<const sycl::vec<half, 8>*>(a.kg + int64_t{sgid_[xidx[mbr]]} * kID);
            sycl::vec<half, 8> kr[kID / 8];
#pragma unroll
            for (int c = 0; c < kID / 8; ++c)
                kr[c] = k8[c];
            const QSA_SLM float* q = sq + h * kID;
            double d = 0.0;
#pragma unroll
            for (int b2 = 0; b2 < kExBlocks; ++b2) {
                double p = 0.0;
#pragma unroll
                for (int i = 0; i < kExBlk; ++i) {
                    const int x = b2 * kExBlk + i;
                    p += static_cast<double>(q[x]) * static_cast<double>(static_cast<float>(kr[x / 8][x % 8]));
                }
                d += p;
            }
            xdot[mbr * kIH + h] = d;
        }
        sycl::group_barrier(grp);
        for (int w = id; w < nx; w += size) {
            double sk = 0.0;
            for (int h = 0; h < kIH; ++h) {
                const double d = xdot[w * kIH + h];
                sk += d > 0.0 ? d : 0.0;
            }
            xkey[w] = sk;
        }
        sycl::group_barrier(grp);
        const int r = kK - na;
        int lp = 0;
        for (int w = id; w < nx; w += size)
            lp += xkey[w] > 0.0 ? 1 : 0;
        const int npos = sycl::reduce_over_group(grp, lp, sycl::plus<int>());
        // chosen among U_x with a positive key: the min(r, npos) best by (key desc, group asc); xdot holds the flags
        QSA_SLM int32_t* xch = reinterpret_cast<QSA_SLM int32_t*>(xdot);
        for (int w = id; w < nx; w += size) {
            const double x = xkey[w];
            int rank = 0;
            for (int j = 0; j < nx; ++j) {
                const double y = xkey[j];
                rank += (y > x || (y == x && j < w)) ? 1 : 0;
            }
            xch[w] = x > 0.0 && rank < r ? 1 : 0;
        }
        sycl::group_barrier(grp);
        // zero ties: if r > npos, the first r - npos of the zero pool (U_0 and U_x with key 0) in group order
        const int need0 = r - npos;
        int z0 = 0;
        if (need0 > 0) {
            if (id == 0) stat_add(a.stats, kStatZeroTies, 1);
            int lz = 0, w = xbase;
            for (int i = b; i < e; ++i) {
                if (!in_u(i)) continue;
                if (shi[i] > 0.0f) {
                    lz += xkey[w] == 0.0 ? 1 : 0;
                    ++w;
                } else {
                    ++lz;
                }
            }
            z0 = sycl::exclusive_scan_over_group(grp, lz, sycl::plus<int>());
        }
        // emit in group order
        const auto chosen = [&](int i, int& w, int& z) {
            if (in_a(i)) return true;
            if (!in_u(i)) return false;
            bool zero;
            if (shi[i] > 0.0f) {
                const bool c = xch[w] != 0;
                zero = xkey[w] == 0.0;
                ++w;
                if (c) return true;
            } else {
                zero = true;
            }
            if (!zero || need0 <= 0) return false;
            return z++ < need0;
        };
        int lc = 0;
        {
            int w = xbase, z = z0;
            for (int i = b; i < e; ++i)
                lc += chosen(i, w, z) ? 1 : 0;
        }
        int o = sycl::exclusive_scan_over_group(grp, lc, sycl::plus<int>());
        {
            int w = xbase, z = z0;
            for (int i = b; i < e; ++i)
                if (chosen(i, w, z)) out[o++] = sgid_[i];
        }
    }
};

// Prefill (one split per row): a sub-group resolves a row (at most 16 * kRegCap candidates) with its keys in
// registers: theta_lo by sg_kth_largest's bitwise search, theta_hi = theta_lo + max(hi - lo), the band's exact keys one
// lane per member (sums in the reference's order), ranks by shuffles of the keys in local memory. A row whose band
// exceeds kXcapSg members takes the generic path (resolve_row with a sub-group team).
constexpr int kXcapSg = 64;
constexpr int kResolveSgWords = 256 + 2 + 4 * kXcapSg + kQiRow;  // generic path (hist, counts, band), then q

struct ResolveSgKernel {
    ResolveArgs a;
    sycl::local_accessor<uint32_t, 1> slm;
    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int64_t t = static_cast<int64_t>(it.get_group(0)) * sg.get_group_linear_range() + sgid;
        if (t >= a.T) return;
        const int64_t vis = (a.pos[t] + 1) / 4;
        int32_t* out = a.sel + t * kK;
        if (vis <= kK) {
            for (int i = lane; i < kK; i += kSg)
                out[i] = i < vis ? i : -1;
            return;
        }
        QSA_SLM uint32_t* my =
            slm.get_multi_ptr<sycl::access::decorated::yes>().get_decorated() + sgid * kResolveSgWords;
        QSA_SLM int32_t* xj = reinterpret_cast<QSA_SLM int32_t*>(my);                  // [kXcapSg] entry of each member
        QSA_SLM double* xk = reinterpret_cast<QSA_SLM double*>(my + kXcapSg);          // [kXcapSg] its exact key
        QSA_SLM float* sq = reinterpret_cast<QSA_SLM float*>(my + 258 + 4 * kXcapSg);  // [512] the row's qi
        const float* lo = a.lo + t * a.cap;
        const float* hi = a.hi + t * a.cap;
        const int32_t* gid = a.gid + t * a.cap;
        const int32_t* hdr = a.hdr + t * 4;
        const float* qrow = a.qi + t * kQiRow;
        const int n = hdr[0];
        const float tau = bitsf(static_cast<uint32_t>(hdr[1]));
        const auto generic = [&](bool overflow) {
            uint32_t* g = slm.get_multi_ptr<sycl::access::decorated::no>().get() + sgid * kResolveSgWords;
            ResolveSlm m;
            m.hist = g;
            m.counts = reinterpret_cast<int32_t*>(g + 256);
            m.us = reinterpret_cast<double*>(g + 258);
            m.ug = reinterpret_cast<int32_t*>(g + 258 + 2 * kXcapSg);
            m.uc = reinterpret_cast<int32_t*>(g + 258 + 3 * kXcapSg);
            m.ucap = kXcapSg;
            const BufView v{lo, hi, gid, nullptr, a.cap, 1, n, tau};
            resolve_row_generic(sub_group_team(it), m, v, qrow, a.kg, vis, overflow, out, a.stats);
        };
        if (hdr[2] != 0 || n > kSg * kRegCap || n < kK) {
            generic(hdr[2] != 0);
            return;
        }
        // the keys: entry j = 16 e + lane
        float vl[kRegCap], vh[kRegCap];
        float wmax = 0.0f;
#pragma unroll
        for (int e = 0; e < kRegCap; ++e) {
            const int j = e * kSg + lane;
            vl[e] = j < n ? lo[j] : -1.0f;
            vh[e] = j < n ? hi[j] : -1.0f;
            if (j < n) wmax = sycl::fmax(wmax, vh[e] - vl[e]);
        }
        wmax = sycl::reduce_over_group(sg, wmax, sycl::maximum<float>());
        // theta_lo: the 512-th largest lo, bit by bit from the highest bit in which the keys differ
        float theta_lo;
        {
            uint32_t vmin = 0xffffffffu, vmax = 0u;
#pragma unroll
            for (int e = 0; e < kRegCap; ++e) {
                if (vl[e] >= 0.0f) {
                    vmin = sycl::min(vmin, fbits(vl[e]));
                    vmax = sycl::max(vmax, fbits(vl[e]));
                }
            }
            vmin = sycl::reduce_over_group(sg, vmin, sycl::minimum<uint32_t>());
            vmax = sycl::reduce_over_group(sg, vmax, sycl::maximum<uint32_t>());
            const uint32_t diff = vmin ^ vmax;
            uint32_t tb = vmax;
            if (diff != 0) {
                const int top = 31 - sycl::clz(diff);
                tb = vmax & ~((2u << top) - 1u);
                for (int bit = top; bit >= 0; --bit) {
                    const uint32_t cand = tb | (1u << bit);
                    int c = 0;
#pragma unroll
                    for (int e = 0; e < kRegCap; ++e)
                        c += (vl[e] >= 0.0f && fbits(vl[e]) >= cand) ? 1 : 0;
                    if (sycl::reduce_over_group(sg, c, sycl::plus<int>()) >= kK) tb = cand;
                }
            }
            theta_lo = bitsf(tb);
        }
        const float theta_hi = sycl::fmax(tau, (theta_lo + wmax) * kHiGrow);
        // classify; the band's members with hi > 0 (U_x) to local memory in entry order
        int na = 0, nx = 0;
#pragma unroll
        for (int e = 0; e < kRegCap; ++e) {
            const bool ia = vl[e] > theta_hi;
            const bool iu = !ia && vh[e] >= theta_lo;  // padding (-1) is never in U: theta_lo >= 0
            na += ia ? 1 : 0;
            const bool ix = iu && vh[e] > 0.0f;
            const uint32_t mk = ballot(sg, ix);
            if (ix) {
                const int at = nx + sycl::popcount(mk & lanes_below(lane));
                if (at < kXcapSg) xj[at] = e * kSg + lane;
            }
            nx += sycl::popcount(mk);
        }
        na = sycl::reduce_over_group(sg, na, sycl::plus<int>());
        if (nx > std::min(kXcapSg, a.xcap)) {
            generic(false);
            return;
        }
        if (lane == 0) {
            stat_add(a.stats, kStatBand, 1);
            stat_add(a.stats, kStatBandSum, static_cast<uint32_t>(nx));
            stat_max(a.stats, kStatBandMax, static_cast<uint32_t>(nx));
        }
        // exact keys: a lane per member, its 32 block sums interleaved (exact_key_ilp), q from local memory
#pragma unroll
        for (int c = 0; c < kQiRow / kSg; ++c)
            sq[c * kSg + lane] = qrow[c * kSg + lane];
        sycl::group_barrier(sg);
        for (int m0 = 0; m0 < nx; m0 += kSg) {
            const int mbr = m0 + lane;
            if (mbr < nx) xk[mbr] = exact_key_ilp(static_cast<const QSA_SLM float*>(sq), a.kg, gid[xj[mbr]]);
        }
        sycl::group_barrier(sg);
        const int r = kK - na;
        // members chosen by rank (key desc, entry asc) among positive keys; the zero pool after them
        int npos = 0;
        for (int mbr = lane; mbr < nx; mbr += kSg)
            npos += xk[mbr] > 0.0 ? 1 : 0;
        npos = sycl::reduce_over_group(sg, npos, sycl::plus<int>());
        const int need0 = r - npos;
        if (need0 > 0 && lane == 0) stat_add(a.stats, kStatZeroTies, 1);
        const auto member_of = [&](int j) {  // xj is ascending
            int l2 = 0, h2 = nx;
            while (l2 < h2) {
                const int mid = (l2 + h2) / 2;
                if (xj[mid] < j)
                    l2 = mid + 1;
                else
                    h2 = mid;
            }
            return l2;
        };
        const auto chosen_x = [&](int mbr) {
            const double x = xk[mbr];
            if (!(x > 0.0)) return false;
            int rank = 0;
            for (int q2 = 0; q2 < nx; ++q2) {
                const double y = xk[q2];
                rank += (y > x || (y == x && q2 < mbr)) ? 1 : 0;
            }
            return rank < r;
        };
        // emit in entry (= group) order; the zero pool counted as it goes (the keys reloaded: registers went to the
        // exact keys meanwhile)
        int o = 0, z = 0;
        for (int e = 0; e < (n + kSg - 1) / kSg; ++e) {
            const int j = e * kSg + lane;
            const float l = j < n ? lo[j] : -1.0f, h = j < n ? hi[j] : -1.0f;
            const bool ia = l > theta_hi;
            const bool iu = !ia && h >= theta_lo;
            bool zero = false, pick = ia;
            if (iu) {
                if (h > 0.0f) {
                    const int mbr = member_of(j);
                    pick = chosen_x(mbr);
                    zero = xk[mbr] == 0.0;
                } else {
                    zero = true;
                }
            }
            // zero ties in entry order: rank within this chunk by ballot
            const uint32_t zm = ballot(sg, zero && need0 > 0);
            if (zero && need0 > 0) pick = z + sycl::popcount(zm & lanes_below(lane)) < need0;
            z += sycl::popcount(zm);
            const uint32_t pm = ballot(sg, pick);
            if (pick) out[o + sycl::popcount(pm & lanes_below(lane))] = gid[j];
            o += sycl::popcount(pm);
        }
    }
};

#ifndef QSA_DEC_CHUNK_MIN
#define QSA_DEC_CHUNK_MIN 256
#endif
#ifndef QSA_DEC_CHUNK_MAX
#define QSA_DEC_CHUNK_MAX 4096
#endif
#ifndef QSA_DEC_WG
#define QSA_DEC_WG 256
#endif
struct SelectPlan {
    int64_t pairs = 0, splits = 1, chunk = 0, cap = 0;
    int ucap = kUcapWg, msamp = 0, scap = 0, resolve_wg = 128;
    bool norms = false;
    size_t off_norm = 0, off_hdr = 0, off_lo = 0, off_hi = 0, off_gid = 0, total = 0;
};

// Large T: one split per row (each sub-group streams all groups for its two tokens). Small T: the groups are cut
// into chunks of 1024 to 4096 so that the device fills, and the resolve merges the chunks.
SelectPlan select_plan(int64_t T, int64_t G) {
    SelectPlan p;
    p.pairs = ceil_div(T, 2);
    const int64_t g = std::max<int64_t>(G, 1);
    if (p.pairs >= 512) {
        p.splits = 1;
        p.chunk = round_up(g, kStep);
    } else {
        // chunks of G / 64 groups (256 .. 4096), but no more splits than keep pairs * splits near 1024 sub-groups
        // (more would only grow the scratch: T * splits candidate buffers)
        const int64_t c = std::clamp<int64_t>(round_up(ceil_div(g, 64), kStep), QSA_DEC_CHUNK_MIN, QSA_DEC_CHUNK_MAX);
        p.splits = std::clamp<int64_t>(std::min(ceil_div(g, c), ceil_div(1024, p.pairs)), 1, 1024);
        p.chunk = round_up(ceil_div(g, p.splits), kStep);
    }
    p.cap = std::max<int64_t>(std::min<int64_t>(p.chunk, 1024) + kStep, kK + 2 * kStep);
    if (g_dbg_cap > 0) p.cap = round_up(std::max<int64_t>(g_dbg_cap, kK + kStep + 16), 16);
    if (g_dbg_ucap > 0) p.ucap = g_dbg_ucap;
    p.msamp = p.splits > 1 ? static_cast<int>(ceil_div(2 * kK, p.splits)) : 0;
    p.scap = static_cast<int>(p.splits > 1 ? 4096 : round_up(p.cap, 2));
    p.resolve_wg = p.splits > 1 ? QSA_DEC_WG : 128;
    p.norms = T >= 64;
    size_t off = 0;
    p.off_norm = off;
    if (p.norms) off = align64(off + static_cast<size_t>(G) * 4);
    const auto rows = static_cast<size_t>(T * p.splits);
    p.off_hdr = off;
    off = align64(off + rows * 16);
    p.off_lo = off;
    off = align64(off + rows * p.cap * 4);
    p.off_hi = off;
    off = align64(off + rows * p.cap * 4);
    p.off_gid = off;
    off = align64(off + rows * p.cap * 4);
    p.total = off;
    return p;
}

// ----------------------------------------------------------------------------------------------------------------
// Attention. A work-group of 4 sub-groups owns one (token, KV head) unit: its 8 query heads over the unit's keys
// (the selected groups' tokens, then the unfinished group), in blocks of 16 keys. Sub-group s owns dims
// [64 s, 64 s + 64) of the head: per block it computes its share of S [8 heads x 16 keys] = Q K^T on the matrix
// engines (Q in registers as A tiles, split into two f16 parts and pre-scaled by scale * log2(e); K^T tiles from
// per-lane loads, lane = key), the four shares meet in local memory and are summed in a fixed order, every
// sub-group runs the same online softmax on S (lane = key, element = head), splits P into two f16 parts as A tiles
// (the accumulator layout is the A layout: no shuffle) and accumulates O [8 heads x its 64 dims] += P V, V tiles by
// 4-row 2D block loads (a group's 4 tokens, lane = dim, the rows already in key pairs). Few units (decode): the
// blocks of a unit are split between work-groups that write partial (O, max, sum) rows, merged in a fixed order.
constexpr int kHq = QsaDims::kQHeads;
constexpr int kHkv = QsaDims::kKvHeads;
constexpr int kD = QsaDims::kHeadDim;
constexpr int kGqa = kHq / kHkv;  // 8 query heads a KV head: the 8 rows of a DPAS tile
// Sub-groups a (token, KV head) unit: 2, 128 dims each (4 halves the work a sub-group does per sync and costs more).
#ifndef QSA_ATT_SGS_F16
#define QSA_ATT_SGS_F16 2
#endif
#ifndef QSA_ATT_SGS_I8
#define QSA_ATT_SGS_I8 2
#endif
template <bool kI8>
inline constexpr int kAttnSgsOf = kI8 ? QSA_ATT_SGS_I8 : QSA_ATT_SGS_F16;
constexpr int kBlk = 16;
constexpr int kPart = kD + 2;  // a partial row: O, max (log2 units), sum
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();

static_assert(kGqa == 8, "the 8 query heads of a KV head are the 8 rows of a DPAS tile");

// Two signed bytes in bits 0-7 and 16-23 (the rest 0) to two halves, exactly: (b ^ 0x80) | 0x6400 = 1152 + b.
inline int i8pair_to_h2(uint32_t two) {
    const sycl::vec<half, 2> h =
        sycl::bit_cast<sycl::vec<half, 2>>(two ^ 0x64806480u) - sycl::vec<half, 2>(half(1152.0f));
    return sycl::bit_cast<int>(h);
}

int64_t attn_split(int64_t T) {
    return std::clamp<int64_t>(ceil_div(256, 2 * T), 1, 32);
}

struct AttnArgs {
    const float* qp;
    const uint8_t* k;  // f16 values or int8 codes, [N, 2, 256]
    const uint8_t* v;
    const float* ks;  // int8: one scale per (token, KV head)
    const float* vs;
    const int32_t* sel;
    const int32_t* pos;
    float* out;
    float* part;
    int64_t T, N, split;
    float qmul;
};

template <bool kI8>
struct AttnKernel {
    static constexpr int kAttnSgs = kAttnSgsOf<kI8>;
    static constexpr int kDq = kD / kAttnSgs;  // dims a sub-group owns
    static constexpr int kQSteps = kDq / 16;
    AttnArgs a;
    sycl::local_accessor<float, 1> slm;  // [2][kAttnSgs][8][16] partial scores, then the row's selection (ints)

    static constexpr int kSlmScores = 2 * kAttnSgs * 8 * kSg;
    static constexpr int kSlmFloats = kSlmScores + kK;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<kSg>, intelex::grf_size<256>};
    }

    // A block's keys (lane = key): its row (key * 2 + KV head) and whether it is one; 32-bit arithmetic (N < 2^30).
    static inline uint32_t key_of(int idx, int nsel4, int vis4, const QSA_SLM int32_t* ssel) {
        return idx < nsel4 ? static_cast<uint32_t>(ssel[idx >> 2]) * 4u + static_cast<uint32_t>(idx & 3)
                           : static_cast<uint32_t>(vis4 + idx - nsel4);
    }

    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const auto wg = static_cast<int64_t>(it.get_group(0));
        const int64_t sp = wg % a.split;
        const int64_t unit = wg / a.split;
        const int64_t kvh = unit / a.T;  // KV-head-major: concurrent work-groups share one head's half of the cache
        const int64_t t = unit % a.T;
        const int64_t p = a.pos[t];
        const int64_t vis = (p + 1) / 4;
        const int64_t nsel = std::min<int64_t>(kK, vis);
        const int64_t total = 4 * nsel + (p + 1 - 4 * vis);
        const int64_t nblk = ceil_div(total, kBlk);
        const int64_t per = ceil_div(nblk, a.split);
        const int64_t b0 = std::min(nblk, sp * per), b1 = std::min(nblk, b0 + per);
        constexpr int kElem = kI8 ? 1 : 2;  // bytes a value
        QSA_SLM float* sbuf = slm.template get_multi_ptr<sycl::access::decorated::yes>().get_decorated();
        QSA_SLM int32_t* ssel = reinterpret_cast<QSA_SLM int32_t*>(sbuf + kSlmScores);
        {
            const int32_t* selr = a.sel + t * kK;
            const int id = static_cast<int>(it.get_local_linear_id());
            for (int i = id; i < nsel; i += kAttnSgs * kSg)
                ssel[i] = selr[i];
        }

        // Q: rows = the KV head's 8 query heads, this sub-group's 64 dims, in log2 units, times 2^qe (per row: its
        // largest |q| in [2^14, 2^15)), as two f16 parts
        short8_v qhi[kQSteps], qlo[kQSteps];
        float qunscale[8];
        {
            float qv[kQSteps][8], qmx[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                qmx[i] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < kQSteps; ++ks) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    // int8 keys pair bytes (0, 2) and (1, 3) of each 4 (one AND each, below): column l of a K step is
                    // dim 4 (l / 4) + {0, 2, 1, 3}[l % 4]
                    const int col = kI8 ? 4 * (lane / 4) + ((lane & 1) << 1) + ((lane >> 1) & 1) : lane;
                    qv[ks][i] = a.qp[(t * kHq + kvh * kGqa + i) * kD + sgid * kDq + ks * 16 + col] * a.qmul;
                    qmx[i] = sycl::fmax(qmx[i], sycl::fabs(qv[ks][i]));
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = f16_exponent(sycl::reduce_over_group(sg, qmx[i], sycl::maximum<float>()));
                qunscale[i] = sycl::ldexp(1.0f, -e);
#pragma unroll
                for (int ks = 0; ks < kQSteps; ++ks) {
                    const F16Pair pp = split_f16(sycl::ldexp(qv[ks][i], e));
                    qhi[ks][i] = pp.hi;
                    qlo[ks][i] = pp.lo;
                }
            }
        }
        float8_v o[kQSteps];
#pragma unroll
        for (int j = 0; j < kQSteps; ++j)
            o[j] = 0.0f;
        float m[8], l[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            m[i] = kNegInf;
            l[i] = 0.0f;
        }
        constexpr int kNoExp = -1000;
        int pe = kNoExp;  // O holds sum P V * 2^pe
        const long vbase = reinterpret_cast<long>(a.v + kvh * kD * kElem);
        const int vwidth = kD * kElem, vpitch = kHkv * kD * kElem;
        const int vh = static_cast<int>(a.N);
        sycl::group_barrier(it.get_group());  // the selection in local memory

        const int nsel4 = static_cast<int>(4 * nsel), vis4 = static_cast<int>(4 * vis), tot = static_cast<int>(total);
        const uint8_t* kbase = a.k + (kvh * kD + sgid * kDq) * kElem;
        for (int64_t b = b0; b < b1; ++b) {
            const int idx = static_cast<int>(b) * kBlk + lane;
            const bool valid = idx < tot;
            const uint32_t row = (valid ? key_of(idx, nsel4, vis4, ssel) : 0u) * kHkv + static_cast<uint32_t>(kvh);
            // K: this sub-group's 64 dims of the lane's key, loaded as the DPAS operand's vector type (copied through
            // sycl::vec, IGC split the loads into one gather a dword)
            const uint8_t* kp = kbase + static_cast<uint64_t>(row - static_cast<uint32_t>(kvh)) * (kD * kElem);
            constexpr int kKLoads = kI8 ? kDq / 32 : kQSteps;
            int8_v kv[kKLoads];
#pragma unroll
            for (int c = 0; c < kKLoads; ++c)
                kv[c] = *reinterpret_cast<const int8_v*>(kp + c * 32);
            // S share = Q K^T over this sub-group's dims
            float8_v s = 0.0f;
#pragma unroll
            for (int ks = 0; ks < kQSteps; ++ks) {
                int8_v kb;
                if constexpr (kI8) {
                    // int8 -> f16 exactly: (b ^ 0x80) | 0x6400 is the half 1152 + b; bytes (0, 2) and (1, 3) of a dword
                    // go to one pair each
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t d = static_cast<uint32_t>(kv[ks / 2][(ks % 2) * 4 + w]);
                        kb[2 * w] = i8pair_to_h2(d & 0x00ff00ffu);
                        kb[2 * w + 1] = i8pair_to_h2((d >> 8) & 0x00ff00ffu);
                    }
                } else {
                    kb = kv[ks];
                }
                s = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(s, qhi[ks], kb);
                s = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(s, qlo[ks], kb);
            }
            // the four shares meet: S = ((s0 + s1) + s2) + s3, the same in every sub-group
            QSA_SLM float* slot = sbuf + (b & 1) * (kAttnSgs * 8 * kSg);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                slot[(sgid * 8 + i) * kSg + lane] = s[i] * qunscale[i];
            sycl::group_barrier(it.get_group());
            float sc[8];
            const float kscale = kI8 ? a.ks[row] : 1.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float x = slot[i * kSg + lane];
#pragma unroll
                for (int g = 1; g < kAttnSgs; ++g)
                    x += slot[(g * 8 + i) * kSg + lane];
                if constexpr (kI8) x *= kscale;
                sc[i] = valid ? x : kNegInf;
            }
            // online softmax (log2 units); lanes keep their own partial sums
            float pr[8];
            bool moved = false;
            float alpha[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float mb = sycl::reduce_over_group(sg, sc[i], sycl::maximum<float>());
                const float mn = sycl::fmax(m[i], mb);
                alpha[i] = m[i] == mn ? 1.0f : sycl::native::exp2(m[i] - mn);
                moved = moved || alpha[i] != 1.0f;
                m[i] = mn;
                pr[i] = sc[i] == kNegInf ? 0.0f : sycl::native::exp2(sc[i] - mn);
                l[i] = sycl::fma(l[i], alpha[i], pr[i]);
            }
            if (moved) {
#pragma unroll
                for (int j = 0; j < kQSteps; ++j)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        o[j][i] *= alpha[i];
            }
            // P (times the value scale for int8) enters the matrix engines as two f16 parts of P * 2^pe; pe moves
            // down (O rescaled by a power of 2, exact) when a block's largest product would leave [0, 2^15)
            const float vscale = kI8 ? a.vs[row] : 1.0f;
            float px[8];
            float pm = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                px[i] = kI8 ? pr[i] * vscale : pr[i];
                pm = sycl::fmax(pm, px[i]);
            }
            if constexpr (kI8)
                pm = sycl::reduce_over_group(sg, pm, sycl::maximum<float>());
            else
                pm = 1.0f;  // f16: the block holding the maximum has P = 1, the others less
            if (pm > 0.0f && (pe == kNoExp || sycl::ldexp(pm, pe) >= 32768.0f)) {
                const int en = f16_exponent(pm);
                if (pe != kNoExp) {
                    const float f = sycl::ldexp(1.0f, en - pe);
#pragma unroll
                    for (int j = 0; j < kQSteps; ++j)
                        o[j] *= f;
                }
                pe = en;
            }
            short8_v phi, plo;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const F16Pair pp = split_f16(sycl::ldexp(px[i], pe == kNoExp ? 0 : pe));
                phi[i] = pp.hi;
                plo[i] = pp.lo;
            }
            // V tiles of the block's four groups: rows of tokens 4 g .. 4 g + 3
            constexpr int kLoads = kI8 ? kDq / 32 : kDq / 16;  // V loads a group
            ushort4_v vt[4 * kLoads];
#pragma unroll
            for (int g4 = 0; g4 < 4; ++g4) {
                const int gi = static_cast<int>(b) * 4 + g4;
                const int tok = static_cast<int>(key_of(gi * 4, nsel4, vis4, ssel));
#pragma unroll
                for (int c = 0; c < kLoads; ++c) {
                    const int col = kI8 ? (sgid * kDq + c * 32) / 2 : sgid * kDq + c * 16;
                    vt[g4 * kLoads + c] = __builtin_IB_subgroup_block_read_flat_u16_m4k16v1(
                        vbase, vwidth - 1, vh - 1, vpitch - 1, int2_v{col, tok});
                }
            }
            // O += P V
            if constexpr (kI8) {
                // u16 view of the codes: lane l holds dims 2l, 2l + 1 of a 32-dim slice; tiles 2c (low bytes) and
                // 2c + 1 (high bytes)
#pragma unroll
                for (int c = 0; c < kQSteps / 2; ++c) {
                    int8_v blo, bhi;
#pragma unroll
                    for (int g4 = 0; g4 < 4; ++g4) {
                        const ushort4_v r4 = vt[g4 * kLoads + c];
#pragma unroll
                        for (int pr2 = 0; pr2 < 2; ++pr2) {
                            // rows 2 pr2 and 2 pr2 + 1 (keys): their low bytes (dim 2l) and high bytes (dim 2l + 1)
                            const uint32_t d =
                                static_cast<uint32_t>(r4[2 * pr2]) | (static_cast<uint32_t>(r4[2 * pr2 + 1]) << 16);
                            blo[2 * g4 + pr2] = i8pair_to_h2(d & 0x00ff00ffu);
                            bhi[2 * g4 + pr2] = i8pair_to_h2((d >> 8) & 0x00ff00ffu);
                        }
                    }
                    o[2 * c] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(o[2 * c], phi, blo);
                    o[2 * c] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(o[2 * c], plo, blo);
                    o[2 * c + 1] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(o[2 * c + 1], phi, bhi);
                    o[2 * c + 1] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(o[2 * c + 1], plo, bhi);
                }
            } else {
#pragma unroll
                for (int j = 0; j < kQSteps; ++j) {
                    int8_v vb;
#pragma unroll
                    for (int g4 = 0; g4 < 4; ++g4) {
                        const ushort4_v r4 = vt[g4 * kLoads + j];
                        vb[2 * g4] =
                            static_cast<int>(static_cast<uint32_t>(r4[0]) | (static_cast<uint32_t>(r4[1]) << 16));
                        vb[2 * g4 + 1] =
                            static_cast<int>(static_cast<uint32_t>(r4[2]) | (static_cast<uint32_t>(r4[3]) << 16));
                    }
                    o[j] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(o[j], phi, vb);
                    o[j] = __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(o[j], plo, vb);
                }
            }
        }
        float lt[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            lt[i] = sycl::reduce_over_group(sg, l[i], sycl::plus<float>());
        const float ounscale = sycl::ldexp(1.0f, pe == kNoExp ? 0 : -pe);
        // dims of tile j, lane l
        const auto dim = [&](int j) {
            if constexpr (kI8) {
                return sgid * kDq + (j / 2) * 32 + 2 * lane + (j % 2);
            } else {
                return sgid * kDq + j * 16 + lane;
            }
        };
        if (a.split == 1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float inv = lt[i] > 0.0f ? ounscale / lt[i] : 0.0f;
                float* dst = a.out + (t * kHq + kvh * kGqa + i) * kD;
#pragma unroll
                for (int j = 0; j < kQSteps; ++j)
                    dst[dim(j)] = o[j][i] * inv;
            }
            return;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float* dst = a.part + ((t * kHq + kvh * kGqa + i) * a.split + sp) * kPart;
#pragma unroll
            for (int j = 0; j < kQSteps; ++j)
                dst[dim(j)] = o[j][i] * ounscale;
            if (sgid == 0 && lane == 0) {
                dst[kD] = m[i];
                dst[kD + 1] = lt[i];
            }
        }
    }
};

// out[r] = sum_s w_s O_s / sum_s w_s l_s, w_s = exp2(m_s - max_s m_s), in split order.
void attn_combine(sycl::queue& q, sycl::event dep, const float* part, float* out, int64_t rows, int64_t split) {
    note("attn.combine", q.submit([&](sycl::handler& h) {
        h.depends_on(dep);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * 64, 64), [=](sycl::nd_item<1> it) {
            const auto r = static_cast<int64_t>(it.get_group(0));
            const int d = static_cast<int>(it.get_local_id(0)) * 4;
            const float* pr = part + r * split * kPart;
            float mm = kNegInf;
            for (int64_t s = 0; s < split; ++s)
                mm = sycl::fmax(mm, pr[s * kPart + kD]);
            sycl::float4 acc(0.0f);
            float den = 0.0f;
            for (int64_t s = 0; s < split; ++s) {
                const float ms = pr[s * kPart + kD];
                if (ms == kNegInf) continue;
                const float w = sycl::native::exp2(ms - mm);
                den = sycl::fma(w, pr[s * kPart + kD + 1], den);
                const sycl::float4 x = *reinterpret_cast<const sycl::float4*>(pr + s * kPart + d);
                acc = sycl::fma(sycl::float4(w), x, acc);
            }
            *reinterpret_cast<sycl::float4*>(out + r * kD + d) = den > 0.0f ? acc / den : sycl::float4(0.0f);
        });
    }));
}

}  // namespace

void qsa_debug_caps(int candidate_cap, int band_cap) {
    g_dbg_cap = candidate_cap;
    g_dbg_ucap = band_cap;
}
void qsa_debug_stats(uint32_t* device_counters) {
    g_dbg_stats = device_counters;
}
void qsa_debug_events(std::vector<std::pair<const char*, sycl::event>>* events) {
    g_dbg_events = events;
}

// Enough for any call with T' <= T (the plan's buffers are not monotone in T) and the same G.
size_t qsa_select_scratch_bytes(int64_t T, int64_t G) {
    size_t m = 0;
    for (int64_t t = 1; t <= T; ++t)
        m = std::max(m, select_plan(t, G).total);
    return m;
}

void qsa_select(sycl::queue& q, const float* qi, const half* kg, const int32_t* pos, int32_t* sel, int64_t T, int64_t G,
                void* scratch) {
    if (T <= 0) return;
    const SelectPlan p = select_plan(T, G);
    auto* base = static_cast<uint8_t*>(scratch);
    float* knorm = p.norms ? reinterpret_cast<float*>(base + p.off_norm) : nullptr;
    sycl::event ev;
    if (p.norms) {
        ev = q.parallel_for(sycl::range<1>(static_cast<size_t>(G)), [=](sycl::id<1> i) {
            const auto* r = reinterpret_cast<const sycl::vec<half, 8>*>(kg + i[0] * kID);
            float s = 0.0f;
            for (int c = 0; c < kID / 8; ++c) {
                const sycl::vec<half, 8> x = r[c];
                for (int e = 0; e < 8; ++e) {
                    const float f = x[e];
                    s = sycl::fma(f, f, s);
                }
            }
            knorm[i] = sycl::sqrt(s);
        });
        note("select.norms", ev);
    }
    ScoreArgs a{};
    a.qi = qi;
    a.kg = kg;
    a.pos = pos;
    a.knorm = knorm;
    a.hdr = reinterpret_cast<int32_t*>(base + p.off_hdr);
    a.lo = reinterpret_cast<float*>(base + p.off_lo);
    a.hi = reinterpret_cast<float*>(base + p.off_hi);
    a.gid = reinterpret_cast<int32_t*>(base + p.off_gid);
    a.T = T;
    a.G = G;
    a.pairs = p.pairs;
    a.splits = p.splits;
    a.chunk = p.chunk;
    a.cap = p.cap;
    a.msamp = p.msamp;
    a.stats = g_dbg_stats;
    const int nsg = static_cast<int>(std::min<int64_t>(8, p.pairs));
    const auto wgs = static_cast<size_t>(ceil_div(p.pairs, nsg) * p.splits);
    ev = q.submit([&](sycl::handler& h) {
        h.depends_on(ev);
        const sycl::nd_range<1> r(wgs * nsg * kSg, nsg * kSg);
        if (p.norms) {
            h.parallel_for(r, ScoreKernel<0, 4>{a});
        } else {
            h.parallel_for(r, ScoreKernel<1, 2>{a});
        }
    });
    note("select.score", ev);
    ResolveArgs b{
        T,     qi,       kg,    pos,    sel,     a.hdr,  a.lo,        a.hi,
        a.gid, p.splits, p.cap, p.ucap, p.msamp, p.scap, g_dbg_stats, g_dbg_ucap > 0 ? g_dbg_ucap : (1 << 30)};
    if (p.splits == 1) {
        constexpr int kSgs = 8;
        note("select.resolve", q.submit([&](sycl::handler& h) {
            h.depends_on(ev);
            sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(kResolveSgWords * kSgs), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(ceil_div(T, kSgs)) * kSgs * kSg, kSgs * kSg),
                           ResolveSgKernel{b, slm});
        }));
        return;
    }
    const ResolveLayout lay = resolve_layout(static_cast<int>(p.splits), static_cast<int>(p.cap), p.scap, p.ucap);
    note("select.resolve", q.submit([&](sycl::handler& h) {
        h.depends_on(ev);
        sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(static_cast<size_t>(lay.total)), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * p.resolve_wg, p.resolve_wg), ResolveKernel{b, slm});
    }));
}

}  // namespace xs::sycl_be

namespace xs::sycl_be {

// Enough for any call with T' <= T.
size_t qsa_attention_scratch_bytes(int64_t T) {
    size_t m = 0;
    for (int64_t t = 1; t <= T; ++t) {
        const int64_t split = attn_split(t);
        if (split > 1) m = std::max(m, static_cast<size_t>(t * kHq * split * kPart) * sizeof(float));
    }
    return m;
}

template <typename KV>
void qsa_attention(sycl::queue& q, const float* qp, const KV* k, const KV* v, const KvQuantized* kv, const int32_t* sel,
                   const int32_t* pos, float* out, int64_t T, int64_t N, float scale, void* scratch) {
    if (T <= 0) return;
    constexpr bool kI8 = std::is_void_v<KV>;
    AttnArgs a{};
    a.qp = qp;
    if constexpr (kI8) {
        if (kv == nullptr || kv->k.format != quant::KvFormat::I8 || kv->v.format != quant::KvFormat::I8) {
            throw std::invalid_argument("qsa_attention: KV = void needs int8 key and value streams");
        }
        a.k = kv->k.codes;
        a.v = kv->v.codes;
        a.ks = reinterpret_cast<const float*>(kv->k.scales);
        a.vs = reinterpret_cast<const float*>(kv->v.scales);
    } else {
        static_assert(std::is_same_v<KV, half>, "qsa_attention: KV is sycl::half or void (int8)");
        a.k = reinterpret_cast<const uint8_t*>(k);
        a.v = reinterpret_cast<const uint8_t*>(v);
    }
    a.sel = sel;
    a.pos = pos;
    a.out = out;
    a.T = T;
    a.N = N;
    a.split = attn_split(T);
    a.part = static_cast<float*>(scratch);
    a.qmul = scale * kLog2e;
    const auto wgs = static_cast<size_t>(T * kHkv * a.split);
    sycl::event ev = note(kI8 ? "attn.i8" : "attn.f16", q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(AttnKernel<kI8>::kSlmFloats), h);
        constexpr int kSgs = AttnKernel<kI8>::kAttnSgs;
        h.parallel_for(sycl::nd_range<1>(wgs * kSgs * kSg, kSgs * kSg), AttnKernel<kI8>{a, slm});
    }));
    if (a.split > 1) attn_combine(q, ev, a.part, out, T * kHq, a.split);
}

template void qsa_attention<half>(sycl::queue&, const float*, const half*, const half*, const KvQuantized*,
                                  const int32_t*, const int32_t*, float*, int64_t, int64_t, float, void*);
template void qsa_attention<void>(sycl::queue&, const float*, const void*, const void*, const KvQuantized*,
                                  const int32_t*, const int32_t*, float*, int64_t, int64_t, float, void*);

}  // namespace xs::sycl_be
