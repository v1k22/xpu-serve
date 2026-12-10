// What reads a model's output rows: softmax; top-k by the rows' shape (wide rows by blocks, narrow ones in a
// sub-group's registers, a work-group, a work-item an element, or a work-item a row); sampling with temperature,
// top-k and top-p.

#include "backend/sycl/head/sycl_head.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

#include "backend/sycl/core/sycl_launch.h"
#include "util/error.h"

namespace xs::sycl_be {

void softmax(sycl::queue& q, const float* x, float* y, int64_t rows, int64_t width) {
    const size_t wg = width >= 256 ? 256 : 64;
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows) * wg, wg), [=](sycl::nd_item<1> it) {
        const int64_t r = static_cast<int64_t>(it.get_group(0));
        const float* xr = x + r * width;
        float* yr = y + r * width;
        const int64_t lid = static_cast<int64_t>(it.get_local_id(0));
        float peak = -std::numeric_limits<float>::infinity();
        for (int64_t i = lid; i < width; i += static_cast<int64_t>(wg))
            peak = sycl::fmax(peak, xr[i]);
        peak = sycl::reduce_over_group(it.get_group(), peak, sycl::maximum<float>());
        float sum = 0.0f;
        for (int64_t i = lid; i < width; i += static_cast<int64_t>(wg))
            sum += sycl::exp(xr[i] - peak);
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float inv = 1.0f / sum;
        for (int64_t i = lid; i < width; i += static_cast<int64_t>(wg))
            yr[i] = sycl::exp(xr[i] - peak) * inv;
    });
}

// Pick j of a row: the largest (value, then lowest index) strictly after pick j - 1 in that order. Few wide rows (a
// drafter's centroids) take a work-group each, a pick per pair of group reductions; many narrow rows (MoE routers,
// one per token) a work-item each. Very wide rows (a shortlist of a vocabulary) first keep the best of each block of
// kTopkBlock elements, and one sub-group then picks among the blocks, replacing a picked block's best by its next: a
// pick reads the block bests and one block instead of the row, and reduces within the sub-group (no barrier).
// Few narrow rows (a decode step's routers) take a work-item an element: its place among the picks is how many of
// its row come before it, which it counts in one pass over the row, where a work-item a row reads its row k times,
// one element after another.
constexpr int64_t kTopkRankItems = 4096;  // rows x width up to which an element counts its own place
constexpr int64_t kTopkGroupWidth = 512;
constexpr int kTopkGroup = 256;
constexpr int64_t kTopkWideWidth = 16384;
constexpr int64_t kTopkBlock = 256;
constexpr int kTopkLoad = 16;  // block bests per load

// Block bests per lane, whole loads: lane l owns blocks [l * per, (l + 1) * per), -inf past the last block.
int64_t topk_blocks_per_lane(int64_t width) {
    return ceil_div(ceil_div(ceil_div(width, kTopkBlock), kSubGroup), kTopkLoad) * kTopkLoad;
}

bool topk_wide(int64_t rows, int64_t width) {
    return width >= kTopkWideWidth && rows <= 64 && width < std::numeric_limits<int32_t>::max();
}

// Very wide rows and up to a candidates' k: the candidates' selection (sycl_candidates.cpp), a work-group a row whose
// cost hardly grows with k, where picking one after another costs a pass over the block bests each.
bool topk_selects(int64_t rows, int64_t width, int64_t k) {
    return topk_wide(rows, width) && k >= 8 && candidates_fit(width, k);
}

void topk_wide_rows(sycl::queue& q, const float* x, float* values, int32_t* indices, int64_t rows, int64_t width,
                    int64_t k, void* scratch) {
    const int64_t per = topk_blocks_per_lane(width);
    const int64_t slots = per * kSubGroup;  // of block bests per row
    auto* best_v = static_cast<float*>(scratch);
    auto* best_i = reinterpret_cast<int32_t*>(best_v + rows * slots);
    constexpr int32_t kNone = std::numeric_limits<int32_t>::max();
    constexpr float kLowest = -std::numeric_limits<float>::infinity();
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(slots)),
                         [=](sycl::item<2> it) {
                             const auto r = static_cast<int64_t>(it[0]);
                             const auto b = static_cast<int64_t>(it[1]);
                             float v = kLowest;
                             int32_t at = kNone;
                             for (int64_t e = b * kTopkBlock; e < std::min(width, (b + 1) * kTopkBlock); ++e) {
                                 if (at == kNone || x[r * width + e] > v) {
                                     v = x[r * width + e];
                                     at = static_cast<int32_t>(e);
                                 }
                             }
                             best_v[r * slots + b] = v;
                             best_i[r * slots + b] = at;
                         });
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows * kSubGroup), kSubGroup),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        using Load = sycl::vec<float, kTopkLoad>;
        const sycl::sub_group sg = it.get_sub_group();
        const auto r = static_cast<int64_t>(it.get_group(0));
        const auto lane = static_cast<int64_t>(it.get_local_id(0));
        const float* xr = x + r * width;
        float* bv = best_v + r * slots;
        int32_t* bi = best_i + r * slots;
        for (int64_t j = 0; j < k; ++j) {
            // the best block: the largest best, the lowest block among equals (its elements have the lower indices)
            float top = kLowest;
            int64_t top_b = slots;
            for (int64_t c = 0; c < per; c += kTopkLoad) {
                const Load v = *reinterpret_cast<const Load*>(bv + lane * per + c);
                #pragma unroll
                for (int e = 0; e < kTopkLoad; ++e) {
                    if (top_b == slots || v[e] > top) {
                        top = v[e];
                        top_b = lane * per + c + e;
                    }
                }
            }
            const float v = sycl::reduce_over_group(sg, top, sycl::maximum<float>());
            const int64_t b = sycl::reduce_over_group(sg, top == v ? top_b : slots, sycl::minimum<int64_t>());
            const int32_t i = bi[b];
            if (lane == 0) {
                values[r * k + j] = v;
                indices[r * k + j] = i;
            }
            // that block's best among what is left: after (v, i) in the picking order
            float next = kLowest;
            int32_t next_i = kNone;
            for (int64_t e = b * kTopkBlock + lane; e < std::min(width, (b + 1) * kTopkBlock); e += kSubGroup) {
                const float ve = xr[e];
                const bool left = ve < v || (ve == v && e > i);
                if (left && (next_i == kNone || ve > next)) {
                    next = ve;
                    next_i = static_cast<int32_t>(e);
                }
            }
            const int32_t any = sycl::reduce_over_group(sg, next_i, sycl::minimum<int32_t>());
            const float nv = sycl::reduce_over_group(sg, next_i == kNone ? kLowest : next, sycl::maximum<float>());
            const int32_t ni =
                sycl::reduce_over_group(sg, next_i != kNone && next == nv ? next_i : kNone, sycl::minimum<int32_t>());
            if (lane == 0) {
                bv[b] = any == kNone ? kLowest : nv;
                bi[b] = any == kNone ? kNone : ni;
            }
        }
    });
}

// Rows up to kTopkLanesWidth wide: a sub-group a row, lane l holding elements l + 16 j in registers (PER of them). Each
// of the k picks is every lane's best after the previous pick in the order (larger value first, lower index among
// equals; a NaN counts as the lowest value), then the sub-group's: no local memory, no barrier.
constexpr int64_t kTopkLanesWidth = 64 * kSubGroup;

template <int PER>
void topk_lanes_t(sycl::queue& q, const float* x, float* values, int32_t* indices, int64_t rows, int64_t width,
                  int64_t k) {
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows * kSubGroup), kSubGroup),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        constexpr float kLowest = -std::numeric_limits<float>::infinity();
        const sycl::sub_group sg = it.get_sub_group();
        const auto r = static_cast<int64_t>(it.get_group(0));
        const auto lane = static_cast<int32_t>(sg.get_local_linear_id());
        const float* xr = x + r * width;
        const auto w = static_cast<int32_t>(width);
        // Every load made and every choice a select, no branch: the loads go out together.
        float o[PER];  // the order's value: NaN as the lowest
        #pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int32_t i = lane + kSubGroup * j;
            const float v = xr[sycl::min(i, w - 1)];
            o[j] = (i < w) & (v == v) ? v : kLowest;
        }
        float prev_v = std::numeric_limits<float>::infinity();
        int32_t prev_i = -1;
        for (int64_t pick = 0; pick < k; ++pick) {
            float best_v = kLowest;
            int32_t best_i = w;
            #pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int32_t i = lane + kSubGroup * j;
                const bool after_prev = (o[j] < prev_v) | ((o[j] == prev_v) & (i > prev_i));
                const bool better = (best_i == w) | (o[j] > best_v);  // in index order: equals keep the first
                const bool take = (i < w) & after_prev & better;
                best_v = take ? o[j] : best_v;
                best_i = take ? i : best_i;
            }
            const float v = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
            const int32_t i = sycl::reduce_over_group(sg, best_i < w && best_v == v ? best_i : w,
                                                      sycl::minimum<int32_t>());
            if (lane == 0) {
                values[r * k + pick] = v > kLowest ? v : xr[i];  // a NaN or -inf as the row holds it
                indices[r * k + pick] = i;
            }
            prev_v = v;
            prev_i = i;
        }
    });
}

// The order of the picks on registers: a before b (the larger value, the lower index among equals).
template <int N>
inline bool topk_before(const float (&v)[N], const int32_t (&ix)[N], int a, int b) {
    return (v[a] > v[b]) | ((v[a] == v[b]) & (ix[a] < ix[b]));
}
template <int N>
inline void topk_order(float (&v)[N], int32_t (&ix)[N], int a, int b) {  // a before b afterwards
    const bool swap = topk_before(v, ix, b, a);
    const float va = v[a], vb = v[b];
    const int32_t ia = ix[a], ib = ix[b];
    v[a] = swap ? vb : va;
    v[b] = swap ? va : vb;
    ix[a] = swap ? ib : ia;
    ix[b] = swap ? ia : ib;
}
// Bitonic: a whole sort of N, or (MERGE) a bitonic sequence of N into order.
template <bool MERGE, int N>
inline void topk_bitonic(float (&v)[N], int32_t (&ix)[N]) {
    #pragma unroll
    for (int size = MERGE ? N : 2; size <= N; size *= 2) {
        #pragma unroll
        for (int stride = size / 2; stride > 0; stride /= 2) {
            #pragma unroll
            for (int a = 0; a < N; ++a) {
                const int b = a ^ stride;
                if (b < a) continue;
                if (MERGE || (a & size) == 0) {
                    topk_order(v, ix, a, b);
                } else {
                    topk_order(v, ix, b, a);
                }
            }
        }
    }
}

// Rows up to 16 * PER wide and k <= L: a sub-group a row; each lane sorts its elements (l + 16 j) in registers and
// keeps its first L, then four butterfly stages merge every lane's list with its partner's (the partner's reversed
// beside it, the better of each pair, a bitonic merge), so that every lane ends with the row's first L. A handful of
// shuffles where picking k one after another took two reductions each; every choice a select, no branch.
template <int PER, int L>
void topk_merge_t(sycl::queue& q, const float* x, float* values, int32_t* indices, int64_t rows, int64_t width,
                  int64_t k) {
    syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows * kSubGroup), kSubGroup),
                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        constexpr int N = PER > L ? PER : L;
        constexpr float kLowest = -std::numeric_limits<float>::infinity();
        const sycl::sub_group sg = it.get_sub_group();
        const auto r = static_cast<int64_t>(it.get_group(0));
        const auto lane = static_cast<int32_t>(sg.get_local_linear_id());
        const float* xr = x + r * width;
        const auto w = static_cast<int32_t>(width);
        float v[N];  // the order's value: NaN as the lowest
        int32_t ix[N];
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const int32_t i = lane + kSubGroup * j;
            const bool in = (j < PER) & (i < w);
            const float e = xr[sycl::min(i, w - 1)];
            v[j] = in & (e == e) ? e : kLowest;
            ix[j] = in ? i : std::numeric_limits<int32_t>::max();
        }
        topk_bitonic<false>(v, ix);
        float m[L];
        int32_t mi[L];
        #pragma unroll
        for (int j = 0; j < L; ++j) {
            m[j] = v[j];
            mi[j] = ix[j];
        }
        #pragma unroll
        for (int s = 1; s < kSubGroup; s *= 2) {
            #pragma unroll
            for (int j = 0; j < L; ++j) {
                const float pv = sycl::permute_group_by_xor(sg, m[L - 1 - j], s);
                const int32_t pi = sycl::permute_group_by_xor(sg, mi[L - 1 - j], s);
                const bool keep = (m[j] > pv) | ((m[j] == pv) & (mi[j] < pi));
                v[j] = keep ? m[j] : pv;
                ix[j] = keep ? mi[j] : pi;
            }
            float c[L];
            int32_t ci[L];
            #pragma unroll
            for (int j = 0; j < L; ++j) {
                c[j] = v[j];
                ci[j] = ix[j];
            }
            topk_bitonic<true>(c, ci);
            #pragma unroll
            for (int j = 0; j < L; ++j) {
                m[j] = c[j];
                mi[j] = ci[j];
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < L; ++j) {
                if (j < k) {
                    values[r * k + j] = m[j] > kLowest ? m[j] : xr[mi[j]];  // a NaN or -inf as the row holds it
                    indices[r * k + j] = mi[j];
                }
            }
        }
    });
}

void topk_lanes(sycl::queue& q, const float* x, float* values, int32_t* indices, int64_t rows, int64_t width,
                int64_t k) {
    const int64_t per = ceil_div(width, kSubGroup);
    if (per <= 16 && k <= 16) {
        const auto run = [&]<int PER>() {
            k <= 8 ? topk_merge_t<PER, 8>(q, x, values, indices, rows, width, k)
                   : topk_merge_t<PER, 16>(q, x, values, indices, rows, width, k);
        };
        return per <= 4 ? run.template operator()<4>() : run.template operator()<16>();
    }
    if (per <= 4) return topk_lanes_t<4>(q, x, values, indices, rows, width, k);
    if (per <= 16) return topk_lanes_t<16>(q, x, values, indices, rows, width, k);
    return topk_lanes_t<64>(q, x, values, indices, rows, width, k);
}

size_t topk_scratch(int64_t rows, int64_t width, int64_t k) {
    if (!topk_wide(rows, width)) return 0;
    if (topk_selects(rows, width, k)) return candidates_scratch(rows, width);
    return static_cast<size_t>(rows * topk_blocks_per_lane(width) * kSubGroup) * (sizeof(float) + sizeof(int32_t));
}

void sample(sycl::queue& q, const float* logits, const float* draws, int32_t* tokens, int64_t rows, int64_t width) {
    XS_CHECK(width >= 1 && width <= kSampleMaxWidth, "sycl sample: rows of ", width, " logits (at most ",
             kSampleMaxWidth, ")");
    constexpr int kGroup = 256;
    int64_t padded = 1;
    while (padded < width) padded *= 2;
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<float, 1> key(sycl::range<1>(static_cast<size_t>(padded)), h);
        sycl::local_accessor<int32_t, 1> idx(sycl::range<1>(static_cast<size_t>(padded)), h);
        sycl::local_accessor<float, 1> run(sycl::range<1>(static_cast<size_t>(padded)), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(rows * kGroup), kGroup), [=](sycl::nd_item<1> it) {
            constexpr float kLowest = -std::numeric_limits<float>::infinity();
            const auto group = it.get_group();
            const auto r = static_cast<int64_t>(it.get_group(0));
            const auto lane = static_cast<int64_t>(it.get_local_id(0));
            const float* l = logits + r * width;
            const float u = draws[r * 4], temperature = draws[r * 4 + 1], top_p = draws[r * 4 + 3];
            const auto top_k = static_cast<int64_t>(draws[r * 4 + 2]);
            // The first of the largest logits.
            const auto argmax = [&](int64_t n, bool shared) {
                float best = kLowest;
                int64_t at = n;
                for (int64_t i = lane; i < n; i += kGroup) {
                    const float v = shared ? key[i] : l[i];
                    if (at == n || v > best) {
                        best = v;
                        at = i;
                    }
                }
                const float m = sycl::reduce_over_group(group, best, sycl::maximum<float>());
                return std::pair{m, sycl::reduce_over_group(group, at < n && best == m ? at : n,
                                                            sycl::minimum<int64_t>())};
            };
            if (temperature <= 0.0f || top_k == 1) {
                const int64_t at = argmax(width, false).second;
                if (lane == 0) tokens[r] = static_cast<int32_t>(at);
                return;
            }
            const int64_t k = top_k > 0 ? std::min(width, top_k) : width;
            const bool in_order = k == width && top_p >= 1.0f;  // every token, in index order: no sort
            for (int64_t i = lane; i < padded; i += kGroup) {
                key[i] = i < width ? l[i] : kLowest;
                idx[i] = static_cast<int32_t>(i);
            }
            sycl::group_barrier(group);
            if (!in_order) {
                // Bitonic sort: larger logits first, equal ones the lower index first (the padding last).
                for (int64_t size = 2; size <= padded; size *= 2) {
                    for (int64_t stride = size / 2; stride > 0; stride /= 2) {
                        for (int64_t t = lane; t < padded / 2; t += kGroup) {
                            const int64_t a = (t / stride) * 2 * stride + t % stride;
                            const int64_t b = a + stride;
                            const auto before = [&](int64_t x, int64_t y) {
                                return key[x] > key[y] || (key[x] == key[y] && idx[x] < idx[y]);
                            };
                            if ((a & size) == 0 ? before(b, a) : before(a, b)) {
                                const float kv = key[a];
                                key[a] = key[b];
                                key[b] = kv;
                                const int32_t iv = idx[a];
                                idx[a] = idx[b];
                                idx[b] = iv;
                            }
                        }
                        sycl::group_barrier(group);
                    }
                }
            }
            const int64_t n = in_order ? width : k;  // the candidates, in key's order
            const float largest = in_order ? argmax(width, true).first : key[0];
            // Weights and their running sum: each lane a contiguous chunk, the chunks' sums scanned.
            const int64_t chunk = (n + kGroup - 1) / kGroup;
            const int64_t lo = std::min(n, lane * chunk), hi = std::min(n, lo + chunk);
            float sum = 0.0f;
            for (int64_t i = lo; i < hi; ++i) {
                sum += sycl::exp((key[i] - largest) / temperature);
                run[i] = sum;
            }
            const float before = sycl::exclusive_scan_over_group(group, sum, sycl::plus<float>());
            for (int64_t i = lo; i < hi; ++i)
                run[i] += before;
            sycl::group_barrier(group);
            // The cut: the first candidate whose running weight reaches top_p of the total.
            int64_t cut = n - 1;
            if (!in_order && top_p < 1.0f) {
                const float reach = top_p * run[n - 1];
                int64_t first = n;
                for (int64_t i = lo; i < hi && first == n; ++i) {
                    if (run[i] >= reach) first = i;
                }
                cut = std::min(n - 1, sycl::reduce_over_group(group, first, sycl::minimum<int64_t>()));
            }
            // The draw: the first candidate whose running weight passes u times the kept total (else the last one
            // with any weight, where rounding put the draw).
            const float left = u * run[cut];
            int64_t first = n, last = -1;
            for (int64_t i = lo; i <= std::min(hi - 1, cut); ++i) {
                const float w = run[i] - (i > 0 ? run[i - 1] : 0.0f);
                if (w > 0.0f) last = i;
                if (first == n && run[i] > left && w > 0.0f) first = i;
            }
            first = sycl::reduce_over_group(group, first, sycl::minimum<int64_t>());
            last = sycl::reduce_over_group(group, last, sycl::maximum<int64_t>());
            if (lane == 0) tokens[r] = idx[first < n ? first : std::max<int64_t>(last, 0)];
        });
    });
}

void topk(sycl::queue& q, const float* x, float* values, int32_t* indices, int64_t rows, int64_t width, int64_t k,
          void* scratch) {
    if (topk_wide(rows, width)) {
        XS_CHECK(scratch != nullptr && reinterpret_cast<uintptr_t>(scratch) % 64 == 0, "sycl topk: no scratch");
        if (topk_selects(rows, width, k)) return topk_select(q, x, values, indices, rows, width, k, scratch);
        topk_wide_rows(q, x, values, indices, rows, width, k, scratch);
        return;
    }
    if (width <= kTopkLanesWidth && k <= width) {
        topk_lanes(q, x, values, indices, rows, width, k);
        return;
    }
    if (width >= kTopkGroupWidth && rows <= 64) {
        syclex::nd_launch(q, sycl::nd_range<1>(static_cast<size_t>(rows * kTopkGroup), kTopkGroup),
                          [=](sycl::nd_item<1> it) {
            const auto group = it.get_group();
            const auto r = static_cast<int64_t>(it.get_group(0));
            const auto lane = static_cast<int64_t>(it.get_local_id(0));
            const float* xr = x + r * width;
            float prev_v = std::numeric_limits<float>::infinity();
            int64_t prev_i = -1;
            for (int64_t j = 0; j < k; ++j) {
                float best_v = -std::numeric_limits<float>::infinity();
                int64_t best_i = width;
                for (int64_t i = lane; i < width; i += kTopkGroup) {
                    const float v = xr[i];
                    const bool after_prev = v < prev_v || (v == prev_v && i > prev_i);
                    if (after_prev && (best_i == width || v > best_v)) {
                        best_v = v;
                        best_i = i;
                    }
                }
                const float v = sycl::reduce_over_group(group, best_v, sycl::maximum<float>());
                const int64_t i = sycl::reduce_over_group(group, best_i < width && best_v == v ? best_i : width,
                                                          sycl::minimum<int64_t>());
                if (lane == 0) {
                    values[r * k + j] = v;
                    indices[r * k + j] = static_cast<int32_t>(i);
                }
                prev_v = v;
                prev_i = i;
            }
        });
        return;
    }
    if (rows * width <= kTopkRankItems) {
        // Whole loads where every row starts on one (the arena aligns its values).
        const bool loads = width % kTopkLoad == 0 && reinterpret_cast<uintptr_t>(x) % (kTopkLoad * sizeof(float)) == 0;
        const sycl::range<2> elements(static_cast<size_t>(rows), static_cast<size_t>(width));
        syclex::parallel_for(q, elements, [=](sycl::item<2> it) {
            using Load = sycl::vec<float, kTopkLoad>;
            using Count = sycl::vec<int32_t, kTopkLoad>;
            constexpr float kLowest = -std::numeric_limits<float>::infinity();
            const auto r = static_cast<int64_t>(it[0]);
            const auto i = static_cast<int32_t>(it[1]);
            const float* xr = x + r * width;
            // An element comes before this one with a larger value, or the same at a lower index; a NaN counts as the
            // lowest value, so every element has a place of its own.
            const float mine = xr[i];
            const float v = mine == mine ? mine : kLowest;
            int32_t place = 0;
            if (loads) {  // a load's elements compared as one vector: none is read back one by one
                Count before(0);
                Count index(0);
                #pragma unroll
                for (int e = 0; e < kTopkLoad; ++e) index[e] = e;
                for (int32_t c = 0; c < static_cast<int32_t>(width); c += kTopkLoad) {
                    const Load read = *reinterpret_cast<const Load*>(xr + c);
                    const Load o = sycl::select(Load(kLowest), read, read == read);
                    before -= (o > Load(v)) | ((o == Load(v)) & ((index + Count(c)) < Count(i)));
                }
                static_assert(kTopkLoad == 16, "the sum below halves a load of 16");
                const sycl::vec<int32_t, 8> s8 = before.lo() + before.hi();
                const sycl::vec<int32_t, 4> s4 = s8.lo() + s8.hi();
                const sycl::vec<int32_t, 2> s2 = s4.lo() + s4.hi();
                place = s2[0] + s2[1];
            } else {
                for (int32_t j = 0; j < static_cast<int32_t>(width); ++j) {
                    const float read = xr[j];
                    const float o = read == read ? read : kLowest;
                    place += (o > v || (o == v && j < i)) ? 1 : 0;
                }
            }
            if (place < k) {
                values[r * k + place] = mine;
                indices[r * k + place] = i;
            }
        });
        return;
    }
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> idx) {
        const int64_t r = static_cast<int64_t>(idx[0]);
        const float* xr = x + r * width;
        float prev_v = std::numeric_limits<float>::infinity();
        int64_t prev_i = -1;
        for (int64_t j = 0; j < k; ++j) {
            float best_v = -std::numeric_limits<float>::infinity();
            int64_t best_i = -1;
            for (int64_t i = 0; i < width; ++i) {
                const float v = xr[i];
                const bool after_prev = v < prev_v || (v == prev_v && i > prev_i);
                if (after_prev && (best_i < 0 || v > best_v)) {
                    best_v = v;
                    best_i = i;
                }
            }
            values[r * k + j] = best_v;
            indices[r * k + j] = static_cast<int32_t>(best_i);
            prev_v = best_v;
            prev_i = best_i;
        }
    });
}

}  // namespace xs::sycl_be
