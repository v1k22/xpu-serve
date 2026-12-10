// graph.h Candidates: what the host's sampler reads of a row of a vocabulary instead of the row, in two launches.
//
// The scan: a work-group a (row, chunk of kChunk columns) keeps each tile of kTile columns' best element as a 64-bit
// key (the value's order-preserving bits above the inverted index: one unsigned order, larger value first, lower index
// among equals), and the chunk's largest logit with its sums of exp(l - max) and exp((l - max) / t) in f64.
// The pick: a work-group a row. The row's largest logit and sums from the chunks' (in chunk order). The k largest: the
// row's k largest lie in its k best tiles, and every element of a row's k best tiles is at least the k-th best tile's
// best; a histogram of the tiles' bests by distance below the row's largest (bins of log2(1 + 8 d), fine near the top)
// gives a bin edge with at least k tiles above it, and the elements above that edge in those tiles (k to a few k) are
// gathered into local memory and sorted (bitonic). A row whose gathered elements would not fit (values tied over many
// tiles) takes them by a radix select of the k-th largest key over the same elements instead. The draw: the chunk its
// uniform falls in by the chunks' sums, then that chunk's weights in f64 by an exclusive scan over the work-group.
// Integer atomics count and place; the sort makes the order of the places irrelevant: the same bits every run.

#include <cstdint>
#include <limits>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/head/sycl_head.h"
#include "util/error.h"

namespace xs::sycl_be {
namespace {

constexpr int64_t kTile = 16;                           // columns a tile: a sub-group's load
constexpr int kScanGroup = 256;                         // work-items of a chunk
constexpr int kTilesPerItem = 8;                        // a work-item's elements, one in each of its sub-group's tiles
constexpr int64_t kChunk = kScanGroup * kTilesPerItem;  // columns a chunk
constexpr int kPickGroup = 512;                         // work-items of a row's pick
constexpr int kBins = 1024;                             // bins of the tiles' bests by distance below the largest
constexpr int kGather = 4096;                           // elements the pick gathers into local memory at the most
constexpr int64_t kMaxChunks = 1024;                    // chunks a row: their sums held in local memory for the draw

struct ChunkSums {
    double max;  // the chunk's largest logit
    double s1;   // sum exp(l - max)
    double st;   // sum exp((l - max) / t)
};

// The order-preserving bits of a value: larger first, NaN below every other value (-inf included).
inline uint32_t ordered(float v) {
    const uint32_t u = sycl::bit_cast<uint32_t>(v);
    if (v != v) return 0;
    return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}
inline uint64_t key_of(float v, int64_t index) {
    return (static_cast<uint64_t>(ordered(v)) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(index));
}
inline int64_t index_of(uint64_t key) { return static_cast<int64_t>(0xFFFFFFFFu - static_cast<uint32_t>(key)); }
inline float value_of(uint64_t key) {
    const auto u = static_cast<uint32_t>(key >> 32);
    return sycl::bit_cast<float>((u & 0x80000000u) != 0 ? (u & 0x7FFFFFFFu) : ~u);
}
// The bin of a value `d` below the row's largest: finer near it (a 64th of an octave of 1 + 8 d).
inline int bin_of(float d) {
    if (!(d < 8000.0f)) return kBins - 1;  // far below, -inf, NaN
    return sycl::min(kBins - 1, static_cast<int>(sycl::log2(1.0f + 8.0f * sycl::fmax(d, 0.0f)) * 64.0f));
}

int64_t tiles_of(int64_t width) { return ceil_div(width, kTile); }
int64_t chunks_of(int64_t width) { return ceil_div(width, kChunk); }
size_t row_bytes(int64_t width) {
    return static_cast<size_t>(tiles_of(width)) * sizeof(uint64_t) +
           static_cast<size_t>(chunks_of(width)) * sizeof(ChunkSums);
}

}  // namespace

bool candidates_fit(int64_t width, int64_t k) {
    return width >= 1 && width < std::numeric_limits<int32_t>::max() && k >= 1 && k <= kCandidatesMaxK &&
           k <= width && chunks_of(width) <= kMaxChunks;
}

size_t candidates_scratch(int64_t rows, int64_t width) { return static_cast<size_t>(rows) * row_bytes(width); }

namespace {

// The two launches; kSums: the sums and the draw too (Candidates), else the k largest alone (TopK).
template <bool kSums>
void select(sycl::queue& q, const float* logits, const float* draws, float* values, int32_t* indices, float* sums,
            int32_t* drawn, int64_t rows, int64_t width, int64_t k, void* scratch) {
    XS_CHECK(candidates_fit(width, k), "sycl candidates: ", k, " of rows of ", width);
    XS_CHECK(scratch != nullptr && reinterpret_cast<uintptr_t>(scratch) % 64 == 0, "sycl candidates: no scratch");
    const int64_t tiles = tiles_of(width), chunks = chunks_of(width);
    char* base = static_cast<char*>(scratch);
    // [row][tile] keys, then [row][chunk] sums
    auto* tile_keys = reinterpret_cast<uint64_t*>(base);
    auto* chunk_sums = reinterpret_cast<ChunkSums*>(base + static_cast<size_t>(rows * tiles) * sizeof(uint64_t));

    syclex::nd_launch(q, sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(chunks * kScanGroup)},
                                           {1, static_cast<size_t>(kScanGroup)}),
                      [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
        const auto group = it.get_group();
        const sycl::sub_group sg = it.get_sub_group();
        const auto r = static_cast<int64_t>(it.get_group(0));
        const auto c = static_cast<int64_t>(it.get_group(1));
        const auto s = static_cast<int64_t>(sg.get_group_linear_id());
        const auto lane = static_cast<int64_t>(sg.get_local_linear_id());
        const float* x = logits + r * width;
        const int64_t first = c * kChunk + s * kTile * kTilesPerItem;  // the sub-group's first tile's first column
        float v[kTilesPerItem];
        float most = -std::numeric_limits<float>::infinity();
        #pragma unroll
        for (int j = 0; j < kTilesPerItem; ++j) {
            const int64_t e = first + j * kTile + lane;
            v[j] = e < width ? x[e] : -std::numeric_limits<float>::infinity();
            const uint64_t key = e < width ? key_of(v[j], e) : 0;
            const uint64_t best = sycl::reduce_over_group(sg, key, sycl::maximum<uint64_t>());
            const int64_t tile = (first + j * kTile) / kTile;
            if (lane == 0 && tile < tiles) tile_keys[r * tiles + tile] = best;
            if (e < width) most = sycl::fmax(most, v[j]);
        }
        const float m = sycl::reduce_over_group(group, most, sycl::maximum<float>());
        double s1 = 0.0, st = 0.0;
        if constexpr (kSums) {
            const double t = draws[r * 4 + 2];
            #pragma unroll
            for (int j = 0; j < kTilesPerItem; ++j) {
                const int64_t e = first + j * kTile + lane;
                if (e >= width || !(v[j] > -std::numeric_limits<float>::infinity())) continue;
                const double d = static_cast<double>(v[j]) - static_cast<double>(m);
                const double w1 = sycl::exp(d);
                s1 += w1;
                if (t > 0.0) st += t == 1.0 ? w1 : sycl::exp(d / t);
            }
            s1 = sycl::reduce_over_group(group, s1, sycl::plus<double>());
            st = sycl::reduce_over_group(group, st, sycl::plus<double>());
        }
        if (it.get_local_linear_id() == 0) chunk_sums[r * chunks + c] = ChunkSums{m, s1, st};
    });

    const auto gathered = static_cast<size_t>(kGather);
    syclex::submit(q, [&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist(sycl::range<1>(kBins), h);
        sycl::local_accessor<uint64_t, 1> cand(sycl::range<1>(gathered), h);
        sycl::local_accessor<double, 1> chunk_w(sycl::range<1>(static_cast<size_t>(chunks)), h);
        sycl::local_accessor<int64_t, 1> shared(sycl::range<1>(8), h);
        sycl::local_accessor<double, 1> shared_f(sycl::range<1>(2), h);
        sycl::local_accessor<uint32_t, 1> counter(sycl::range<1>(1), h);
        syclex::nd_launch(h, sycl::nd_range<1>(static_cast<size_t>(rows * kPickGroup), kPickGroup),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSubGroup)]] {
            const auto group = it.get_group();
            const auto r = static_cast<int64_t>(it.get_group(0));
            const auto lid = static_cast<int64_t>(it.get_local_id(0));
            const float* x = logits + r * width;
            const uint64_t* keys = tile_keys + r * tiles;
            const ChunkSums* cs = chunk_sums + r * chunks;
            const double u = kSums ? static_cast<double>(draws[r * 4]) + static_cast<double>(draws[r * 4 + 1]) : 0.0;
            const double t = kSums ? draws[r * 4 + 2] : 0.0;
            const auto excluded = kSums ? static_cast<int64_t>(draws[r * 4 + 3]) : -1;
            using LocalAtomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                 sycl::access::address_space::local_space>;

            // The row's largest logit and its sums, from the chunks' in chunk order.
            float most = -std::numeric_limits<float>::infinity();
            for (int64_t c = lid; c < chunks; c += kPickGroup) most = sycl::fmax(most, static_cast<float>(cs[c].max));
            const float m = sycl::reduce_over_group(group, most, sycl::maximum<float>());
            double s1 = 0.0, st = 0.0;
            for (int64_t c = lid; c < chunks && kSums; c += kPickGroup) {
                const double cm = cs[c].max;
                if (!(cm > -std::numeric_limits<double>::infinity())) {
                    if (t > 0.0) chunk_w[c] = 0.0;
                    continue;
                }
                s1 += cs[c].s1 * sycl::exp(cm - static_cast<double>(m));
                if (t > 0.0) {
                    const double w = cs[c].st * (t == 1.0 ? sycl::exp(cm - static_cast<double>(m))
                                                          : sycl::exp((cm - static_cast<double>(m)) / t));
                    chunk_w[c] = w;
                    st += w;
                }
            }
            s1 = sycl::reduce_over_group(group, s1, sycl::plus<double>());
            st = sycl::reduce_over_group(group, st, sycl::plus<double>());

            // The bin edge with at least k tiles above it: the tiles' bests by bin, then the first bin whose running
            // count reaches k.
            for (int64_t b = lid; b < kBins; b += kPickGroup) hist[b] = 0;
            if (lid == 0) {
                shared[0] = kBins - 1;  // fewer than k tiles above the last bin: all of them
                counter[0] = 0;
            }
            sycl::group_barrier(group);
            for (int64_t i = lid; i < tiles; i += kPickGroup) {  // most tiles fall far below: the last bin, not counted
                const int b = bin_of(m - value_of(keys[i]));
                if (b < kBins - 1) LocalAtomic(hist[b]).fetch_add(1u);
            }
            sycl::group_barrier(group);
            constexpr int kBinsPerItem = kBins / kPickGroup;
            uint32_t mine = 0;
            for (int j = 0; j < kBinsPerItem; ++j) mine += hist[lid * kBinsPerItem + j];
            uint32_t before = sycl::exclusive_scan_over_group(group, mine, sycl::plus<uint32_t>());
            if (before < static_cast<uint32_t>(k) && before + mine >= static_cast<uint32_t>(k)) {
                for (int j = 0; j < kBinsPerItem; ++j) {
                    before += hist[lid * kBinsPerItem + j];
                    if (before >= static_cast<uint32_t>(k)) {
                        shared[0] = lid * kBinsPerItem + j;
                        break;
                    }
                }
            }
            sycl::group_barrier(group);
            const int edge = static_cast<int>(shared[0]);
            // The elements above the edge in the tiles above it: every one of the row's k largest is among them.
            const auto each_candidate = [&](auto&& f) {
                for (int64_t i = lid; i < tiles; i += kPickGroup) {
                    if (bin_of(m - value_of(keys[i])) > edge) continue;
                    for (int64_t e = i * kTile; e < sycl::min(width, (i + 1) * kTile); ++e) {
                        const float ve = x[e];
                        if (bin_of(m - ve) <= edge) f(key_of(ve, e));
                    }
                }
            };
            each_candidate([&](uint64_t key) {
                const uint32_t at = LocalAtomic(counter[0]).fetch_add(1u);
                if (at < static_cast<uint32_t>(kGather)) cand[at] = key;
            });
            sycl::group_barrier(group);
            auto count = static_cast<int64_t>(counter[0]);
            sycl::group_barrier(group);
            if (count > kGather) {
                // Too many to gather (values tied over many tiles): the k-th largest key of the same elements by a
                // radix select, a byte at a time from the top, then exactly the k keys at or above it.
                uint64_t prefix = 0;
                uint32_t need = static_cast<uint32_t>(k);
                for (int byte = 7; byte >= 0; --byte) {
                    const int shift = 8 * byte;
                    for (int64_t b = lid; b < 256; b += kPickGroup) hist[b] = 0;
                    sycl::group_barrier(group);
                    each_candidate([&](uint64_t key) {
                        if (byte == 7 || (key >> (shift + 8)) == (prefix >> (shift + 8))) {
                            LocalAtomic(hist[(key >> shift) & 0xFF]).fetch_add(1u);
                        }
                    });
                    sycl::group_barrier(group);
                    if (lid == 0) {
                        uint32_t above = 0;
                        int d = 255;
                        for (; d > 0 && above + hist[d] < need; --d) above += hist[d];
                        shared[2] = d;
                        shared[3] = need - above;
                    }
                    sycl::group_barrier(group);
                    prefix |= static_cast<uint64_t>(shared[2]) << shift;
                    need = static_cast<uint32_t>(shared[3]);
                    sycl::group_barrier(group);
                }
                if (lid == 0) counter[0] = 0;
                sycl::group_barrier(group);
                each_candidate([&](uint64_t key) {
                    if (key < prefix) return;
                    cand[LocalAtomic(counter[0]).fetch_add(1u)] = key;
                });
                sycl::group_barrier(group);
                count = k;
            }
            // Sorted, larger keys first (bitonic over a power of two, the rest padded with key 0, below any element).
            int64_t span = 1;
            while (span < count) span *= 2;
            for (int64_t i = count + lid; i < span; i += kPickGroup) cand[i] = 0;
            sycl::group_barrier(group);
            for (int64_t size = 2; size <= span; size *= 2) {
                for (int64_t stride = size / 2; stride > 0; stride /= 2) {
                    for (int64_t p = lid; p < span / 2; p += kPickGroup) {
                        const int64_t a = (p / stride) * 2 * stride + p % stride;
                        const int64_t b = a + stride;
                        const uint64_t ka = cand[a], kb = cand[b];
                        if ((a & size) == 0 ? ka < kb : ka > kb) {
                            cand[a] = kb;
                            cand[b] = ka;
                        }
                    }
                    sycl::group_barrier(group);
                }
            }
            for (int64_t i = lid; i < k; i += kPickGroup) {
                const int64_t e = index_of(cand[i]);
                values[r * k + i] = x[e];
                indices[r * k + i] = static_cast<int32_t>(e);
            }

            if constexpr (!kSums) return;
            // The draw: the chunk the uniform falls in, then the token in it; or none.
            const float lx = excluded >= 0 ? x[excluded] : 0.0f;
            int64_t token = -1;
            if (draws[r * 4] >= 0.0f && t > 0.0) {
                const double wx = excluded >= 0 ? sycl::exp((static_cast<double>(lx) - m) / t) : 0.0;
                if (lid == 0) {
                    double left = u * (st - wx);
                    int64_t at = -1, last = -1;
                    for (int64_t c = 0; c < chunks; ++c) {
                        const bool holds = excluded >= c * kChunk && excluded < (c + 1) * kChunk;
                        const double w = chunk_w[c] - (holds ? wx : 0.0);
                        if (w <= 0.0) continue;
                        last = c;
                        if (left < w) {
                            at = c;
                            break;
                        }
                        left -= w;
                    }
                    shared[4] = at >= 0 ? at : last;
                    shared_f[0] = at >= 0 ? left : std::numeric_limits<double>::infinity();
                }
                sycl::group_barrier(group);
                const int64_t c = shared[4];
                const double left = shared_f[0];
                constexpr int kPer = static_cast<int>(kChunk / kPickGroup);
                const int64_t lo = c * kChunk + lid * kPer;
                double w[kPer];
                double sum = 0.0;
                #pragma unroll
                for (int j = 0; j < kPer; ++j) {
                    const int64_t e = lo + j;
                    w[j] = e < width && e != excluded ? sycl::exp((static_cast<double>(x[e]) - m) / t) : 0.0;
                    sum += w[j];
                }
                double run = sycl::exclusive_scan_over_group(group, sum, sycl::plus<double>());
                int64_t found = std::numeric_limits<int64_t>::max(), last = -1;
                #pragma unroll
                for (int j = 0; j < kPer; ++j) {
                    if (w[j] <= 0.0) continue;
                    last = lo + j;
                    if (found == std::numeric_limits<int64_t>::max() && left < run + w[j]) found = lo + j;
                    run += w[j];
                }
                found = sycl::reduce_over_group(group, found, sycl::minimum<int64_t>());
                last = sycl::reduce_over_group(group, last, sycl::maximum<int64_t>());
                token = found != std::numeric_limits<int64_t>::max() ? found : last;
            }
            if (lid == 0) {
                float* out = sums + r * 6;
                const auto hi_s1 = static_cast<float>(s1), hi_st = static_cast<float>(st);
                out[0] = hi_s1;
                out[1] = static_cast<float>(s1 - static_cast<double>(hi_s1));
                out[2] = hi_st;
                out[3] = static_cast<float>(st - static_cast<double>(hi_st));
                out[4] = lx;
                out[5] = token >= 0 ? x[token] : 0.0f;
                drawn[r] = static_cast<int32_t>(token);
            }
        });
    });
}

}  // namespace

void candidates(sycl::queue& q, const float* logits, const float* draws, float* values, int32_t* indices, float* sums,
                int32_t* drawn, int64_t rows, int64_t width, int64_t k, void* scratch) {
    select<true>(q, logits, draws, values, indices, sums, drawn, rows, width, k, scratch);
}

void topk_select(sycl::queue& q, const float* x, float* values, int32_t* indices, int64_t rows, int64_t width,
                 int64_t k, void* scratch) {
    select<false>(q, x, nullptr, values, indices, nullptr, nullptr, rows, width, k, scratch);
}

}  // namespace xs::sycl_be
