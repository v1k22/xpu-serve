// Qwen4's sparse attention (SparseAttention) on the GPU against cpu-ref's fp64 op, over Qwen4-35B-A3B's shapes and
// past its budget (2,048 tokens), so queries drop groups: an f16 and an int8 cache, prefill chunks then decode steps
// and verifies of up to 8 queries, keys that tie, and two sequences stepped together (run_segments). The indexer's
// keys are built so that every query's ranking of the groups has gaps far wider than f16 rounding (the GPU scores f16
// group keys, cpu-ref f64 ones), or ties bit for bit on both: the choice is the same on both, and the outputs differ
// by the cache's rounding alone. With the rows' positions on several axes (sparse_positions_cases.h): positions equal
// to the rows' indices give the outputs of a run without them, bit for bit.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "device_test_support.h"
#include "quant/kv_format.h"
#include "sparse_positions_cases.h"
#include "util/error.h"
#include "util/half.h"

using namespace xs;
using namespace xs::graph;
namespace dev = xs::test::device;

namespace {

constexpr int64_t kHeads = 16, kKvHeads = 2, kDim = 256, kIndexHeads = 4, kIndexDim = 128, kHalf = 64;
constexpr int64_t kGroup = 4, kBudget = 2048, kRotary = 64;

Graph sparse_graph(bool segmented) {
    Graph g;
    if (segmented) g.allow_segments();
    const int slot = g.add_kv_slot(kKvHeads, kDim, 0, "layer0");
    const int index = g.add_kv_slot(1, kHalf, 0, "layer0.indexer");
    const Value q = g.input("q", DType::F32, {kT, kHeads, kDim});
    const auto [k, v] = g.kv_cache(slot, g.input("k", DType::F32, {kT, kKvHeads, kDim}),
                                   g.input("v", DType::F32, {kT, kKvHeads, kDim}));
    const Value iq = g.input("iq", DType::F32, {kT, kIndexHeads, kIndexDim});
    const auto [ik, iv] =
        g.kv_cache(index, g.input("ik", DType::F32, {kT, 1, kHalf}), g.input("iv", DType::F32, {kT, 1, kHalf}));
    HostTensor key_norm(DType::F32, {kIndexDim});
    for (int64_t c = 0; c < kIndexDim; ++c)
        key_norm.data<float>()[c] = c < kHalf ? 0.5f + 0.01f * c : 1.0f;
    HostTensor inv_freq(DType::F32, {kRotary / 2});
    for (int64_t i = 0; i < kRotary / 2; ++i) {
        inv_freq.data<float>()[i] = static_cast<float>(std::pow(1e7, -2.0 * i / kRotary));
    }
    SparseAttentionAttrs a;
    a.scale = 1.0f / 16.0f;
    a.budget = kBudget;
    a.group = kGroup;
    a.eps = 1e-6f;
    a.rotary_dim = kRotary;
    g.output("out", g.sparse_attention(q, k, v, iq, ik, iv, g.constant(std::move(key_norm)),
                                       g.constant(std::move(inv_freq)), a));
    return g;
}

float f16_exact(float x) {
    return f16_to_f32(f32_to_f16(x));
}

// The inputs of a sequence's tokens [first, first + count): random q, k, v; indexer keys whose groups score 4 a_g
// against every query (a_g a permutation of evenly spaced values), so rankings have gaps of 3.6 / groups. With `ties`,
// every key is (0, .., 0, a_g, 0, ..) with a_g = +1 for two groups in five and -1 for the rest: every group scores
// one value or exactly 0, bit for bit on both backends, so the choice is all ties (the positive groups first, the
// lower first, then groups of key 0 the lower first).
struct Inputs {
    explicit Inputs(uint32_t seed, int64_t tokens, bool ties = false) : rng(seed), ties(ties) {
        const int64_t groups = tokens / kGroup + 1;
        std::vector<int64_t> perm(static_cast<size_t>(groups));
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), std::mt19937(seed));
        for (int64_t g = 0; g < groups; ++g) {
            const auto x = static_cast<uint32_t>(perm[static_cast<size_t>(g)]);
            score.push_back(ties ? (x % 5 < 2 ? 1.0f : -1.0f)
                                 : f16_exact(0.05f + 0.9f * static_cast<float>(x) / groups));
        }
        std::mt19937 noise(seed + 1);
        std::uniform_real_distribution<float> d(-0.3f, 0.3f);
        for (int64_t c = 0; c < kHalf; ++c)
            shared_rot.push_back(ties ? 0.0f : f16_exact(d(noise)));  // the same in every row
    }
    TensorMap step(int64_t first, int64_t count, quant::KvFormats kv, TensorMap* reference) {
        TensorMap in;
        in["q"] = rng.uniform(DType::F32, {count, kHeads, kDim});
        in["k"] = rng.uniform(DType::F32, {count, kKvHeads, kDim});
        in["v"] = rng.uniform(DType::F32, {count, kKvHeads, kDim});
        HostTensor iq(DType::F32, {count, kIndexHeads, kIndexDim}), ik(DType::F32, {count, 1, kHalf}),
            iv(DType::F32, {count, 1, kHalf});
        std::fill_n(iq.data<float>(), iq.numel(), 0.0f);
        for (int64_t t = 0; t < count; ++t) {
            for (int64_t h = 0; h < kIndexHeads; ++h)
                iq.data<float>()[(t * kIndexHeads + h) * kIndexDim + kHalf] = 1;
            const float a = score[static_cast<size_t>((first + t) / kGroup)];
            for (int64_t c = 0; c < kHalf; ++c)
                ik.data<float>()[t * kHalf + c] = shared_rot[static_cast<size_t>(c)];
            std::fill_n(iv.data<float>() + t * kHalf, kHalf, 0.0f);
            iv.data<float>()[t * kHalf] = a;
            iv.data<float>()[t * kHalf + 1] = ties ? 0.0f : f16_exact(std::sqrt(1.0f - a * a));
        }
        in["iq"] = iq;
        in["ik"] = ik;
        in["iv"] = iv;
        *reference = in;
        for (const auto& [name, format] : {std::pair{"k", kv.k}, std::pair{"v", kv.v}}) {
            HostTensor stored = in.at(name).clone();  // what the GPU's cache keeps
            if (format != quant::KvFormat::Float) {
                quant::round_trip_kv(format, stored.data<float>(), stored.numel() / kDim, kDim);
            } else {
                for (int64_t i = 0; i < stored.numel(); ++i)
                    stored.data<float>()[i] = f16_exact(stored.data<float>()[i]);
            }
            (*reference)[name] = stored;
        }
        return in;
    }
    test::TensorRng rng;
    bool ties;
    std::vector<float> score, shared_rot;
};

test::Tensor64 to64(const HostTensor& t) {
    return test::to_f64(t);
}

const std::vector<int64_t> kSteps{512, 512, 512, 512, 512, 64, 1, 1, 3, 1};

// `b`'s rows from `at` equal to `a`'s, bit for bit.
bool rows_equal(const HostTensor& b, int64_t at, const HostTensor& a) {
    const size_t row = static_cast<size_t>(a.numel() / a.dim(0)) * sizeof(float);
    return std::memcmp(b.data<float>() + at * (a.numel() / a.dim(0)), a.data<float>(), row * a.dim(0)) == 0;
}

HostTensor concat_rows(const HostTensor& a, const HostTensor& b) {
    Dims shape = a.shape();
    shape[0] += b.dim(0);
    HostTensor out(DType::F32, shape);
    std::memcpy(out.data<float>(), a.data<float>(), a.nbytes());
    std::memcpy(out.data<float>() + a.numel(), b.data<float>(), b.nbytes());
    return out;
}

// Rows [first, first + count) of every tensor of `in`.
TensorMap rows_of(const TensorMap& in, int64_t first, int64_t count) {
    TensorMap out;
    for (const auto& [name, t] : in) {
        Dims shape = t.shape();
        const int64_t row = t.numel() / shape[0];
        shape[0] = count;
        HostTensor r(DType::F32, shape);
        std::memcpy(r.data<float>(), t.data<float>() + first * row, static_cast<size_t>(count * row) * sizeof(float));
        out[name] = std::move(r);
    }
    return out;
}

// The outputs of a fresh GPU session run through `steps` (rows [first, first + count) of a tensor map each).
std::vector<HostTensor> fresh_run(const std::vector<std::tuple<const TensorMap*, int64_t, int64_t>>& steps) {
    const auto session = dev::backend().compile(sparse_graph(false), test::MemoryWeights{}, dev::options(4096));
    std::vector<HostTensor> outs;
    for (const auto& [in, first, count] : steps) {
        TensorMap out;
        session->run(rows_of(*in, first, count), out);
        outs.push_back(out.at("out"));
    }
    return outs;
}

// One sequence through `steps` on the GPU and on cpu-ref (over the values the GPU's cache keeps).
void one_sequence(quant::KvFormats kv, uint32_t seed, const std::vector<int64_t>& steps = kSteps, bool ties = false,
                  int64_t context = 4096) {
    SessionOptions o = dev::options(context);
    o.kv = kv;
    const auto gpu = dev::backend().compile(sparse_graph(false), test::MemoryWeights{}, o);
    SessionOptions ro;
    ro.precision = DType::F32;
    ro.max_context = context;
    const auto cpu = make_backend("cpu-ref")->compile(sparse_graph(false), test::MemoryWeights{}, ro);
    Inputs inputs(seed, context, ties);
    int64_t first = 0;
    for (const int64_t count : steps) {
        TensorMap reference, out, expected;
        const TensorMap in = inputs.step(first, count, kv, &reference);
        gpu->run(in, out);
        cpu->run(reference, expected);
        first += count;
        CAPTURE(first);
        CHECK(dev::close(str_cat("sparse attention ", quant::kv_formats_name(kv)), out.at("out"),
                         to64(expected.at("out")), dev::Tolerance{2e-3, 2e-3}));
    }
}

}  // namespace

TEST_SUITE("device sparse attention" * doctest::skip(!dev::enabled())) {
    TEST_CASE("sparse attention past its budget over an f16 cache, prefill chunks then decode steps") {
        if (!dev::is_f16()) return;  // an f32 cache is cpu-ref's (checked below)
        one_sequence({}, 41);
    }
    TEST_CASE("sparse attention over an int8 cache") {
        if (!dev::is_f16()) return;
        one_sequence({quant::KvFormat::I8, quant::KvFormat::I8}, 42);
    }
    TEST_CASE("steps of 1 to 8 queries past the budget (decode, a speculative verify) over f16 and int8 caches") {
        // A few queries select in the dense layout (every group's interval, a work-group a row), up to 3 attend on the
        // decode kernel and their partial rows merge in the few-row combine; steps end inside groups.
        if (!dev::is_f16()) return;
        const std::vector<int64_t> steps{512, 512, 512, 512, 64, 1, 2, 3, 5, 8, 1, 8, 4, 7, 6};
        one_sequence({}, 45, steps);
        one_sequence({quant::KvFormat::I8, quant::KvFormat::I8}, 46, steps);
    }
    TEST_CASE("ties: groups of one score are chosen the lower first, then groups of key 0") {
        // Every key scores one value or exactly 0. Below 1,280 groups fewer than 512 score above 0 and the rest of
        // the choice is groups of key 0 (lowest first); past it the 512 lowest of the positive groups, a band larger
        // than the decode resolve holds in local memory (its fallback).
        if (!dev::is_f16()) return;
        const std::vector<int64_t> steps{1024, 1024, 1, 3, 8, 1024, 1024, 1024, 1, 3, 8, 2};
        one_sequence({}, 47, steps, true, 8192);
        one_sequence({quant::KvFormat::I8, quant::KvFormat::I8}, 48, {1024, 1024, 1024, 1024, 1024, 1024, 1, 3}, true,
                     8192);
    }
    TEST_CASE("below its budget a few queries attend on the paged decode kernel; the group keys follow past it") {
        // Steps of up to 16 queries that keep every group (2,051 keys at the most) are causal attention over all
        // the keys, which the GPU runs without the indexer; the group keys those steps leave are made by the first
        // step past the budget.
        if (!dev::is_f16()) return;
        const std::vector<int64_t> steps{300, 1, 3, 16, 1700, 30, 1, 1, 3, 16};
        one_sequence({}, 43, steps);
        one_sequence({quant::KvFormat::I8, quant::KvFormat::I8}, 44, steps);
    }
    TEST_CASE("sparse attention refuses an f32 cache and the TurboQuant formats by name") {
        if (dev::is_f16()) {
            SessionOptions o = dev::options(4096);
            o.kv = {quant::KvFormat::Turbo4, quant::KvFormat::Turbo4};
            CHECK_THROWS_WITH_AS(dev::backend().compile(sparse_graph(false), test::MemoryWeights{}, o),
                                 doctest::Contains("an f16 or i8 KV cache"), Error);
        } else {
            CHECK_THROWS_WITH_AS(dev::backend().compile(sparse_graph(false), test::MemoryWeights{}, dev::options()),
                                 doctest::Contains("an f16 or i8 KV cache"), Error);
        }
    }
    TEST_CASE("group keys kept from step to step: a cut sequence and a copied prefix equal fresh runs") {
        // The GPU keeps each complete group's indexer key in the slot and makes only the new ones a step; rows cut
        // back and written again (inside a group), or a prefix copied over a longer sequence, must make theirs again.
        if (!dev::is_f16()) return;
        SessionOptions o = dev::options(4096);
        o.sequences = 2;
        const auto kept = dev::backend().compile(sparse_graph(false), test::MemoryWeights{}, o);
        TensorMap unused;
        Inputs ia(11, 4096), ib(12, 4096), ic(13, 4096);  // different indexer keys at the same positions
        const TensorMap a = ia.step(0, 3000, {}, &unused), b = ib.step(0, 3000, {}, &unused);
        const TensorMap c = ic.step(0, 3000, {}, &unused);
        const auto run = [&](const TensorMap& in, int64_t first, int64_t count) {
            TensorMap out;
            kept->run(rows_of(in, first, count), out);
            return out.at("out");
        };
        kept->use(0);
        for (const auto& [first, count] : std::vector<std::pair<int64_t, int64_t>>{
                 {0, 1024}, {1024, 1024}, {2048, 552}, {2600, 1}, {2601, 2}}) {
            run(a, first, count);
        }
        kept->truncate(2590);  // inside group 647: its key and the next two are made again from b's rows
        const HostTensor refill = run(b, 2590, 10), next = run(b, 2600, 1);
        const std::vector<HostTensor> want =
            fresh_run({{&a, 0, 1024}, {&a, 1024, 1024}, {&a, 2048, 542}, {&b, 2590, 10}, {&b, 2600, 1}});
        CHECK(rows_equal(refill, 0, want[3]));
        CHECK(rows_equal(next, 0, want[4]));

        kept->use(1);  // a longer sequence of c's rows, then sequence 0's first 2,400 copied over it
        const std::vector<std::pair<int64_t, int64_t>> longer{{0, 1024}, {1024, 1024}, {2048, 952}};
        for (const auto& [first, count] : longer) {
            run(c, first, count);
        }
        kept->copy_prefix(0, 0, 2400);
        const HostTensor after = run(c, 2400, 10);
        const std::vector<HostTensor> want_copy =
            fresh_run({{&a, 0, 1024}, {&a, 1024, 1024}, {&a, 2048, 352}, {&c, 2400, 10}});
        CHECK(rows_equal(after, 0, want_copy[3]));
    }
    TEST_CASE("group keys rotate at their first rows' positions on the axes the frequencies read") {
        if (!dev::is_f16()) return;
        test::sparse_positions::positions_on_axes(
            [](const Graph& g) { return dev::backend().compile(g, test::MemoryWeights{}, dev::options(4096)); },
            {kHeads, kKvHeads, kDim, kIndexHeads, kIndexDim, kGroup, kBudget, kRotary, {1024, 1024, 300, 1, 2}});
    }
    TEST_CASE("two sequences stepped together equal each stepped alone") {
        if (!dev::is_f16()) return;
        SessionOptions o = dev::options(4096);
        o.sequences = 2;
        const auto together = dev::backend().compile(sparse_graph(true), test::MemoryWeights{}, o);
        const auto alone = dev::backend().compile(sparse_graph(true), test::MemoryWeights{}, o);
        Inputs a(7, 4096), b(8, 4096);
        // Sequence 0 is long enough to drop groups; sequence 1 joins with a shorter cache.
        const std::vector<std::pair<int64_t, int64_t>> steps{{1024, 0}, {1024, 300}, {100, 2}, {1, 1}, {2, 1}};
        int64_t first_a = 0, first_b = 0;
        together->use(0);
        alone->use(0);
        for (const auto& [ca, cb] : steps) {
            TensorMap ra, rb;
            const TensorMap ia = a.step(first_a, ca, {}, &ra);
            const TensorMap ib = cb > 0 ? b.step(first_b, cb, {}, &rb) : TensorMap{};
            TensorMap out_a, out_b, out;
            alone->use(0);
            alone->run(ia, out_a);
            if (cb > 0) {
                alone->use(1);
                alone->run(ib, out_b);
                TensorMap joined;
                for (const auto& [name, t] : ia)
                    joined[name] = concat_rows(t, ib.at(name));
                const Segment segs[] = {{0, ca}, {1, cb}};
                together->run_segments(0, segs, joined, out, {});
                CHECK(rows_equal(out.at("out"), 0, out_a.at("out")));
                CHECK(rows_equal(out.at("out"), ca, out_b.at("out")));
            } else {
                together->use(0);
                together->run(ia, out);
                CHECK(rows_equal(out.at("out"), 0, out_a.at("out")));
            }
            first_a += ca;
            first_b += cb;
        }
    }
}
