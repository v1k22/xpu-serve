// The engine reading a sampled row's candidates (blocks::head_outputs) in place of its logits: the same tokens and
// log-probabilities as reading every row whole, for every filter and seed, with every drafter, batched; and the rows
// whose candidates do not tell their token read whole after the run (Session::fetch).
#include <doctest/doctest.h>

#include <vector>

#include "tiny_engine.h"

namespace xs {

using test::make_engine;
using test::make_lookup_engine;

namespace {

struct Recorded {
    std::vector<int32_t> tokens;
    std::vector<TokenLogprobs> logprobs;
    int rows_read_whole = 0;
};

Recorded run(Engine& engine, const GenerateRequest& r) {
    Recorded out;
    const GenerateResult result = engine.generate(r, [&](int32_t t, const TokenLogprobs* lp) {
        out.tokens.push_back(t);
        if (lp != nullptr) out.logprobs.push_back(*lp);
        return true;
    });
    REQUIRE(result.finish != FinishReason::Error);
    out.rows_read_whole = result.stats.rows_read_whole;
    return out;
}

void same(const Recorded& a, const Recorded& b) {
    CHECK(a.tokens == b.tokens);
    REQUIRE(a.logprobs.size() == b.logprobs.size());
    for (size_t i = 0; i < a.logprobs.size(); ++i) {
        CAPTURE(i);
        CHECK(a.logprobs[i].logprob == b.logprobs[i].logprob);
        CHECK(a.logprobs[i].top == b.logprobs[i].top);
    }
}

GenerateRequest request(const SamplingParams& p, int logprobs) {
    GenerateRequest r;
    r.prompt = {1, 7, 3, 12, 5, 9, 0, 14, 2, 11};
    r.sampling = p;
    r.max_new_tokens = 40;
    r.logprobs = logprobs;
    return r;
}

}  // namespace

TEST_CASE("candidates in the engine: a sampled request's tokens and log-probabilities as from its whole rows") {
    struct Case {
        float temperature;
        int top_k;
        float top_p, min_p;
        int logprobs;
    };
    const Case cases[] = {{0.0f, 0, 1.0f, 0.0f, 2},   {0.8f, 3, 1.0f, 0.0f, -1}, {1.0f, 0, 1.0f, 0.0f, -1},
                          {1.0f, 0, 1.0f, 0.0f, 0},   {0.7f, 0, 0.9f, 0.0f, 1},  {1.2f, 4, 0.8f, 0.0f, -1},
                          {1.0f, 0, 1.0f, 0.3f, -1},  {1.0f, 0, 0.6f, 0.1f, 3},  {1.0f, 8, 1.0f, 0.0f, -1},
                          {3.0f, 0, 0.999f, 0.0f, -1}, {3.0f, 0, 1.0f, 0.001f, 1}};
    int whole = 0;
    for (const Case& c : cases) {
        CAPTURE(c.temperature);
        CAPTURE(c.top_k);
        CAPTURE(c.top_p);
        CAPTURE(c.min_p);
        CAPTURE(c.logprobs);
        for (uint64_t seed = 1; seed <= 3; ++seed) {
            CAPTURE(seed);
            SamplingParams p;
            p.temperature = c.temperature;
            p.top_k = c.top_k;
            p.top_p = c.top_p;
            p.min_p = c.min_p;
            p.seed = seed;
            const GenerateRequest r = request(p, c.logprobs);
            for (const int64_t k : {int64_t{4}, int64_t{16}}) {
                CAPTURE(k);
                // Plain decoding, a chain drafter's rounds, a block drafter's, prompt lookup's.
                const Recorded rows = run(*make_engine(0, 4, true), r);
                const Recorded plain = run(*make_engine(0, 4, true, false, 1, false, 64, false, false, false, k), r);
                same(rows, plain);
                whole += plain.rows_read_whole;
                same(run(*make_engine(3, 4, true), r),
                     run(*make_engine(3, 4, true, false, 1, false, 64, false, false, false, k), r));
                same(run(*make_engine(2, 4, true, true), r),
                     run(*make_engine(2, 4, true, true, 1, false, 64, false, false, false, k), r));
                same(run(*make_lookup_engine(3, 4, {1, 3}, true), r),
                     run(*make_lookup_engine(3, 4, {1, 3}, true, 1, false, 64, false, k), r));
                if (k == 16) CHECK(plain.rows_read_whole == 0);  // every token a candidate
            }
        }
    }
    CHECK(whole > 0);  // four candidates of sixteen leave some top-p and min-p cuts untold
}

TEST_CASE("candidates in batched steps: each request's tokens as it runs alone, reading its rows whole or not") {
    SamplingParams sampled;
    sampled.temperature = 1.0f;
    sampled.top_p = 0.85f;
    sampled.seed = 4;
    SamplingParams penalized = sampled;  // reads its rows' logits beside the others' candidates
    penalized.repetition_penalty = 1.3f;
    penalized.seed = 5;
    SamplingParams whole = sampled;
    whole.top_p = 1.0f;
    whole.seed = 6;
    for (const int spec : {0, 2}) {
        CAPTURE(spec);
        for (const SamplingParams& other : {sampled, penalized, whole}) {
            const GenerateRequest a = request(whole, 2), b = request(other, -1);
            const Recorded alone_a = run(*make_engine(spec, 4, true), a);
            const Recorded alone_b = run(*make_engine(spec, 4, true), b);
            const auto engine = make_engine(spec, 4, true, false, 2, true, 64, false, false, false, 4);
            Recorded got_a, got_b;
            const auto ha = engine->start(a, [&](int32_t t, const TokenLogprobs* lp) {
                got_a.tokens.push_back(t);
                if (lp != nullptr) got_a.logprobs.push_back(*lp);
                return true;
            });
            const auto hb = engine->start(b, [&](int32_t t, const TokenLogprobs*) {
                got_b.tokens.push_back(t);
                return true;
            });
            REQUIRE(ha.has_value());
            REQUIRE(hb.has_value());
            std::vector<Engine::Handle> live{*ha, *hb};
            while (!live.empty()) {
                std::vector<Engine::Handle> decoding, next;
                for (const Engine::Handle h : live) {
                    if (engine->decoding(h)) {
                        decoding.push_back(h);
                    } else if (engine->advance(h)) {
                        engine->finish(h);
                    } else {
                        next.push_back(h);
                    }
                }
                const std::vector<bool> done = engine->advance_decoding(decoding);
                for (size_t i = 0; i < decoding.size(); ++i) {
                    if (done[i]) {
                        engine->finish(decoding[i]);
                    } else {
                        next.push_back(decoding[i]);
                    }
                }
                live = next;
            }
            same(alone_a, got_a);
            CHECK(alone_b.tokens == got_b.tokens);
        }
    }
}

}  // namespace xs
