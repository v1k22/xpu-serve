// Sampler over a row's candidates (graph.h Candidates, cpu-ref's op): the token the whole row gives, drawn from the
// same stream, wherever the candidates tell it, for every filter, seed and draft; and the log-probabilities.
#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <random>
#include <vector>

#include "backend/cpu_ref/ops.h"
#include "engine/sampler.h"

namespace xs {
namespace {

// A row's candidates as the engine reads them from the op's outputs for `draw` (Engine::row_candidates).
struct Summary {
    std::vector<HostTensor> out;
    RowCandidates of(int64_t vocab, int32_t excluded) const {
        const int64_t k = out[0].dim(1);
        const float* s = out[2].data<float>();
        RowCandidates c;
        c.values = std::span<const float>(out[0].data<float>(), static_cast<size_t>(k));
        c.ids = std::span<const int32_t>(out[1].data<int32_t>(), static_cast<size_t>(k));
        c.vocab = vocab;
        c.sum = static_cast<double>(s[0]) + static_cast<double>(s[1]);
        c.sum_drawn = static_cast<double>(s[2]) + static_cast<double>(s[3]);
        c.excluded = excluded;
        c.excluded_logit = s[4];
        c.drawn = out[3].data<int32_t>()[0];
        c.drawn_logit = s[5];
        return c;
    }
};

Summary summarize(const std::vector<float>& row, std::array<float, 4> draw, int64_t k) {
    const auto n = static_cast<int64_t>(row.size());
    const HostTensor logits = HostTensor::from_vector(DType::F32, {1, n}, row);
    const HostTensor draws = HostTensor::from_vector(DType::F32, {1, 4}, std::vector<float>(draw.begin(), draw.end()));
    return {cpu_ref::candidates(logits, draws, k)};
}

// Rows of a few kinds: spread logits, peaked ones, flat ones (many tokens near the top), values tied in runs.
std::vector<float> make_row(std::mt19937& rng, int64_t n, int kind) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> row(static_cast<size_t>(n));
    for (float& v : row) v = normal(rng);
    switch (kind % 4) {
        case 0: for (float& v : row) v *= 3.0f; break;
        case 1: row[static_cast<size_t>(rng() % n)] += 14.0f; row[static_cast<size_t>(rng() % n)] += 11.0f; break;
        case 2: for (float& v : row) v *= 0.3f; break;
        case 3: for (float& v : row) v = std::round(v * 4.0f) / 4.0f; break;
    }
    return row;
}

struct Case {
    float temperature;
    int top_k;
    float top_p, min_p;
};

}  // namespace

TEST_CASE("candidates tell the whole row's token: every filter, seeds, drafts, rows that tie; else they say not") {
    constexpr int64_t kVocab = 3000, kK = 64;
    const Case cases[] = {
        {0.0f, 0, 1.0f, 0.0f},  {0.8f, 40, 1.0f, 0.0f}, {0.8f, 64, 0.9f, 0.0f},  {1.0f, 1, 1.0f, 0.0f},
        {1.0f, 0, 1.0f, 0.0f},  {0.6f, 0, 1.0f, 0.0f},  {1.3f, 0, 1.0f, 0.0f},   {1.0f, 0, 0.95f, 0.0f},
        {0.7f, 0, 0.8f, 0.0f},  {1.0f, 20, 0.95f, 0.0f}, {1.0f, 0, 1.0f, 0.1f},  {1.0f, 0, 1.0f, 1e-6f},
        {0.9f, 50, 0.7f, 0.05f}, {1.0f, 0, 0.5f, 0.2f},  {1.0f, 3000, 1.0f, 0.0f}};
    int told = 0, untold = 0, whole = 0;
    for (const Case& c : cases) {
        CAPTURE(c.temperature);
        CAPTURE(c.top_k);
        CAPTURE(c.top_p);
        CAPTURE(c.min_p);
        for (uint64_t seed = 1; seed <= 6; ++seed) {
            SamplingParams p;
            p.temperature = c.temperature;
            p.top_k = c.top_k;
            p.top_p = c.top_p;
            p.min_p = c.min_p;
            p.seed = seed;
            Sampler on_rows(p), on_candidates(p);
            std::mt19937 rng(static_cast<uint32_t>(seed * 7919));
            // A run of steps, each a round of up to two drafts as the engine verifies them: row i checks draft i with
            // the stream's i-th next uniform, its residual draw the (i + 1)-th; the last row draws with the k-th.
            for (int step = 0; step < 8; ++step) {
                const int drafts = static_cast<int>(rng() % 3);
                std::vector<std::vector<float>> rows;
                std::vector<int32_t> draft;
                std::vector<Summary> summaries;
                for (int i = 0; i <= drafts; ++i) {
                    rows.push_back(make_row(rng, kVocab, static_cast<int>(seed) + step + i));
                    if (i < drafts) {  // drafts the target likes, or not
                        const int32_t best = static_cast<int32_t>(
                            std::max_element(rows[i].begin(), rows[i].end()) - rows[i].begin());
                        draft.push_back(rng() % 2 == 0 ? best : static_cast<int32_t>(rng() % kVocab));
                    }
                    const bool last = i == drafts;
                    const size_t ahead = last ? static_cast<size_t>(i) : static_cast<size_t>(i) + 1;
                    summaries.push_back(summarize(rows[i], on_candidates.candidate_draw(kVocab, ahead,
                                                                                         last ? -1 : draft[i]), kK));
                }
                for (int i = 0; i <= drafts; ++i) {
                    const bool last = i == drafts;
                    const RowCandidates row = summaries[static_cast<size_t>(i)].of(kVocab, last ? -1 : draft[i]);
                    std::vector<float> a = rows[i];
                    const int32_t want = last ? on_rows.sample(a, {}, {}) : on_rows.verify(a, {}, {}, draft[i]);
                    int32_t got = 0;
                    if (on_candidates.determined(row, last ? nullptr : &draft[i])) {
                        ++told;
                        whole += row.drawn >= 0;
                        got = last ? on_candidates.sample(row) : on_candidates.verify(row, draft[i]);
                    } else {  // the engine reads the row then
                        ++untold;
                        std::vector<float> b = rows[i];
                        got = last ? on_candidates.sample(b, {}, {}) : on_candidates.verify(b, {}, {}, draft[i]);
                    }
                    CHECK(got == want);
                    if (got != want || (!last && got != draft[i])) break;
                }
            }
            // The streams went alike: the next draws agree.
            CHECK(on_rows.uniform() == on_candidates.uniform());
        }
    }
    MESSAGE(told, " rows told by their candidates (", whole, " drawn from the whole row), ", untold, " not");
    CHECK(told > 500);
    CHECK(whole > 50);
    CHECK(untold > 0);  // flat rows past 64 candidates under a top-p or min-p cut
}

TEST_CASE("candidates do not tell a row with penalties, a top-k past them, or a draw the device was not asked for") {
    std::mt19937 rng(3);
    const std::vector<float> row = make_row(rng, 500, 0);
    SamplingParams p;
    p.temperature = 1.0f;
    p.seed = 1;
    SamplingParams penalized = p;
    penalized.repetition_penalty = 1.2f;
    CHECK(!Sampler(penalized).candidates_serve(16, 500));
    SamplingParams wide = p;
    wide.top_k = 100;
    CHECK(!Sampler(wide).candidates_serve(16, 500));
    CHECK(Sampler(p).candidates_serve(16, 500));
    // A whole-row draw needs the device's: a summary made without a draw does not tell it.
    Sampler s(p);
    const Summary none = summarize(row, {-1.0f, 0.0f, 0.0f, -1.0f}, 16);
    CHECK(!s.determined(none.of(500, -1), nullptr));
    const Summary drawn = summarize(row, s.candidate_draw(500, 0, -1), 16);
    CHECK(s.determined(drawn.of(500, -1), nullptr));
    const int32_t draft = 7;
    CHECK(!s.determined(drawn.of(500, -1), &draft));  // the draw did not leave the draft out
}

TEST_CASE("log-probabilities from a row's candidates: the whole row's, the drawn token's and the draft's too") {
    std::mt19937 rng(9);
    for (int kind = 0; kind < 4; ++kind) {
        CAPTURE(kind);
        const std::vector<float> row = make_row(rng, 2000, kind);
        SamplingParams p;
        p.temperature = 1.0f;
        p.seed = 2;
        Sampler s(p);
        const Summary sum = summarize(row, s.candidate_draw(2000, 0, 5), 32);
        const RowCandidates c = sum.of(2000, 5);
        for (const int32_t token : {c.ids[0], c.ids[31], c.drawn, int32_t{5}}) {
            CAPTURE(token);
            const TokenLogprobs want = token_logprobs(row, token, 20);
            const TokenLogprobs got = token_logprobs(c, token, 20);
            CHECK(got.logprob == want.logprob);
            CHECK(got.top == want.top);
        }
    }
}

}  // namespace xs
