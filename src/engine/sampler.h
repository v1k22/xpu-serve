#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <random>
#include <span>
#include <vector>

#include "engine/types.h"

namespace xs {

// A row of logits as a target program's head summarizes it (graph.h Candidates, blocks::head_outputs): its largest
// logits, the sums of its weights and a token drawn from the whole row. What Sampler and token_logprobs read in place
// of the row, where it tells them what the row would.
struct RowCandidates {
    std::span<const float> values;  // the row's largest logits, larger first (equal ones the lower id first)
    std::span<const int32_t> ids;
    int64_t vocab = 0;
    double sum = 0.0;        // sum of exp(l - largest) over the row
    double sum_drawn = 0.0;  // sum of exp((l - largest) / t) over the row, t the draw's temperature; 0: none
    int32_t excluded = -1;   // the token the draw left out (a residual draw's draft), and its logit
    float excluded_logit = 0.0f;
    int32_t drawn = -1;      // the token the draw took from the whole row, and its logit; -1: none
    float drawn_logit = 0.0f;
};

// Turns one row of logits into a token. Penalties look at `history` (prompt + generated so far for the repetition
// penalty, generated only for presence/frequency, as in OpenAI's definition).
class Sampler {
public:
    explicit Sampler(const SamplingParams& params);

    int32_t sample(std::span<float> logits, std::span<const int32_t> prompt, std::span<const int32_t> generated);

    // Speculative decoding: checks a drafter's `draft` (proposed with probability 1) against these logits by
    // rejection sampling. Returns `draft` with probability p(draft), else a token drawn from p without it, so the
    // result is distributed exactly as sample()'s (greedy: the argmax, accepted when it equals the draft).
    int32_t verify(std::span<float> logits, std::span<const int32_t> prompt, std::span<const int32_t> generated,
                   int32_t draft);

    // The same from a row's candidates in place of the row: the token sample() (verify() with `draft`) gives for the
    // row, drawing from the stream as it does. Only where determined() says the candidates tell it.
    int32_t sample(const RowCandidates& row);
    int32_t verify(const RowCandidates& row, int32_t draft);
    // Whether a row's candidates tell sample()'s token (verify()'s with `draft` when not null): not with penalties, a
    // top-k past the candidates, a top-p or min-p cut past them, nor a draw from the whole row the device did not make.
    bool determined(const RowCandidates& row, const int32_t* draft);
    // Whether `count` candidates of rows of `vocab` can tell its tokens at all (no penalties, no top-k past them).
    bool candidates_serve(int64_t count, int64_t vocab) const {
        return !penalizes() && (params_.top_k <= count || params_.top_k >= vocab);
    }

    // What the device's draw for a row's candidates is to be (graph.h Candidates' draws row: u as two f32, t, x) for a
    // row of `vocab` logits: a draw from the whole row (the sampler's draws are its every token in index order) with
    // the stream's `ahead`-th next uniform, leaving `excluded` out (a residual draw's draft; -1: none); else just the
    // sum at the temperature where a top-p cut over the whole row reads it; else nothing.
    std::array<float, 4> candidate_draw(int64_t vocab, size_t ahead, int32_t excluded);

    // The uniform draw in [0, 1) the next non-greedy sample() would make (its token is where u times its candidates'
    // total weight falls), taken from the same stream: for a sampler on a device (graph.h Sample) that this sampler's
    // stream drives. Greedy sampling draws nothing.
    double uniform() { return next_uniform(); }
    bool greedy() const { return params_.temperature <= 0.0f || params_.top_k == 1; }

    // False when sample() and verify() return the largest logit's index whatever the history (greedy, no penalties):
    // a row's argmax then stands for its logits.
    bool needs_logits() const { return !greedy() || penalizes(); }
    // sample() and verify() change the logits they are given (the penalties).
    bool penalizes() const {
        return params_.repetition_penalty != 1.0f || params_.presence_penalty != 0.0f ||
               params_.frequency_penalty != 0.0f;
    }

private:
    void apply_penalties(std::span<float> logits, std::span<const int32_t> prompt,
                         std::span<const int32_t> generated) const;
    // The candidates sample() draws from: order_[i] with weight weights_[i] (unnormalized). Returns their sum.
    double distribution(std::span<const float> logits);
    // The same from a row's candidates; false when they do not tell them.
    bool distribution(const RowCandidates& row, double& total);
    // Every token of a row of `vocab` in index order, uncut (top-k, top-p and min-p off): a draw from the whole row,
    // which a row's candidates take from the device.
    bool draws_whole_row(int64_t vocab) const;
    // A candidate drawn by weight, the weights summing to `total`.
    int32_t draw(double total);
    // The stream's next uniform in [0, 1): one candidate_draw took ahead first.
    double next_uniform();
    // The stream's `ahead`-th next uniform, drawn now and kept for next_uniform.
    double peek_uniform(size_t ahead);

    SamplingParams params_;
    std::mt19937_64 rng_;
    std::deque<double> ahead_;     // uniforms drawn ahead of their use (candidate_draw), in stream order
    std::vector<int32_t> order_;   // scratch: candidate token ids
    std::vector<double> weights_;  // scratch: their weights
};

// The log-softmax of `logits` at `token`, and the `top` most likely tokens' (TokenLogprobs).
TokenLogprobs token_logprobs(std::span<const float> logits, int32_t token, int top);
// The same from a row's candidates: `top` at most their count, `token` among them, or their draw's or its excluded.
TokenLogprobs token_logprobs(const RowCandidates& row, int32_t token, int top);

}  // namespace xs
