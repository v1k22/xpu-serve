#include "engine/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>

#include "util/error.h"

namespace xs {
namespace {
uint64_t make_seed(const SamplingParams& p) { return p.seed ? *p.seed : std::random_device{}(); }

int32_t argmax(std::span<const float> logits) {
    return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

// u as the two f32 a device reads it in (graph.h Candidates): hi the value rounded to f32, lo the rest.
std::array<float, 2> as_pair(double u) {
    const auto hi = static_cast<float>(u);
    return {hi, static_cast<float>(u - static_cast<double>(hi))};
}
}  // namespace

Sampler::Sampler(const SamplingParams& params) : params_(params), rng_(make_seed(params)) {}

double Sampler::next_uniform() {
    if (ahead_.empty()) return std::uniform_real_distribution<double>(0.0, 1.0)(rng_);
    const double u = ahead_.front();
    ahead_.pop_front();
    return u;
}

double Sampler::peek_uniform(size_t ahead) {
    while (ahead_.size() <= ahead) ahead_.push_back(std::uniform_real_distribution<double>(0.0, 1.0)(rng_));
    return ahead_[ahead];
}

void Sampler::apply_penalties(std::span<float> logits, std::span<const int32_t> prompt,
                              std::span<const int32_t> generated) const {
    const auto vocab = static_cast<int32_t>(logits.size());
    if (params_.repetition_penalty != 1.0f) {
        auto penalize = [&](int32_t t) {
            if (t < 0 || t >= vocab) return;
            float& l = logits[static_cast<size_t>(t)];
            l = l > 0 ? l / params_.repetition_penalty : l * params_.repetition_penalty;
        };
        std::vector<bool> seen(static_cast<size_t>(vocab), false);
        for (auto list : {prompt, generated}) {
            for (int32_t t : list) {
                if (t >= 0 && t < vocab && !seen[static_cast<size_t>(t)]) {
                    seen[static_cast<size_t>(t)] = true;
                    penalize(t);
                }
            }
        }
    }
    if (params_.presence_penalty != 0.0f || params_.frequency_penalty != 0.0f) {
        std::unordered_map<int32_t, int> counts;
        for (int32_t t : generated) ++counts[t];
        for (const auto& [t, c] : counts) {
            if (t < 0 || t >= vocab) continue;
            logits[static_cast<size_t>(t)] -= params_.presence_penalty + params_.frequency_penalty * static_cast<float>(c);
        }
    }
}

int32_t Sampler::sample(std::span<float> logits, std::span<const int32_t> prompt, std::span<const int32_t> generated) {
    apply_penalties(logits, prompt, generated);
    if (greedy()) return argmax(logits);
    return draw(distribution(logits));
}

int32_t Sampler::verify(std::span<float> logits, std::span<const int32_t> prompt, std::span<const int32_t> generated,
                        int32_t draft) {
    apply_penalties(logits, prompt, generated);
    if (greedy()) return argmax(logits);
    double total = distribution(logits);
    const auto it = std::find(order_.begin(), order_.end(), draft);
    if (it != order_.end()) {
        double& w = weights_[static_cast<size_t>(it - order_.begin())];
        if (next_uniform() * total < w) return draft;
        total -= w;
        w = 0.0;  // the residual max(p - q, 0) of a point-mass draft: p without the draft
    }
    return draw(total);
}

int32_t Sampler::draw(double total) {
    double left = next_uniform() * total;
    size_t last = 0;  // the last candidate with any weight: where rounding in `total` lands
    for (size_t i = 0; i < weights_.size(); ++i) {
        if (weights_[i] <= 0.0) continue;
        if (left < weights_[i]) return order_[i];
        left -= weights_[i];
        last = i;
    }
    return order_[last];
}

double Sampler::distribution(std::span<const float> logits) {
    const size_t vocab = logits.size();
    const size_t k = params_.top_k > 0 ? std::min(vocab, static_cast<size_t>(params_.top_k)) : vocab;
    const auto weight = [&](size_t token, float max_logit) {
        return std::exp((static_cast<double>(logits[token]) - max_logit) / params_.temperature);
    };
    order_.resize(vocab);
    std::iota(order_.begin(), order_.end(), 0);
    double total = 0.0;
    if (k == vocab && params_.top_p >= 1.0f) {
        // No cut by rank: the tokens in vocabulary order (those within min_p of the likeliest), with no sort of a
        // vocabulary of a few hundred thousand.
        const float max_logit = *std::max_element(logits.begin(), logits.end());
        weights_.resize(vocab);
        size_t kept = 0;
        for (size_t t = 0; t < vocab; ++t) {
            const double w = weight(t, max_logit);
            if (w < params_.min_p) continue;  // the likeliest token's weight is 1
            order_[kept] = static_cast<int32_t>(t);
            weights_[kept++] = w;
            total += w;
        }
        order_.resize(kept);
        weights_.resize(kept);
        return total;
    }
    // Candidates sorted by logit (equal logits the lower id first, as a row's candidates come), cut by top-k first (a
    // partial sort), then top-p / min-p on the softmax. Without a top-k the softmax is over the vocabulary, and the
    // sort goes only as far as top-p reaches.
    auto by_logit = [&](int32_t a, int32_t b) {
        const float la = logits[static_cast<size_t>(a)], lb = logits[static_cast<size_t>(b)];
        return la > lb || (la == lb && a < b);
    };
    size_t sorted = k < vocab ? k : std::min<size_t>(vocab, 256);
    std::partial_sort(order_.begin(), order_.begin() + static_cast<std::ptrdiff_t>(sorted), order_.end(), by_logit);
    order_.resize(k);
    const float max_logit = logits[static_cast<size_t>(order_[0])];
    for (size_t i = 0; i < k; ++i) total += weight(static_cast<size_t>(order_[i]), max_logit);
    weights_.clear();
    double kept = 0.0;
    for (size_t i = 0; i < k; ++i) {
        if (i == sorted) {  // top-p reaches past what is sorted: the next candidates, four times as far
            sorted = std::min(k, 4 * sorted);
            std::partial_sort(order_.begin() + static_cast<std::ptrdiff_t>(i),
                              order_.begin() + static_cast<std::ptrdiff_t>(sorted), order_.end(), by_logit);
        }
        const double w = weight(static_cast<size_t>(order_[i]), max_logit);
        if (i > 0 && w < params_.min_p) break;
        weights_.push_back(w);
        kept += w;
        if (params_.top_p < 1.0f && kept / total >= params_.top_p) break;
    }
    order_.resize(weights_.size());
    return kept;
}

bool Sampler::draws_whole_row(int64_t vocab) const {
    const bool top_k = params_.top_k > 0 && params_.top_k < vocab;
    return !greedy() && !top_k && params_.top_p >= 1.0f && params_.min_p <= 0.0f;
}

bool Sampler::distribution(const RowCandidates& row, double& total) {
    const auto vocab = static_cast<size_t>(row.vocab);
    const size_t n = row.values.size();
    XS_CHECK(n >= 1 && row.ids.size() == n && n <= vocab, "a row's candidates: ", n, " of ", vocab);
    const size_t k = params_.top_k > 0 ? std::min(vocab, static_cast<size_t>(params_.top_k)) : vocab;
    const float max_logit = row.values[0];
    const auto weight = [&](size_t i) {
        return std::exp((static_cast<double>(row.values[i]) - max_logit) / params_.temperature);
    };
    total = 0.0;
    order_.clear();
    weights_.clear();
    if (k == vocab && params_.top_p >= 1.0f) {
        // The tokens within min_p of the likeliest, in index order: all among the candidates when the last of them is
        // below min_p (every other token is at most as likely).
        if (params_.min_p <= 0.0f || (n < vocab && weight(n - 1) >= params_.min_p)) return false;
        for (size_t i = 0; i < n; ++i) {
            if (weight(i) >= params_.min_p) order_.push_back(row.ids[i]);
        }
        std::sort(order_.begin(), order_.end());
        for (const int32_t id : order_) {
            const auto at = static_cast<size_t>(std::find(row.ids.begin(), row.ids.end(), id) - row.ids.begin());
            weights_.push_back(weight(at));
            total += weights_.back();
        }
        return true;
    }
    // Sorted candidates cut by top-k, then top-p / min-p: over the first k of them, or the whole row's sum at the
    // temperature when the top-p cut is over the whole row and falls among them.
    if (k > n && k < vocab) return false;
    double all = 0.0;
    if (k <= n) {
        for (size_t i = 0; i < k; ++i) all += weight(i);
    } else {
        if (params_.top_p >= 1.0f || row.sum_drawn <= 0.0) return false;
        all = row.sum_drawn;
    }
    for (size_t i = 0; i < std::min(k, n); ++i) {
        const double w = weight(i);
        if (i > 0 && w < params_.min_p) return true;
        order_.push_back(row.ids[i]);
        weights_.push_back(w);
        total += w;
        if (params_.top_p < 1.0f && total / all >= params_.top_p) return true;
    }
    return k <= n;  // past the candidates without a cut: the rest of the row is not here
}

bool Sampler::determined(const RowCandidates& row, const int32_t* draft) {
    if (penalizes()) return false;
    if (greedy()) return true;
    if (draws_whole_row(row.vocab)) {
        return row.drawn >= 0 && row.sum_drawn > 0.0 && row.excluded == (draft != nullptr ? *draft : -1);
    }
    double total = 0.0;
    return distribution(row, total);
}

int32_t Sampler::sample(const RowCandidates& row) {
    XS_CHECK(determined(row, nullptr), "a row's candidates do not tell its token");
    if (greedy()) return row.ids[0];
    if (draws_whole_row(row.vocab)) {
        next_uniform();  // the one the device drew with
        return row.drawn;
    }
    double total = 0.0;
    distribution(row, total);
    return draw(total);
}

int32_t Sampler::verify(const RowCandidates& row, int32_t draft) {
    XS_CHECK(determined(row, &draft), "a row's candidates do not tell its token");
    if (greedy()) return row.ids[0];
    if (draws_whole_row(row.vocab)) {
        // Every token a candidate: the draft's weight against the row's, else the residual draw the device made with
        // the next uniform.
        const double w = std::exp((static_cast<double>(row.excluded_logit) - row.values[0]) / params_.temperature);
        if (next_uniform() * row.sum_drawn < w) return draft;
        next_uniform();
        return row.drawn;
    }
    double total = 0.0;
    distribution(row, total);
    const auto it = std::find(order_.begin(), order_.end(), draft);
    if (it != order_.end()) {
        double& w = weights_[static_cast<size_t>(it - order_.begin())];
        if (next_uniform() * total < w) return draft;
        total -= w;
        w = 0.0;
    }
    return draw(total);
}

std::array<float, 4> Sampler::candidate_draw(int64_t vocab, size_t ahead, int32_t excluded) {
    if (penalizes() || greedy()) return {-1.0f, 0.0f, 0.0f, -1.0f};
    if (draws_whole_row(vocab)) {
        const std::array<float, 2> u = as_pair(peek_uniform(ahead));
        return {u[0], u[1], params_.temperature, static_cast<float>(excluded)};
    }
    const bool top_k = params_.top_k > 0 && params_.top_k < vocab;
    if (!top_k && params_.top_p < 1.0f) return {-1.0f, 0.0f, params_.temperature, -1.0f};  // the cut's sum
    return {-1.0f, 0.0f, 0.0f, -1.0f};
}

TokenLogprobs token_logprobs(std::span<const float> logits, int32_t token, int top) {
    XS_CHECK(token >= 0 && static_cast<size_t>(token) < logits.size(), "logprobs of token ", token, " of ",
             logits.size());
    const float max_logit = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (const float l : logits) sum += std::exp(static_cast<double>(l) - max_logit);
    const double log_norm = max_logit + std::log(sum);
    const auto logprob = [&](size_t t) { return static_cast<float>(static_cast<double>(logits[t]) - log_norm); };
    TokenLogprobs out;
    out.logprob = logprob(static_cast<size_t>(token));
    // The `top` best by logit (then by id), kept in a heap whose root is the worst of them.
    const auto better = [&](int32_t a, int32_t b) {
        const float la = logits[static_cast<size_t>(a)], lb = logits[static_cast<size_t>(b)];
        return la > lb || (la == lb && a < b);
    };
    const size_t k = std::min(logits.size(), static_cast<size_t>(std::max(top, 0)));
    std::vector<int32_t> best;
    best.reserve(k + 1);
    for (size_t t = 0; t < logits.size() && k > 0; ++t) {
        const auto id = static_cast<int32_t>(t);
        if (best.size() == k && !better(id, best.front())) continue;
        best.push_back(id);
        std::push_heap(best.begin(), best.end(), better);
        if (best.size() > k) {
            std::pop_heap(best.begin(), best.end(), better);
            best.pop_back();
        }
    }
    std::sort(best.begin(), best.end(), better);
    for (const int32_t id : best) out.top.emplace_back(id, logprob(static_cast<size_t>(id)));
    return out;
}

TokenLogprobs token_logprobs(const RowCandidates& row, int32_t token, int top) {
    const auto n = static_cast<int64_t>(row.values.size());
    XS_CHECK(top <= n, "logprobs of the ", top, " most likely tokens from ", n, " candidates");
    const double log_norm = static_cast<double>(row.values[0]) + std::log(row.sum);
    const auto logprob = [&](float l) { return static_cast<float>(static_cast<double>(l) - log_norm); };
    TokenLogprobs out;
    const auto at = std::find(row.ids.begin(), row.ids.end(), token);
    if (at != row.ids.end()) {
        out.logprob = logprob(row.values[static_cast<size_t>(at - row.ids.begin())]);
    } else if (token == row.drawn) {
        out.logprob = logprob(row.drawn_logit);
    } else {
        XS_CHECK(token == row.excluded && token >= 0, "logprobs of token ", token, ", not among the row's candidates");
        out.logprob = logprob(row.excluded_logit);
    }
    for (int64_t i = 0; i < std::max(top, 0); ++i)
        out.top.emplace_back(row.ids[static_cast<size_t>(i)], logprob(row.values[static_cast<size_t>(i)]));
    return out;
}

}  // namespace xs
