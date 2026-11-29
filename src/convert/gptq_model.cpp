#include "convert/gptq_model.h"

#include <algorithm>
#include <numeric>
#include <optional>

#include "quant/linalg.h"
#include "util/error.h"
#include "util/log.h"
#include "util/parallel.h"
#include "util/timer.h"

namespace xs {

namespace {

// The model's weights, with those already rounded in their q4 form.
class OverlayWeights final : public WeightStore {
public:
    OverlayWeights(const WeightStore& base, const std::map<std::string, quant::Quantized>& done)
        : base_(base), done_(done) {}
    const TensorView* find(const std::string& name) const override {
        if (const auto it = done_.find(name); it != done_.end()) {
            return &views_.try_emplace(name, it->second.view()).first->second;
        }
        return base_.find(name);
    }
    std::vector<std::string> names() const override { return base_.names(); }

private:
    const WeightStore& base_;
    const std::map<std::string, quant::Quantized>& done_;
    mutable std::map<std::string, TensorView> views_;
};

// A tap's Hessians: one [K, K], or one an expert, and the rows each saw.
struct Hessians {
    int64_t width = 0;
    int64_t experts = 0;  // 0: dense
    std::vector<float> h;
    std::vector<int64_t> rows;
    // An expert sees a few rows a sample: they wait here until there are enough for a product worth its cost.
    std::vector<std::vector<float>> waiting;

    static constexpr int64_t kFlushRows = 512;

    int64_t count() const { return std::max<int64_t>(experts, 1); }
    float* of(int64_t e) { return h.data() + e * width * width; }
    std::span<const float> span(int64_t e) const {
        return {h.data() + e * width * width, static_cast<size_t>(width * width)};
    }
    // The waiting rows of every expert with at least `min_rows` of them into its Hessian, an expert a thread.
    void flush(int64_t min_rows) {
        parallel_items(experts, [&](int64_t e) {
            std::vector<float>& w = waiting[static_cast<size_t>(e)];
            const auto n = static_cast<int64_t>(w.size()) / width;
            if (n == 0 || n < min_rows) return;
            linalg::syrk_upper_add(w.data(), n, width, width, of(e));
            rows[static_cast<size_t>(e)] += n;
            w.clear();
        });
    }
};

// The layer a weight belongs to, by the checkpoint's naming: its name up to the first number in it
// ("model.layers.17.mlp.down_proj.weight" -> "model.layers.17"), or the whole name ("lm_head.weight").
std::string layer_of(const std::string& name) {
    size_t at = 0;
    while (at < name.size()) {
        const size_t dot = name.find('.', at);
        const size_t end = dot == std::string::npos ? name.size() : dot;
        if (end > at && std::all_of(name.begin() + static_cast<int64_t>(at), name.begin() + static_cast<int64_t>(end),
                                    [](char c) { return c >= '0' && c <= '9'; })) {
            return name.substr(0, end);
        }
        at = end + 1;
    }
    return name;
}

int64_t hessian_bytes(const CalibrationTap& t) {
    return std::max<int64_t>(t.num_experts, 1) * t.width * t.width * static_cast<int64_t>(sizeof(float));
}

// GPTQ's objective over round to nearest's, on a sample of the weight's rows.
double sampled_objective(const TensorView& w, const quant::Quantized& q, std::span<const float> h, int64_t group) {
    const int64_t rows = q.rows, cols = q.cols;
    const int64_t n = std::min<int64_t>(rows, 16);
    std::vector<float> picked(static_cast<size_t>(n * cols));
    std::vector<int64_t> at(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        at[static_cast<size_t>(i)] = i * rows / n;
        quant::read_rows(w, at[static_cast<size_t>(i)], 1, picked.data() + i * cols);
    }
    const TensorView pv{DType::F32, {n, cols}, picked.data(), {}};
    const double rtn = quant::weighted_error(pv, quant::quantize(pv, DType::Q4, group), 0, n, h);
    double gptq = 0;
    for (int64_t i = 0; i < n; ++i)
        gptq += quant::weighted_error(w, q, at[static_cast<size_t>(i)], 1, h);
    return rtn > 0 ? gptq / rtn : 1.0;
}

}  // namespace

std::map<std::string, quant::Quantized> gptq_model(const Model& model, const std::set<std::string>& names,
                                                   std::span<const int32_t> tokens, const GptqModelOptions& o,
                                                   GptqModelReport* report) {
    Timer timer;
    const graph::Graph& g = calibration_graph(model);
    const std::vector<CalibrationTap> taps = find_taps(g, names);
    std::map<std::string, std::vector<size_t>> taps_of;  // weight -> the taps it reads
    for (size_t t = 0; t < taps.size(); ++t) {
        for (const std::string& w : taps[t].weights)
            taps_of[w].push_back(t);
    }
    for (const auto& [w, list] : taps_of) {
        XS_CHECK(list.size() == 1 || taps[list[0]].num_experts == 0, "gptq: the expert bank '", w,
                 "' is read at several inputs");
    }
    // Passes: a layer each (GPTQ's order: a layer's inputs measured with every layer before it quantized), the
    // consecutive taps whose weights are of one layer, at most pass_bytes of Hessians (one tap at least).
    std::vector<std::pair<size_t, size_t>> passes;
    for (size_t t = 0; t < taps.size();) {
        size_t end = t;
        int64_t bytes = 0;
        const std::string layer = layer_of(taps[t].weights.front());
        while (end < taps.size() && (end == t || (bytes + hessian_bytes(taps[end]) <= o.pass_bytes &&
                                                  layer_of(taps[end].weights.front()) == layer))) {
            bytes += hessian_bytes(taps[end++]);
        }
        passes.emplace_back(t, end);
        t = end;
    }
    const std::vector<std::vector<int32_t>> samples = calibration_samples(tokens, o.calibration);
    int64_t sample_tokens = 0;
    for (const auto& s : samples)
        sample_tokens += static_cast<int64_t>(s.size());
    log::info("gptq: ", taps_of.size(), " weights at ", taps.size(), " matmul inputs, in ", passes.size(), " passes; ",
              sample_tokens, " calibration tokens in ", samples.size(), " samples");

    std::vector<std::vector<CalibrationTap>> staged_taps;
    for (const auto& [first, end] : passes)
        staged_taps.emplace_back(taps.begin() + first, taps.begin() + end);
    StagedCalibration staged(model, g, std::move(staged_taps), samples, o.calibration);
    std::map<std::string, quant::Quantized> done;
    std::map<std::string, std::pair<std::vector<float>, size_t>> partial;  // a weight read at several inputs
    std::map<std::string, int64_t> partial_rows;
    double objective = 0;
    int64_t measured = 0;
    // A dense weight: GPTQ with the factor its input's weights share, or with AWQ's column scales first (the weight
    // times them rounded under the Hessian scaled by their inverse on both sides, a factor of its own).
    const auto round_dense = [&](const std::string& name, std::span<const float> h, int64_t rows,
                                 const quant::GptqFactor* shared) {
        const TensorView& w = model.weights().get(name);
        quant::Quantized q = quant::allocate_q4(w.shape, o.group);
        Timer t1;
        if (o.awq) {
            const int64_t k = w.shape.back(), n = q.rows;
            std::vector<double> ms(static_cast<size_t>(k));
            for (int64_t c = 0; c < k; ++c)
                ms[static_cast<size_t>(c)] =
                    h[static_cast<size_t>(c * k + c)] / static_cast<double>(std::max<int64_t>(rows, 1));
            const std::vector<float> s = quant::awq_scales(w, o.group, ms, nullptr);
            std::vector<float> scaled(static_cast<size_t>(n * k)), hs(h.size());
            parallel_ranges(n, [&](int64_t a, int64_t b) {
                quant::read_rows(w, a, b - a, scaled.data() + a * k);
                for (int64_t r = a; r < b; ++r) {
                    for (int64_t c = 0; c < k; ++c)
                        scaled[static_cast<size_t>(r * k + c)] *= s[static_cast<size_t>(c)];
                }
            });
            parallel_ranges(k, [&](int64_t a, int64_t b) {
                for (int64_t i = a; i < b; ++i) {
                    for (int64_t j = 0; j < k; ++j) {
                        hs[static_cast<size_t>(i * k + j)] =
                            h[static_cast<size_t>(i * k + j)] / (s[static_cast<size_t>(i)] * s[static_cast<size_t>(j)]);
                    }
                }
            });
            const TensorView sv{DType::F32, {n, k}, scaled.data(), {}};
            quant::gptq_rows(sv, 0, n, quant::gptq_factor(hs, k, o.gptq), o.gptq, q);
            q.input_scales.resize(s.size());
            for (size_t c = 0; c < s.size(); ++c)
                q.input_scales[c] = 1.0f / s[c];
        } else {
            std::optional<quant::GptqFactor> own;
            if (shared == nullptr) own = quant::gptq_factor(h, w.shape.back(), o.gptq);
            quant::gptq_rows(w, 0, q.rows, shared != nullptr ? *shared : *own, o.gptq, q);
        }
        const double rounding_ms = t1.elapsed_ms();
        objective += sampled_objective(w, q, h, o.group);
        log::debug("gptq: '", name, "' rounded in ", rounding_ms, " ms, its objective measured in ",
                   t1.elapsed_ms() - rounding_ms, " ms");
        ++measured;
        done.emplace(name, std::move(q));
    };

    for (size_t p = 0; p < passes.size(); ++p) {
        Timer pass_timer;
        const auto [first, end] = passes[p];
        const std::span<const CalibrationTap> mine(taps.data() + first, end - first);
        std::vector<Hessians> stats(mine.size());
        for (size_t i = 0; i < mine.size(); ++i) {
            stats[i].width = mine[i].width;
            stats[i].experts = mine[i].num_experts;
            stats[i].h.assign(static_cast<size_t>(stats[i].count() * mine[i].width * mine[i].width), 0.0f);
            stats[i].rows.assign(static_cast<size_t>(stats[i].count()), 0);
            stats[i].waiting.assign(static_cast<size_t>(mine[i].num_experts), {});
        }
        const OverlayWeights store(model.weights(), done);
        staged.run(p, store, [&](size_t tap, const float* x, int64_t rows, const int32_t* experts) {
            Hessians& s = stats[tap];
            const int64_t k = s.width;
            if (s.experts == 0) {
                linalg::syrk_upper_add(x, rows, k, k, s.of(0));
                s.rows[0] += rows;
                return;
            }
            for (int64_t r = 0; r < rows; ++r) {
                XS_CHECK(experts[r] >= 0 && experts[r] < s.experts, "gptq: expert index ", experts[r]);
                auto& w = s.waiting[static_cast<size_t>(experts[r])];
                w.insert(w.end(), x + r * k, x + (r + 1) * k);
            }
            s.flush(Hessians::kFlushRows);
        });
        for (Hessians& s : stats) {
            if (s.experts > 0) s.flush(0);
        }
        const double calibrate_s = pass_timer.elapsed_ms() / 1000.0;
        int64_t rounded = 0;
        for (size_t i = 0; i < mine.size(); ++i) {
            Hessians& s = stats[i];
            for (int64_t e = 0; e < s.count(); ++e)
                linalg::mirror_upper(s.of(e), s.width);
            const CalibrationTap& tap = mine[i];
            if (s.experts > 0) {
                // Each expert with the bank's mean input statistics, worth expert_prior_rows rows, added.
                const int64_t kk = s.width * s.width;
                std::vector<float> mean(static_cast<size_t>(kk), 0.0f);
                const int64_t all = std::accumulate(s.rows.begin(), s.rows.end(), int64_t{0});
                for (int64_t e = 0; e < s.experts; ++e) {
                    for (int64_t j = 0; j < kk; ++j)
                        mean[static_cast<size_t>(j)] += s.of(e)[j];
                }
                for (float& v : mean)
                    v /= static_cast<float>(std::max<int64_t>(all, 1));
                std::vector<quant::Quantized> banks;
                std::vector<const TensorView*> views;
                for (const std::string& name : tap.weights) {
                    views.push_back(&model.weights().get(name));
                    XS_CHECK(views.back()->shape.size() == 3 && views.back()->shape[0] == s.experts, "gptq: '", name,
                             "' is not a bank of ", s.experts, " experts");
                    banks.push_back(quant::allocate_q4(views.back()->shape, o.group));
                }
                // An expert a thread: its factorization and rows run on that thread alone (parallel.h).
                parallel_items(s.experts, [&](int64_t e) {
                    std::vector<float> h(static_cast<size_t>(kk));
                    const float* he = s.of(e);
                    const auto prior = static_cast<float>(o.expert_prior_rows);
                    for (int64_t j = 0; j < kk; ++j)
                        h[static_cast<size_t>(j)] = he[j] + prior * mean[static_cast<size_t>(j)];
                    const quant::GptqFactor f = quant::gptq_factor(h, s.width, o.gptq);
                    for (size_t b = 0; b < banks.size(); ++b) {
                        const int64_t n = views[b]->shape[1];
                        quant::gptq_rows(*views[b], e * n, n, f, o.gptq, banks[b]);
                    }
                });
                for (size_t b = 0; b < banks.size(); ++b)
                    done.emplace(tap.weights[b], std::move(banks[b]));
                rounded += static_cast<int64_t>(banks.size());
                continue;
            }
            std::optional<quant::GptqFactor> factor;  // shared by the weights read at this input alone
            for (const std::string& name : tap.weights) {
                const std::vector<size_t>& list = taps_of.at(name);
                if (list.size() == 1) {
                    if (!factor && !o.awq) {
                        Timer t2;
                        factor = quant::gptq_factor(s.span(0), s.width, o.gptq);
                        log::debug("gptq: factor of ", s.width, " columns ", t2.elapsed_ms(), " ms");
                    }
                    round_dense(name, s.span(0), s.rows[0], o.awq ? nullptr : &*factor);
                    ++rounded;
                    continue;
                }
                auto& [sum, seen] = partial[name];
                if (sum.empty()) sum.assign(s.h.size(), 0.0f);
                for (size_t j = 0; j < sum.size(); ++j)
                    sum[j] += s.h[j];
                partial_rows[name] += s.rows[0];
                if (++seen == list.size()) {
                    round_dense(name, sum, partial_rows[name], nullptr);
                    partial.erase(name);
                    ++rounded;
                }
            }
        }
        log::info("gptq: pass ", p + 1, " of ", passes.size(), ": ", mine.size(), " inputs, ", rounded,
                  " weights; calibration ", calibrate_s, " s, rounding ",
                  pass_timer.elapsed_ms() / 1000.0 - calibrate_s, " s");
    }
    XS_CHECK(partial.empty(), "gptq: '", partial.empty() ? "" : partial.begin()->first, "' never saw all its inputs");
    if (report != nullptr) {
        report->weights = static_cast<int64_t>(done.size());
        report->passes = static_cast<int64_t>(passes.size());
        report->objective = measured > 0 ? objective / static_cast<double>(measured) : 0.0;
        report->seconds = timer.elapsed_ms() / 1000.0;
    }
    return done;
}

}  // namespace xs
