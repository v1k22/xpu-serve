#include "convert/calibrate.h"

#include <algorithm>
#include <future>
#include <tuple>

#include "backend/backend.h"
#include "util/error.h"
#include "util/log.h"

namespace xs {

namespace {

using graph::OpKind;

std::vector<int32_t> as_i32(const HostTensor& t) {
    std::vector<int32_t> out(static_cast<size_t>(t.numel()));
    if (t.dtype() == DType::I32) {
        std::copy(t.data<int32_t>(), t.data<int32_t>() + t.numel(), out.begin());
    } else {
        XS_CHECK(t.dtype() == DType::I64, "calibration: expert indices of dtype ", dtype_name(t.dtype()));
        for (int64_t i = 0; i < t.numel(); ++i)
            out[static_cast<size_t>(i)] = static_cast<int32_t>(t.data<int64_t>()[i]);
    }
    return out;
}

}  // namespace

std::vector<std::vector<int32_t>> calibration_samples(std::span<const int32_t> tokens,
                                                      const CalibrationOptions& options) {
    XS_CHECK(!tokens.empty(), "calibration: no tokens");
    XS_CHECK(options.sample_tokens > 0, "calibration: samples of ", options.sample_tokens, " tokens");
    const auto own = static_cast<int64_t>(options.prefix.size());
    XS_CHECK(options.sample_tokens > own, "calibration: samples of ", options.sample_tokens,
             " tokens leave no room after a prefix of ", own);
    const int64_t per = options.sample_tokens - own;
    const int64_t total = std::min<int64_t>(static_cast<int64_t>(tokens.size()), options.max_tokens);
    std::vector<std::vector<int32_t>> samples;
    for (int64_t start = 0; start < total; start += per) {
        const int64_t count = std::min(per, total - start);
        std::vector<int32_t> sample = options.prefix;
        sample.insert(sample.end(), tokens.begin() + start, tokens.begin() + start + count);
        samples.push_back(std::move(sample));
    }
    return samples;
}

std::vector<CalibrationTap> find_taps(const graph::Graph& g, const std::set<std::string>& weights) {
    std::vector<CalibrationTap> taps;
    // A value read by dense matmuls and by expert banks (a shared expert beside routed ones) is two taps: the banks
    // see it a routed row at a time.
    std::map<std::tuple<int32_t, int32_t, int32_t, int32_t>, size_t> by_value;
    const auto& nodes = g.nodes();
    for (size_t i = 0; i < nodes.size(); ++i) {
        const graph::Node& n = nodes[i];
        const bool expert = n.kind == OpKind::ExpertMatMul;
        if ((n.kind != OpKind::MatMul && !expert) || g.node(n.inputs[1]).kind != OpKind::Weight) continue;
        const std::string& w = std::get<graph::WeightAttrs>(g.node(n.inputs[1]).attrs).name;
        if (weights.count(w) == 0) continue;
        const auto key = std::make_tuple(n.inputs[0].node, n.inputs[0].index, expert ? n.inputs[2].node : -1,
                                         expert ? n.inputs[2].index : -1);
        auto it = by_value.find(key);
        if (it == by_value.end()) {
            CalibrationTap t;
            t.x = n.inputs[0];
            t.width = g.type(n.inputs[0]).shape.back();
            t.first_reader = static_cast<int32_t>(i);
            if (expert) {
                t.experts = n.inputs[2];
                t.num_experts = g.type(n.inputs[1]).shape[0];
            }
            it = by_value.emplace(key, taps.size()).first;
            taps.push_back(std::move(t));
        }
        CalibrationTap& t = taps[it->second];
        XS_CHECK(!expert || t.num_experts == g.type(n.inputs[1]).shape[0], "calibration: the input of node ", i, " (",
                 n.label, ") is read by banks of different expert counts");
        if (std::find(t.weights.begin(), t.weights.end(), w) == t.weights.end()) t.weights.push_back(w);
    }
    return taps;
}

void run_taps(const Model& model, const graph::Graph& g, const WeightStore& store, std::span<const CalibrationTap> taps,
              std::span<const std::vector<int32_t>> samples, const CalibrationOptions& options, const TapSink& sink) {
    if (taps.empty() || samples.empty()) return;
    StagedCalibration one(model, g, {std::vector<CalibrationTap>(taps.begin(), taps.end())},
                          std::vector<std::vector<int32_t>>(samples.begin(), samples.end()), options);
    one.run(0, store, sink);
}

namespace {

bool leaf_node(const graph::Graph& g, int32_t n) {
    const OpKind k = g.nodes()[static_cast<size_t>(n)].kind;
    return k == OpKind::Input || k == OpKind::Weight || k == OpKind::Constant;
}

// Marks in `mark` every node `values` read, directly or not (themselves included).
void mark_ancestors(const graph::Graph& g, const std::vector<graph::Value>& values, std::vector<char>& mark) {
    std::vector<int32_t> open;
    for (const graph::Value v : values)
        open.push_back(v.node);
    while (!open.empty()) {
        const int32_t n = open.back();
        open.pop_back();
        if (mark[static_cast<size_t>(n)]) continue;
        mark[static_cast<size_t>(n)] = 1;
        for (const graph::Value& in : g.nodes()[static_cast<size_t>(n)].inputs)
            open.push_back(in.node);
    }
}

std::vector<graph::Value> tap_values(std::span<const CalibrationTap> taps) {
    std::vector<graph::Value> out;
    for (const CalibrationTap& t : taps) {
        out.push_back(t.x);
        if (t.num_experts > 0) out.push_back(t.experts);
    }
    return out;
}

}  // namespace

StagedCalibration::StagedCalibration(const Model& model, const graph::Graph& g,
                                     std::vector<std::vector<CalibrationTap>> passes,
                                     std::vector<std::vector<int32_t>> samples, CalibrationOptions options)
    : model_(model), g_(g), passes_(std::move(passes)), samples_(std::move(samples)), options_(std::move(options)) {
    const size_t n = g.nodes().size(), count = passes_.size();
    std::vector<std::vector<char>> ancestors(count, std::vector<char>(n, 0));
    for (size_t p = 0; p < count; ++p)
        mark_ancestors(g, tap_values(passes_[p]), ancestors[p]);
    later_.assign(count, std::vector<char>(n, 0));
    for (size_t p = count - 1; p-- > 0;) {
        for (size_t i = 0; i < n; ++i)
            later_[p][i] = later_[p + 1][i] || ancestors[p + 1][i];
    }
    // start_[p]: the first computed node of pass p's ancestry that no earlier pass's has.
    std::vector<char> past(n, 0);
    start_.assign(count, 0);
    for (size_t p = 0; p < count; ++p) {
        int32_t s = static_cast<int32_t>(n);
        for (size_t i = 0; i < n; ++i) {
            if (ancestors[p][i] && !past[i] && !leaf_node(g, static_cast<int32_t>(i))) {
                s = static_cast<int32_t>(i);
                break;
            }
        }
        start_[p] = std::max(s == static_cast<int32_t>(n) ? 0 : s, p == 0 ? 0 : start_[p - 1]);
        for (size_t i = 0; i < n; ++i)
            past[i] = past[i] || ancestors[p][i];
    }
    // handed_[p]: values of pass p's nodes before start_[p] that a node of a later pass at or after it reads. A
    // value whose shape follows the cache (kL) is not handed on: the next pass starts where this one did instead.
    handed_.assign(count, {});
    for (size_t p = 0; p + 1 < count; ++p) {
        const int32_t from = p == 0 ? 0 : start_[p - 1];
        std::set<std::pair<int32_t, int32_t>> values;
        bool follows_cache = false;
        for (size_t m = static_cast<size_t>(start_[p]); m < n; ++m) {
            if (!later_[p][m]) continue;
            for (const graph::Value& in : g.nodes()[m].inputs) {
                if (in.node < from || in.node >= start_[p] || leaf_node(g, in.node)) continue;
                const Dims& shape = g.type(in).shape;
                follows_cache = follows_cache || std::find(shape.begin(), shape.end(), graph::kL) != shape.end();
                values.emplace(in.node, in.index);
            }
        }
        if (follows_cache) {
            start_[p] = from;
            continue;
        }
        for (const auto& [node, index] : values)
            handed_[p].push_back(graph::Value{node, index});
    }
    kept_.assign(samples_.size(), {});
}

StagedCalibration::~StagedCalibration() = default;

void StagedCalibration::run(size_t p, const WeightStore& store, const TapSink& sink) {
    XS_CHECK(p == next_ && p < passes_.size(), "calibration: pass ", p, " out of order");
    ++next_;
    const std::span<const CalibrationTap> taps = passes_[p];
    std::vector<graph::GraphOutput> outputs;
    for (size_t i = 0; i < taps.size(); ++i) {
        outputs.push_back({str_cat("calib.x.", i), taps[i].x});
        if (taps[i].num_experts > 0) outputs.push_back({str_cat("calib.e.", i), taps[i].experts});
    }
    for (const graph::Value v : handed_[p])
        outputs.push_back({graph::Graph::cut_input(v), v});
    const int32_t from = start(p);
    const graph::Graph cut = g_.extracted(outputs, &store, from);
    int64_t longest = 0;
    for (const auto& s : samples_)
        longest = std::max(longest, static_cast<int64_t>(s.size()));
    const std::string backend_name = options_.backend.empty() ? available_backends().front() : options_.backend;
    SessionOptions so;
    so.device = options_.device;
    so.precision = backend_name == "cpu-ref" ? DType::F32 : DType::F16;
    so.max_context = longest;
    so.max_step_tokens = {longest};
    if (backend_ == nullptr) backend_ = make_backend(backend_name);
    const auto session = backend_->compile(cut, store, so);
    std::set<std::string> wanted;
    for (const graph::Value v : cut.inputs())
        wanted.insert(std::get<graph::InputAttrs>(cut.node(v).attrs).name);
    // The values a later pass reads (from start_[p] on): the others are dropped once this pass has run.
    std::set<std::pair<int32_t, int32_t>> still;
    for (size_t m = static_cast<size_t>(start_[p]); m < g_.nodes().size(); ++m) {
        if (!later_[p][m]) continue;
        for (const graph::Value& in : g_.nodes()[m].inputs)
            still.emplace(in.node, in.index);
    }
    std::vector<float> rows;
    // Sample s + 1 runs on the device (a thread of its own) while the taps of sample s go to the sink here.
    const auto run_sample = [&](size_t s) {
        session->reset();
        TensorMap inputs, out;
        model_.prepare_inputs(samples_[s], 0, {}, inputs);
        std::erase_if(inputs, [&](const auto& kv) { return wanted.count(kv.first) == 0; });
        for (const auto& [key, value] : kept_[s]) {
            const std::string name = graph::Graph::cut_input(graph::Value{key.first, key.second});
            if (wanted.count(name) != 0) inputs[name] = value;
        }
        XS_CHECK(inputs.size() == wanted.size(), "calibration: pass ", p, " needs a value no earlier pass kept");
        session->run(inputs, out);
        for (const graph::Value v : handed_[p])
            kept_[s][{v.node, v.index}] = std::move(out.at(graph::Graph::cut_input(v)));
        std::erase_if(kept_[s], [&](const auto& kv) { return still.count(kv.first) == 0; });
        return out;
    };
    std::future<TensorMap> next = std::async(std::launch::async, run_sample, size_t{0});
    for (size_t s = 0; s < samples_.size(); ++s) {
        const TensorMap out = next.get();
        if (s + 1 < samples_.size()) next = std::async(std::launch::async, run_sample, s + 1);
        for (size_t i = 0; i < taps.size(); ++i) {
            const HostTensor& x = out.at(str_cat("calib.x.", i));
            const int64_t width = taps[i].width;
            if (taps[i].num_experts == 0) {
                sink(i, x.data<float>(), x.numel() / width, nullptr);
                continue;
            }
            const std::vector<int32_t> idx = as_i32(out.at(str_cat("calib.e.", i)));
            const auto n = static_cast<int64_t>(idx.size());
            const int64_t slots = n / x.shape()[0];
            const bool per_slot = x.rank() == 3;
            rows.resize(static_cast<size_t>(n * width));
            for (int64_t r = 0; r < n; ++r) {
                const float* row = x.data<float>() + (per_slot ? r : r / slots) * width;
                std::copy(row, row + width, rows.begin() + r * width);
            }
            sink(i, rows.data(), n, idx.data());
        }
    }
}

const graph::Graph& calibration_graph(const Model& model) {
    return model.batch_graph() != nullptr ? *model.batch_graph() : model.graph();
}

std::map<std::string, std::vector<double>> input_channel_mean_squares(const Model& model,
                                                                      const std::vector<int32_t>& tokens,
                                                                      const std::set<std::string>& weights,
                                                                      const CalibrationOptions& o) {
    std::vector<CalibrationTap> taps = find_taps(calibration_graph(model), weights);
    std::erase_if(taps, [](const CalibrationTap& t) { return t.num_experts > 0; });  // AWQ scales dense matmuls
    const auto samples = calibration_samples(tokens, o);
    std::vector<std::vector<double>> sums(taps.size());
    std::vector<int64_t> rows(taps.size(), 0);
    run_taps(model, calibration_graph(model), model.weights(), taps, samples, o,
             [&](size_t tap, const float* x, int64_t n, const int32_t*) {
                 const int64_t width = taps[tap].width;
                 std::vector<double>& s = sums[tap];
                 s.resize(static_cast<size_t>(width), 0.0);
                 for (int64_t r = 0; r < n; ++r) {
                     for (int64_t c = 0; c < width; ++c) {
                         const double v = x[r * width + c];
                         s[static_cast<size_t>(c)] += v * v;
                     }
                 }
                 rows[tap] += n;
             });
    int64_t total = 0;
    for (const auto& s : samples)
        total += static_cast<int64_t>(s.size());
    log::info("calibration: ", total, " tokens, ", taps.size(), " matmul inputs");
    std::map<std::string, std::vector<double>> out;
    for (size_t i = 0; i < taps.size(); ++i) {
        std::vector<double> m = sums[i];
        for (double& v : m)
            v /= static_cast<double>(std::max<int64_t>(1, rows[i]));
        for (const std::string& w : taps[i].weights)
            out[w] = m;
    }
    return out;
}

}  // namespace xs
