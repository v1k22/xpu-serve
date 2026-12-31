#include "models/mobius/mobius.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <set>

#include "io/joined_weights.h"
#include "models/config_util.h"
#include "models/mobius/mobius_prompt.h"
#include "models/qwen3_5/qwen3_5_decoder.h"

namespace xs::mobius {
namespace {

using graph::Graph;
using graph::Value;
using nlohmann::json;
using qwen3_5::Decoder;

constexpr const char* kReadout = "mobius.readout";

struct Config {
    std::vector<std::string> codes;
    size_t most_listed = 0;
    std::vector<std::pair<int64_t, int64_t>> blocks;  // [first, last), in layer order
    std::array<double, 4> choice{};
    double noul = 1, score = 1;

    double temperature(const DecisionQuestion& q) const {
        if (q.type == QuestionType::Noul) return noul;
        if (q.type == QuestionType::Score) return score;
        const size_t n = q.options.size();
        return choice[n <= 2 ? 0 : n <= 4 ? 1 : n <= 9 ? 2 : 3];
    }
};

Config parse_config(const json& j, int64_t layers) {
    const std::string where = "mobius: decision_config.json";
    const auto expect = [&](const char* key, const char* value) {
        const std::string actual = cfg::get_string(j, key, where);
        XS_CHECK(actual == value, where, ": unsupported ", key, " '", actual, "'");
    };
    expect("format_id", "d4-code-readout-v1");
    expect("layout", "mobius-qwen/1");
    expect("base_family", "qwen3_5");
    expect("mode", "prefix_bidir");
    expect("header", "light");
    expect("readout_dtype", "float32");
    XS_CHECK(!j.contains("final_logit_softcap") || j.at("final_logit_softcap").is_null(), where,
             ": final_logit_softcap is not supported");
    if (j.contains("logit_transform")) {
        const auto& transform = j.at("logit_transform");
        XS_CHECK(cfg::get_float(transform, "multiplier", where + " logit_transform") == 1 &&
                     (!transform.contains("softcap") || transform.at("softcap").is_null()),
                 where, ": unsupported logit_transform");
    }

    Config c;
    const int64_t count = cfg::get_int(j, "max_options", where);
    XS_CHECK(count >= 2 && count <= 255 && j.contains("codes") && j.at("codes").is_array() &&
                 j.at("codes").size() == static_cast<size_t>(count),
             where, ": expected max_options codes (2 to 255)");
    std::set<std::string> seen;
    for (const auto& code : j.at("codes")) {
        XS_CHECK(code.is_string() && code != "" && seen.insert(code.get<std::string>()).second, where,
                 ": invalid or repeated answer code ", code.dump());
        c.codes.push_back(code.get<std::string>());
    }
    XS_CHECK(j.contains("question_list"), where, ": missing question_list");
    const auto& list = j.at("question_list");
    const int64_t most = cfg::get_int(list, "most", where + " question_list");
    XS_CHECK(most >= 0 && cfg::get_string(list, "beyond", where + " question_list") == "none", where,
             ": unsupported question_list");
    c.most_listed = static_cast<size_t>(most);

    XS_CHECK(j.contains("recurrence"), where, ": missing recurrence");
    const auto& loop = j.at("recurrence");
    XS_CHECK(cfg::get_string(loop, "scope", where + " recurrence") == "all", where, ": unsupported recurrence scope");
    XS_CHECK(loop.contains("steps") && loop.at("steps") == json::array({0.5, 0.5}), where,
             ": expected two half steps in recurrence.steps");
    XS_CHECK(loop.contains("blocks") && loop.at("blocks").is_array() && !loop.at("blocks").empty(), where,
             ": missing recurrence.blocks");
    int64_t end = 0;
    for (const auto& block : loop.at("blocks")) {
        XS_CHECK(block.is_array() && block.size() == 2 && block[0].is_number_integer() && block[1].is_number_integer(),
                 where, ": expected [first, last] in recurrence.blocks");
        const int64_t first = block[0].get<int64_t>(), last = block[1].get<int64_t>();
        XS_CHECK(first >= end && first < last && last <= layers, where, ": invalid recurrence block ", block.dump());
        c.blocks.emplace_back(first, last);
        end = last;
    }
    XS_CHECK(j.contains("temperature") && j.at("temperature").contains("choice"), where,
             ": missing temperature.choice");
    const auto& t = j.at("temperature");
    const auto read = [&](const json& obj, const char* key) {
        const double v = cfg::get_float(obj, key, where + " temperature");
        XS_CHECK(std::isfinite(v) && v > 0, where, ": invalid temperature for ", key);
        return v;
    };
    c.noul = read(t, "noul");
    c.score = read(t, "score");
    const auto& choice = t.at("choice");
    c.choice = {read(choice, "2"), read(choice, "3-4"), read(choice, "5-9"), read(choice, "10+")};
    return c;
}

// Each visit to a recurrent block has its own cache, convolution and delta state but uses the same weights.
// The two half steps interpolate the block's input and output, not the output of each layer in it.
void build(Graph& g, const Decoder& decoder, const Config& config) {
    const auto in = decoder.inputs(g);
    const auto rope = decoder.rope(g);
    Value h = decoder.embed(g, in);
    const auto run = [&](int64_t first, int64_t last, bool second) {
        for (int64_t i = first; i < last; ++i) {
            const std::string name = str_cat("layers.", i);
            h = decoder.layer(g, decoder.prefix() + name + ".", second ? name + ".pass1" : name,
                              decoder.config().layer_kinds[static_cast<size_t>(i)], h, in.pos, rope,
                              Decoder::Attention::Prefix);
        }
    };
    int64_t at = 0;
    for (const auto& [first, last] : config.blocks) {
        run(at, first, false);
        for (bool second : {false, true}) {
            const Value before = h;
            run(first, last, second);
            h = g.scale(g.add(before, h), 0.5f);
        }
        at = last;
    }
    run(at, decoder.config().num_layers, false);
    g.output("hidden", decoder.final_norm(g, g.slice(h, 0, -1)));
    g.validate();
}

class MobiusModel;

class MobiusRun final : public DecisionRun {
public:
    MobiusRun(const MobiusModel& model, const DecisionRequest& request, std::vector<std::vector<int32_t>> sequences)
        : model_(model), request_(request), sequences_(std::move(sequences)) {}

    std::optional<Step> next(TensorMap& outputs) override;
    std::vector<std::vector<double>> probabilities() const override { return probabilities_; }
    const std::vector<std::vector<int32_t>>& sequences() const override { return sequences_; }

private:
    const MobiusModel& model_;
    const DecisionRequest& request_;
    std::vector<std::vector<int32_t>> sequences_;  // the state, then a stretch per question
    std::vector<std::vector<double>> probabilities_;
    size_t next_ = 0;
};

class MobiusModel final : public DecisionModel {
public:
    MobiusModel(qwen3_5::Config text, Config config, std::string id, std::unique_ptr<WeightStore> weights)
        : text_(std::move(text)), config_(std::move(config)), weights_(std::move(weights)), decoder_(text_, *weights_) {
        spec_.id = std::move(id);
        spec_.arch = "mobius";
        spec_.chat_template = false;
        spec_.max_tokens = std::min(text_.max_position, kPositions);
        const TensorView& head = weights_->get(kReadout);
        XS_CHECK(head.dtype == DType::F32 &&
                     head.shape == (Dims{static_cast<int64_t>(config_.codes.size()), text_.hidden_size}),
                 "mobius: expected float32 readout [", config_.codes.size(), ", ", text_.hidden_size, "], got ",
                 dtype_name(head.dtype), dims_to_string(head.shape));
        readout_ = static_cast<const float*>(head.data);
        build(graph_, decoder_, config_);
    }

    const DecisionSpec& spec() const override { return spec_; }
    const WeightStore& weights() const override { return *weights_; }
    std::vector<const Graph*> programs() const override { return {&graph_}; }
    const Decoder& decoder() const { return decoder_; }
    std::unique_ptr<DecisionRun> start(const DecisionRequest& request, const PromptTools& tools,
                                       const DecisionLimits& limits) const override {
        return std::make_unique<MobiusRun>(
            *this, request,
            plan(request, tools, config_.codes, config_.most_listed, std::min(spec_.max_tokens, limits.max_tokens)));
    }

    // Keep the checkpoint's readout in f32 even when the decoder runs in f16. Only the options in this question
    // participate in its softmax; the row for a code is its index in the code list, not its vocabulary id.
    std::vector<double> answer(const DecisionQuestion& q, const HostTensor& hidden) const {
        const int64_t width = text_.hidden_size;
        XS_CHECK(hidden.dtype() == DType::F32 && hidden.shape() == (Dims{1, width}), "mobius: expected hidden [1, ",
                 width, "]");
        const float* x = hidden.data<float>();
        const double temperature = config_.temperature(q);
        std::vector<double> p(q.options.size());
        for (size_t i = 0; i < p.size(); ++i)
            p[i] = std::inner_product(x, x + width, readout_ + i * static_cast<size_t>(width), 0.0) / temperature;
        const double top = *std::max_element(p.begin(), p.end());
        double total = 0;
        for (double& v : p)
            total += (v = std::exp(v - top));
        for (double& v : p)
            v /= total;
        if (q.type == QuestionType::Noul) std::swap(p[0], p[1]);  // codes: false, true; System One: true, false
        return p;
    }

private:
    qwen3_5::Config text_;
    Config config_;
    DecisionSpec spec_;
    std::unique_ptr<WeightStore> weights_;
    Decoder decoder_;
    const float* readout_ = nullptr;
    Graph graph_;
};

std::optional<DecisionRun::Step> MobiusRun::next(TensorMap& outputs) {
    if (next_ > 1) probabilities_.push_back(model_.answer(request_.questions[next_ - 2], outputs.at("hidden")));
    if (next_ == sequences_.size()) return std::nullopt;
    // Undo the previous question as a whole, including its recurrent state. No question sees another's tokens.
    Step step;
    step.keep = next_ == 0 ? 0 : static_cast<int64_t>(sequences_.front().size());
    step.outputs = {"hidden"};
    model_.decoder().token_inputs(sequences_[next_++], step.keep, step.inputs);
    return step;
}

}  // namespace

bool is_checkpoint(const std::filesystem::path& dir, const json& config) {
    if (config.contains("auto_map") && config.at("auto_map").contains("AutoModel") &&
        config.at("auto_map").at("AutoModel") == "modeling_mobius.MobiusModel")
        return true;
    if (!std::filesystem::exists(dir / "decision_config.json")) return false;
    const json rules = cfg::read_json(dir / "decision_config.json");
    return rules.contains("layout") && rules.at("layout").is_string() &&
           rules.at("layout").get_ref<const std::string&>().starts_with("mobius-");
}

std::unique_ptr<DecisionModel> load(const std::filesystem::path& dir, const json& config) {
    XS_CHECK(cfg::get_string(config, "model_type", "config.json") == "qwen3_5", "mobius: expected a qwen3_5 decoder");
    qwen3_5::Config text = qwen3_5::parse_config(config);
    XS_CHECK(!text.looped() && !text.qwen4() && text.mhc.streams == 0 && text.num_experts == 0,
             "mobius: expected a dense Qwen3.5 decoder without a backbone loop");
    Config rules = parse_config(cfg::read_json(dir / "decision_config.json"), text.num_layers);
    std::unique_ptr<WeightStore> weights = SafetensorsWeights::open_dir(dir);
    if (!weights->contains(kReadout)) {
        weights = std::make_unique<JoinedWeights>(
            std::move(weights), SafetensorsWeights::open_file(dir / "readout.safetensors"), "mobius.");
    }
    return std::make_unique<MobiusModel>(std::move(text), std::move(rules), cfg::model_id(dir), std::move(weights));
}

}  // namespace xs::mobius
