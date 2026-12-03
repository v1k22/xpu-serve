#include <cmath>
#include <regex>
#include <set>

#include "models/common/blocks.h"
#include "models/config_util.h"
#include "models/fish_s2/fish_s2.h"
#include "tokenizer/tokenizer.h"
#include "util/error.h"

namespace xs::fish_s2 {

using graph::Graph;
using graph::kT;
using graph::Value;

namespace {

// vLLM-Omni's limits and defaults for S2 Pro (vllm_omni/deploy/fish_qwen3_omni.yaml: max_tokens 2048, seed 42; the
// sampling of its stage 0 and of FishSpeechFastAR).
constexpr int64_t kDefaultFrames = 2048;
constexpr int64_t kMaxContext = 16384;
constexpr double kMaxReferenceSeconds = 30.0;
constexpr int kMaxSpeakers = 16;  // speaker voices a prompt holds: fish-speech's speaker ids 0 to 15

const char* const kTextOnlySystem = "convert the provided text to speech";
const char* const kCloneSystemHead = "convert the provided text to speech reference to the following:\n\nText:\n";
const char* const kCloneSystemTail = "\n\nSpeech:\n";

// vLLM-Omni's normalize_fish_speech_text: <speaker:N> becomes <|speaker:N|>; a control token other than a speaker
// tag or a phoneme marker is refused. A reference's transcript without a speaker tag gets `default_speaker`'s (when
// not negative): vLLM-Omni's <|speaker:0|> for its one reference, fish-speech's own speaker number for several.
std::string normalize_text(std::string_view text, int default_speaker) {
    static const std::regex legacy(R"(<speaker:(\d+)>)");
    static const std::regex control(R"(<\|[^>]+\|>)");
    static const std::regex speaker(R"(<\|speaker:\d+\|>)");
    static const std::regex phoneme(R"(<\|phoneme_(?:start|end)\|>)");
    std::string s = std::regex_replace(std::string(text), legacy, "<|speaker:$1|>");
    std::set<std::string> refused;
    for (auto it = std::sregex_iterator(s.begin(), s.end(), control); it != std::sregex_iterator(); ++it) {
        const std::string token = it->str();
        if (!std::regex_match(token, speaker) && !std::regex_match(token, phoneme)) refused.insert(token);
    }
    if (!refused.empty()) {
        std::string list;
        for (const std::string& t : refused)
            list += (list.empty() ? "" : ", ") + t;
        throw SpeechRefused("Fish Speech input contains unsupported control token(s): " + list);
    }
    if (default_speaker >= 0 && !std::regex_search(s, speaker)) s = str_cat("<|speaker:", default_speaker, "|>", s);
    return s;
}

int32_t control(const tok::Tokenizer& tokenizer, std::string_view token) {
    const std::optional<int32_t> id = tokenizer.token_id(token);
    if (!id) fail("fish_s2: the tokenizer has no ", token);
    return *id;
}

}  // namespace

Model::Model(Config config, std::unique_ptr<WeightStore> weights, std::string id, std::string tokenizer_dir)
    : cfg_(std::move(config)), weights_(std::move(weights)) {
    const qwen3::Config& q = cfg_.text;
    const CodecConfig& k = cfg_.codec;
    const auto shape = [&](const std::string& name, const Dims& expect) {
        const TensorView& v = weights_->get(name);
        XS_CHECK(v.shape == expect, "fish_s2: ", name, " has shape ", dims_to_string(v.shape), ", expected ",
                 dims_to_string(expect));
    };
    shape(std::string(names::kBackbone) + "embed_tokens.weight", {q.vocab_size, q.hidden_size});
    shape(names::kSemanticHead, {cfg_.semantic_codes, q.hidden_size});
    shape(names::kCodebookEmbeddings, {cfg_.predictor.num_codebooks * cfg_.predictor.codebook_size, q.hidden_size});
    shape(std::string(names::kPredictor) + "embed_tokens.weight", {cfg_.predictor.codebook_size, q.hidden_size});
    shape(std::string(names::kPredictor) + "head.weight", {k.residual_codes, q.hidden_size});

    spec_.id = std::move(id);
    spec_.arch = "fish_s2";
    spec_.sample_rate = k.sample_rate;
    spec_.samples_per_frame = k.samples_per_frame();
    spec_.codebooks = cfg_.predictor.num_codebooks;
    spec_.codebook_sizes.assign(static_cast<size_t>(spec_.codebooks), k.residual_codes);
    spec_.codebook_sizes[0] = k.semantic_codes;
    spec_.candidates = k.semantic_codes + 1;
    spec_.width = q.hidden_size;
    spec_.max_context = std::min<int64_t>(q.max_position, kMaxContext);
    spec_.default_max_frames = kDefaultFrames;
    spec_.sampling = {0.8f, 0.9f, 30, 1.0f, 42};
    spec_.voices = {"default"};
    spec_.max_reference_seconds = kMaxReferenceSeconds;
    spec_.max_speakers = kMaxSpeakers;
    spec_.latent_width = k.latent_dim;
    spec_.codec_halo = codec_receptive_rows(k);
    spec_.reference_frames = static_cast<int64_t>(
        std::ceil(kMaxReferenceSeconds * k.sample_rate / static_cast<double>(spec_.samples_per_frame)));
    spec_.reference_context = spec_.reference_frames * (spec_.samples_per_frame / k.hop());
    spec_.tokenizer_dir = std::move(tokenizer_dir);
}

std::vector<Graph> Model::programs() const {
    std::vector<Graph> out;
    out.push_back(backbone());
    out.push_back(predictor(true));
    out.push_back(predictor(false));
    out.push_back(codec_latent());
    out.push_back(predictor_frame());
    return out;
}

// One step of the backbone over rows: a text row is its token's embedding; a frame's row adds the sum of its codes'
// codebook embeddings and divides by sqrt(codebooks + 1) (DualARTransformer.forward_generate).
Graph Model::backbone() const {
    const qwen3::Config& q = cfg_.text;
    const int64_t n_cb = cfg_.predictor.num_codebooks;
    const qwen3::Decoder dec(q, *weights_, names::kBackbone, "");
    Graph g;
    const qwen3::Decoder::Inputs in = dec.inputs(g);
    const Value codes = g.input("codes", DType::I32, {kT, n_cb});   // codebook i's code + i * codebook_size
    const Value frame = g.input("frame", DType::F32, {kT, 1});      // 1 at a frame's row
    const Value scale = g.input("row_scale", DType::F32, {kT, 1});  // 1 / sqrt(codebooks + 1) there, else 1
    Value x;
    {
        Graph::Scope s(g, "embed");
        const Value table = g.weight(*weights_, names::kCodebookEmbeddings);
        const Value sum = g.reduce_sum(g.gather(table, codes), 1);
        x = g.mul(g.add(dec.embed(g, in.ids), g.mul(sum, frame)), scale);
    }
    Value h = dec.final_norm(g, dec.layers(g, x, in.pos));
    const Value last = g.slice(h, 0, -1);
    Graph::Scope s(g, "head");
    const Value semantic = g.matmul(last, g.weight(*weights_, names::kSemanticHead));
    const Value end_row =
        g.gather(g.weight(*weights_, std::string(names::kBackbone) + "embed_tokens.weight"),
                 g.constant(HostTensor::from_vector(DType::I32, {1}, std::vector<int32_t>{cfg_.im_end})));
    g.output("logits", g.concat({semantic, g.matmul(last, end_row)}, 1));
    g.output("hidden", last);
    return g;
}

// The code predictor over rows: the backbone's state where "use_hidden" is 1, else the code's embedding. A frame's
// first step is [state, codebook 0's code] at positions 0 and 1; each next one the code just picked.
Graph Model::predictor(bool first) const {
    const PredictorConfig& p = cfg_.predictor;
    const std::string P = names::kPredictor;
    Graph g;
    const auto w = [&](const std::string& name) { return g.weight(*weights_, P + name); };
    const Value pos = g.input("positions", DType::I32, {kT});
    const Value code = g.input("code", DType::I32, {kT});
    Value x = g.gather(w("embed_tokens.weight"), code);
    if (first) {
        const Value hidden = g.input("hidden", DType::F32, {kT, p.hidden_size});
        const Value use = g.input("use_hidden", DType::F32, {kT, 1});
        x = g.add(g.mul(hidden, use), g.mul(x, g.input("use_code", DType::F32, {kT, 1})));
    }
    const Value freq = g.constant(blocks::rope_inv_freq(p.rope_theta, p.head_dim, p.head_dim / 2, p.head_dim / 2));
    for (int64_t i = 0; i < p.num_layers; ++i) {
        const std::string label = "predictor.layers." + std::to_string(i);
        const std::string L = "layers." + std::to_string(i) + ".";
        Graph::Scope s(g, label);
        blocks::AttentionSpec spec;
        spec.heads = p.num_heads;
        spec.kv_heads = p.num_kv_heads;
        spec.head_dim = p.head_dim;
        spec.attrs.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(p.head_dim)));
        spec.kv_label = label;
        spec.rope_interleaved = !cfg_.rope_rotate_half;
        blocks::AttentionParts parts;
        parts.q = blocks::matmul_by(g, w(L + "self_attn.q_proj.weight"));
        parts.k = blocks::matmul_by(g, w(L + "self_attn.k_proj.weight"));
        parts.v = blocks::matmul_by(g, w(L + "self_attn.v_proj.weight"));
        parts.o = blocks::matmul_by(g, w(L + "self_attn.o_proj.weight"));
        const auto eps = static_cast<float>(p.rms_norm_eps);
        const Value a = g.rms_norm(x, w(L + "input_layernorm.weight"), eps);
        x = g.add(x, blocks::attention(g, spec, parts, a, pos, freq).out);
        const Value m = g.rms_norm(x, w(L + "post_attention_layernorm.weight"), eps);
        x = g.add(x, blocks::gated_mlp(g, m, blocks::matmul_by(g, w(L + "mlp.gate_proj.weight")),
                                       blocks::matmul_by(g, w(L + "mlp.up_proj.weight")),
                                       blocks::matmul_by(g, w(L + "mlp.down_proj.weight")), blocks::Act::Silu));
    }
    const Value last = g.slice(g.rms_norm(x, w("norm.weight"), static_cast<float>(p.rms_norm_eps)), 0, -1);
    g.output("logits", g.matmul(last, w("head.weight")));
    return g;
}

// The predictor's nine steps of a frame in one program: rows at positions 0 (the backbone's state) and 1 (codebook 0's
// code's embedding), then one a step, the code just drawn (Sample, on the device); each layer's keys and values carried
// from step to step as values, not a KV slot. The same layers as predictor()'s, step for step.
Graph Model::predictor_frame() const {
    const PredictorConfig& p = cfg_.predictor;
    const std::string P = names::kPredictor;
    const int64_t steps = p.num_codebooks - 1;
    Graph g;
    const auto w = [&](const std::string& name) { return g.weight(*weights_, P + name); };
    const Value hidden = g.input("hidden", DType::F32, {1, p.hidden_size});
    const Value code0 = g.input("code0", DType::I32, {1});
    const Value draws = g.input("draws", DType::F32, {steps, 4});
    const Value freq = g.constant(blocks::rope_inv_freq(p.rope_theta, p.head_dim, p.head_dim / 2, p.head_dim / 2));
    const auto positions = [&](std::vector<int32_t> at) {
        const auto n = static_cast<int64_t>(at.size());
        return g.constant(HostTensor::from_vector(DType::I32, {n}, std::move(at)));
    };
    std::vector<std::pair<Value, Value>> kv(static_cast<size_t>(p.num_layers));
    Value x = g.concat({hidden, g.gather(w("embed_tokens.weight"), code0)}, 0);
    std::vector<Value> codes;
    for (int64_t j = 1; j <= steps; ++j) {
        const Value pos = j == 1 ? positions({0, 1}) : positions({static_cast<int32_t>(j)});
        for (int64_t i = 0; i < p.num_layers; ++i) {
            const std::string L = "layers." + std::to_string(i) + ".";
            Graph::Scope s(g, "predictor.step" + std::to_string(j) + ".layers." + std::to_string(i));
            blocks::AttentionSpec spec;
            spec.heads = p.num_heads;
            spec.kv_heads = p.num_kv_heads;
            spec.head_dim = p.head_dim;
            spec.attrs.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(p.head_dim)));
            spec.rope_interleaved = !cfg_.rope_rotate_half;
            spec.kv_cache = false;
            spec.prior_kv = kv[static_cast<size_t>(i)];
            blocks::AttentionParts parts;
            parts.q = blocks::matmul_by(g, w(L + "self_attn.q_proj.weight"));
            parts.k = blocks::matmul_by(g, w(L + "self_attn.k_proj.weight"));
            parts.v = blocks::matmul_by(g, w(L + "self_attn.v_proj.weight"));
            parts.o = blocks::matmul_by(g, w(L + "self_attn.o_proj.weight"));
            const auto eps = static_cast<float>(p.rms_norm_eps);
            const blocks::AttentionOut a =
                blocks::attention(g, spec, parts, g.rms_norm(x, w(L + "input_layernorm.weight"), eps), pos, freq);
            kv[static_cast<size_t>(i)] = a.kv;
            x = g.add(x, a.out);
            const Value m = g.rms_norm(x, w(L + "post_attention_layernorm.weight"), eps);
            x = g.add(x, blocks::gated_mlp(g, m, blocks::matmul_by(g, w(L + "mlp.gate_proj.weight")),
                                           blocks::matmul_by(g, w(L + "mlp.up_proj.weight")),
                                           blocks::matmul_by(g, w(L + "mlp.down_proj.weight")), blocks::Act::Silu));
        }
        const Value last = g.slice(g.rms_norm(x, w("norm.weight"), static_cast<float>(p.rms_norm_eps)), 0, -1);
        const Value code = g.sample(g.matmul(last, w("head.weight")), g.slice(draws, 0, j - 1, j));
        codes.push_back(code);
        if (j < steps) x = g.gather(w("embed_tokens.weight"), code);
    }
    g.output("codes", g.concat(codes, 0));
    return g;
}

// vLLM-Omni's prompt (prompt_utils.py); with several references, fish-speech's multi-reference system turn
// (generate_long): the transcripts, each tagged with its speaker, joined by newlines and their frames one after
// another, in vLLM-Omni's clone prompt otherwise unchanged.
SpeechRows Model::prompt(const tok::Tokenizer& tokenizer, std::string_view text,
                         std::span<const SpeechVoice> voices) const {
    const int64_t n_cb = cfg_.predictor.num_codebooks;
    SpeechRows rows;
    const auto add = [&](const std::vector<int32_t>& ids) {
        for (const int32_t id : ids) {
            rows.ids.push_back(id);
            rows.codes.insert(rows.codes.end(), static_cast<size_t>(n_cb), 0);
            rows.frame.push_back(0);
        }
    };
    const auto encode = [&](std::string_view s) { add(tokenizer.encode(s)); };
    const auto special = [&](std::string_view token) { add({control(tokenizer, token)}); };
    const auto open = [&](std::string_view role) {
        special("<|im_start|>");
        encode(std::string(role) + "\n");
    };
    const std::string body = normalize_text(text, -1);
    if (body.find_first_not_of(" \t\r\n") == std::string::npos) throw SpeechRefused("Input text cannot be empty");
    const int speakers = std::max(1, spec_.max_speakers);
    XS_CHECK(voices.size() <= static_cast<size_t>(speakers), "fish_s2: ", voices.size(), " voice references");
    open("system");
    if (voices.empty()) {
        encode(kTextOnlySystem);
    } else {
        std::string transcripts;
        for (size_t i = 0; i < voices.size(); ++i) {
            const SpeechVoice& v = voices[i];
            XS_CHECK(v.speaker >= 0 && v.speaker < speakers && (i == 0 || v.speaker > voices[i - 1].speaker),
                     "fish_s2: voice references for speakers out of order (", v.speaker, ")");
            XS_CHECK(!v.codes.empty() && v.codes.size() % static_cast<size_t>(n_cb) == 0, "fish_s2: ", v.codes.size(),
                     " reference codes are not whole frames of ", n_cb);
            transcripts += (i == 0 ? "" : "\n") + normalize_text(v.text, v.speaker);
        }
        encode(std::string(kCloneSystemHead) + transcripts + kCloneSystemTail);
        special("<|audio_start|>");
        for (const SpeechVoice& v : voices) {
            for (size_t f = 0; f < v.codes.size() / static_cast<size_t>(n_cb); ++f)
                append_frame(rows, v.codes.subspan(f * static_cast<size_t>(n_cb), static_cast<size_t>(n_cb)));
        }
        special("<|audio_end|>");
    }
    special("<|im_end|>");
    encode("\n");
    open("user");
    encode(body);
    special("<|im_end|>");
    encode("\n");
    open("assistant");
    special("<|voice|>");
    return rows;
}

void Model::append_frame(SpeechRows& rows, std::span<const int32_t> codes) const {
    const auto n_cb = static_cast<size_t>(cfg_.predictor.num_codebooks);
    XS_CHECK(codes.size() == n_cb, "fish_s2: a frame of ", codes.size(), " codes, expected ", n_cb);
    for (size_t i = 0; i < n_cb; ++i) {
        const int64_t size = i == 0 ? cfg_.codec.semantic_codes : cfg_.codec.residual_codes;
        XS_CHECK(codes[i] >= 0 && codes[i] < size, "fish_s2: codebook ", i, " code ", codes[i], " outside [0, ", size,
                 ")");
    }
    rows.ids.push_back(cfg_.semantic_begin + codes[0]);
    rows.codes.insert(rows.codes.end(), codes.begin(), codes.end());
    rows.frame.push_back(1);
}

void Model::backbone_inputs(const SpeechRows& rows, int64_t begin, int64_t end, TensorMap& inputs) const {
    const int64_t n_cb = cfg_.predictor.num_codebooks;
    const int64_t n = end - begin;
    XS_CHECK(begin >= 0 && n > 0 && end <= rows.size(), "fish_s2: rows ", begin, "..", end, " of ", rows.size());
    HostTensor ids(DType::I32, {n}), pos(DType::I32, {n}), codes(DType::I32, {n, n_cb});
    HostTensor frame(DType::F32, {n, 1}), scale(DType::F32, {n, 1});
    const auto frame_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(n_cb + 1)));
    for (int64_t r = 0; r < n; ++r) {
        const auto row = static_cast<size_t>(begin + r);
        ids.data<int32_t>()[r] = rows.ids[row];
        pos.data<int32_t>()[r] = static_cast<int32_t>(begin + r);
        const bool f = rows.frame[row] != 0;
        frame.data<float>()[r] = f ? 1.0f : 0.0f;
        scale.data<float>()[r] = f ? frame_scale : 1.0f;
        for (int64_t i = 0; i < n_cb; ++i) {
            const int32_t c = rows.codes[row * static_cast<size_t>(n_cb) + static_cast<size_t>(i)];
            codes.data<int32_t>()[r * n_cb + i] = c + static_cast<int32_t>(i * cfg_.predictor.codebook_size);
        }
    }
    inputs["token_ids"] = std::move(ids);
    inputs["positions"] = std::move(pos);
    inputs["codes"] = std::move(codes);
    inputs["frame"] = std::move(frame);
    inputs["row_scale"] = std::move(scale);
}

void Model::predictor_first_inputs(const HostTensor& hidden, int32_t code0, TensorMap& inputs) const {
    const int64_t d = cfg_.predictor.hidden_size;
    XS_CHECK(hidden.numel() == d && hidden.dtype() == DType::F32, "fish_s2: the predictor's state is ",
             dims_to_string(hidden.shape()));
    HostTensor h(DType::F32, {2, d});
    std::copy_n(hidden.data<float>(), d, h.data<float>());
    inputs["hidden"] = std::move(h);
    inputs["use_hidden"] = HostTensor::from_vector(DType::F32, {2, 1}, std::vector<float>{1.0f, 0.0f});
    inputs["use_code"] = HostTensor::from_vector(DType::F32, {2, 1}, std::vector<float>{0.0f, 1.0f});
    inputs["code"] = HostTensor::from_vector(DType::I32, {2}, std::vector<int32_t>{0, code0});
    inputs["positions"] = HostTensor::from_vector(DType::I32, {2}, std::vector<int32_t>{0, 1});
}

void Model::predictor_frame_inputs(const HostTensor& hidden, int32_t code0, HostTensor draws, TensorMap& inputs) const {
    const int64_t d = cfg_.predictor.hidden_size;
    XS_CHECK(hidden.numel() == d && hidden.dtype() == DType::F32, "fish_s2: the predictor's state is ",
             dims_to_string(hidden.shape()));
    XS_CHECK(draws.shape() == (Dims{cfg_.predictor.num_codebooks - 1, 4}), "fish_s2: predictor draws of ",
             dims_to_string(draws.shape()));
    inputs["hidden"] =
        HostTensor::from_vector(DType::F32, {1, d}, std::vector<float>(hidden.data<float>(), hidden.data<float>() + d));
    inputs["code0"] = HostTensor::from_vector(DType::I32, {1}, std::vector<int32_t>{code0});
    inputs["draws"] = std::move(draws);
}

void Model::predictor_next_inputs(int64_t index, int32_t code, TensorMap& inputs) const {
    XS_CHECK(index >= 2 && index < cfg_.predictor.num_codebooks, "fish_s2: predictor step ", index);
    inputs["code"] = HostTensor::from_vector(DType::I32, {1}, std::vector<int32_t>{code});
    inputs["positions"] = HostTensor::from_vector(DType::I32, {1}, std::vector<int32_t>{static_cast<int32_t>(index)});
}

std::unique_ptr<SpeechModel> load(const std::filesystem::path& dir, const nlohmann::json& config) {
    Config c = parse_config(config, (dir / "config.json").string());
    std::unique_ptr<WeightStore> weights = open_release(dir, c);
    return std::make_unique<Model>(std::move(c), std::move(weights), cfg::model_id(dir), "");
}

}  // namespace xs::fish_s2
