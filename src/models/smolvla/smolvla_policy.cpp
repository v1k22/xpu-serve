#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>

#include "models/common/blocks.h"
#include "models/config_util.h"
#include "models/smolvla/smolvla.h"
#include "util/error.h"
#include "util/half.h"
#include "util/log.h"
#include "util/parallel.h"

namespace xs::smolvla {
namespace {

using graph::AttentionAttrs;
using graph::Graph;
using graph::Value;

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr int64_t kPromptBucket = 16;  // programs read the prompt padded to a multiple of this

// Where the weights live: LeRobot's SmolVLAPolicy saves its VLAFlowMatching under "model.".
struct Names {
    std::string top = "model.";  // state_proj, action_in_proj, action_out_proj, action_time_mlp_in / _out
    std::string vision = "model.vlm_with_expert.vlm.model.vision_model.";
    std::string connector = "model.vlm_with_expert.vlm.model.connector.modality_projection.proj.weight";
    std::string vlm = "model.vlm_with_expert.vlm.model.text_model.";
    std::string expert = "model.vlm_with_expert.lm_expert.";
};

// The checkpoint's weight `name` has shape `want`.
void check_shape(const WeightStore& w, const std::string& name, const Dims& want) {
    XS_CHECK(w.contains(name), "smolvla: the checkpoint has no '", name, "'");
    const Dims& got = w.get(name).shape;
    XS_CHECK(got == want, "smolvla: '", name, "' is ", dims_to_string(got), "; the config makes it ",
             dims_to_string(want));
}

class SmolVlaPolicy final : public Policy {
public:
    SmolVlaPolicy(Config cfg, PolicySpec spec, std::unique_ptr<SafetensorsWeights> weights)
        : cfg_(std::move(cfg)), spec_(std::move(spec)), weights_(std::move(weights)) {
        const VisionDims& vd = cfg_.vision;
        side_ = vd.image / vd.patch;
        patches_ = side_ * side_;
        group_ = cfg_.scale_factor * cfg_.scale_factor;
        image_tokens_ = patches_ / group_;
        const WeightStore& w = *weights_;
        check_shape(w, n_.vision + "embeddings.patch_embedding.weight", {vd.width, 3, vd.patch, vd.patch});
        check_shape(w, n_.vision + "embeddings.position_embedding.weight", {patches_, vd.width});
        XS_CHECK(!w.contains(n_.vision + "encoder.layers." + std::to_string(vd.depth) + ".layer_norm1.weight"),
                 "smolvla: the vision tower has more than ", vd.depth, " layers");
        check_shape(w, n_.vision + "encoder.layers." + std::to_string(vd.depth - 1) + ".mlp.fc1.weight",
                    {vd.mlp, vd.width});
        check_shape(w, n_.connector, {cfg_.vlm.width, vd.width * group_});
        const LlamaDims& t = cfg_.vlm;
        const LlamaDims& e = cfg_.expert;
        for (int64_t l = 0; l < t.depth; ++l) {
            const std::string L = n_.vlm + "layers." + std::to_string(l) + ".";
            check_shape(w, L + "self_attn.q_proj.weight", {t.heads * t.head_dim, t.width});
            check_shape(w, L + "self_attn.k_proj.weight", {t.kv_heads * t.head_dim, t.width});
            check_shape(w, L + "mlp.gate_proj.weight", {t.mlp, t.width});
            const std::string E = n_.expert + "layers." + std::to_string(l) + ".";
            const int64_t kv_in = self_layer(l) ? e.width : t.kv_heads * t.head_dim;
            check_shape(w, E + "self_attn.q_proj.weight", {e.heads * e.head_dim, e.width});
            check_shape(w, E + "self_attn.k_proj.weight", {e.kv_heads * e.head_dim, kv_in});
            check_shape(w, E + "self_attn.o_proj.weight", {e.width, e.heads * e.head_dim});
            check_shape(w, E + "mlp.gate_proj.weight", {e.mlp, e.width});
        }
        XS_CHECK(!w.contains(n_.expert + "layers." + std::to_string(e.depth) + ".input_layernorm.weight"),
                 "smolvla: the expert has more than ", e.depth, " layers");
        check_shape(w, n_.top + "state_proj.weight", {t.width, cfg_.max_state_dim});
        check_shape(w, n_.top + "action_in_proj.weight", {e.width, cfg_.max_action_dim});
        check_shape(w, n_.top + "action_out_proj.weight", {cfg_.max_action_dim, e.width});
        check_shape(w, n_.top + "action_time_mlp_in.weight", {e.width, 2 * e.width});
        const Dims& embed = w.get(n_.vlm + "embed_tokens.weight").shape;
        XS_CHECK(embed.size() == 2 && embed[1] == t.width, "smolvla: token table ", dims_to_string(embed));
        vocab_ = embed[0];
        embed_scale_ = static_cast<float>(std::sqrt(static_cast<double>(t.width)));
    }

    const PolicySpec& spec() const override { return spec_; }
    const WeightStore& weights() const override { return *weights_; }
    int32_t prompt_bos() const override { return -1; }  // SmolVLM2's tokenizer adds none

    // processor_smolvla.py: NewLineTaskProcessorStep, the instruction ending in a newline.
    std::string prompt(const Observation& obs) const override {
        XS_CHECK(static_cast<int64_t>(obs.state.size()) == cfg_.state_dim, "smolvla: the state has ", obs.state.size(),
                 " values; the policy reads ", cfg_.state_dim);
        std::string task = obs.instruction;
        if (task.empty() || task.back() != '\n') task += '\n';
        return task;
    }

    // LeRobot pads every prompt to tokenizer_max_length. The pads are masked out as keys and nothing reads their
    // outputs, so a program reads the prompt padded only to the next multiple of kPromptBucket: the same actions.
    int64_t prompt_tokens(int64_t tokens) const override {
        return std::min(cfg_.prompt_tokens,
                        (std::max<int64_t>(tokens, 1) + kPromptBucket - 1) / kPromptBucket * kPromptBucket);
    }

    graph::Graph build(const CallShape& shape) const override {
        const int steps = shape.steps;
        XS_CHECK(!shape.cameras.empty() && steps > 0, "smolvla: a program needs at least one camera and one step");
        XS_CHECK(shape.prompt_tokens > 0 && shape.prompt_tokens <= cfg_.prompt_tokens, "smolvla: ", shape.prompt_tokens,
                 " prompt tokens; the policy reads 1 to ", cfg_.prompt_tokens);
        Graph g;
        const auto n_cam = static_cast<int64_t>(shape.cameras.size());
        const int64_t patch_dim = 3 * cfg_.vision.patch * cfg_.vision.patch;
        const int64_t prefix = n_cam * image_tokens_ + shape.prompt_tokens + 1;  // the cameras, the prompt, the state
        const Value pixels = g.input("pixels", DType::F32, {n_cam * patches_, patch_dim});
        const Value text = g.input("text", DType::F32, {shape.prompt_tokens, cfg_.vlm.width});
        const Value state = g.input("state", DType::F32, {1, cfg_.max_state_dim});
        const Value prefix_bias = g.input("prefix_bias", DType::F32, {prefix});
        const Value cache_bias = g.input("cache_bias", DType::F32, {prefix});
        const Value positions = g.input("positions", DType::I32, {prefix});
        const Value suffix_positions = g.input("suffix_positions", DType::I32, {cfg_.horizon});
        const Value noise = g.input("noise", DType::F32, {cfg_.horizon, cfg_.max_action_dim});

        const int64_t hd = cfg_.vlm.head_dim;
        const Value inv_freq = g.constant(blocks::rope_inv_freq(cfg_.rope_base, hd, hd / 2, hd / 2));
        std::vector<std::pair<Value, Value>> kv;  // each prefix layer's keys and values (after RoPE)
        {
            Graph::Scope s(g, "prefix");
            const Value image = vision(g, pixels, n_cam);
            const Value state_token = linear_bias(g, state, n_.top + "state_proj.");
            Value h = g.concat({image, text, state_token}, 0);
            for (int64_t l = 0; l < cfg_.vlm.depth; ++l)
                h = prefix_layer(g, l, h, positions, inv_freq, prefix_bias, cache_bias, kv);
        }
        // The cross-attention layers' keys and values: the expert's projections of the prefix layer's own, the same
        // for every flow step.
        std::vector<std::pair<Value, Value>> cross(kv.size());
        {
            Graph::Scope s(g, "cross");
            const LlamaDims& e = cfg_.expert;
            for (int64_t l = 0; l < e.depth; ++l) {
                if (self_layer(l)) continue;
                const std::string E = n_.expert + "layers." + std::to_string(l) + ".";
                const auto& [k, v] = kv[static_cast<size_t>(l)];
                const auto project = [&](Value x, const char* proj) {
                    const Value rows = g.reshape(x, {prefix, cfg_.vlm.kv_heads * cfg_.vlm.head_dim});
                    return g.reshape(g.matmul(rows, weight(g, E + "self_attn." + proj + ".weight")),
                                     {prefix, e.kv_heads, e.head_dim});
                };
                cross[static_cast<size_t>(l)] = {project(k, "k_proj"), project(v, "v_proj")};
            }
        }
        HostTensor from_zero(DType::I32, {cfg_.horizon});
        for (int64_t i = 0; i < cfg_.horizon; ++i)
            from_zero.data<int32_t>()[i] = static_cast<int32_t>(i);
        const Value cross_positions = g.constant(std::move(from_zero));

        // Forward Euler from noise (t = 1) to actions (t = 0): flow_matching.py euler_integrate, NOISE_AT_ONE.
        const float dt = -1.0f / static_cast<float>(steps);
        Value x = noise;
        for (int k = 0; k < steps; ++k) {
            Graph::Scope s(g, "step" + std::to_string(k));
            const float t = 1.0f + static_cast<float>(k) * dt;
            const Value v = expert(g, x, t, suffix_positions, cross_positions, inv_freq, cache_bias, kv, cross);
            x = g.add(x, g.scale(v, dt));
        }
        g.output("actions", x);
        g.validate();
        log::debug("smolvla: program for ", n_cam, " camera(s), ", steps, " steps, ", shape.prompt_tokens,
                   " prompt tokens: ", g.nodes().size(), " nodes");
        return g;
    }

    void prepare(const Observation& obs, const CallShape& shape, std::span<const int32_t> prompt_ids,
                 const HostTensor& noise, TensorMap& inputs) const override {
        const std::vector<int>& cameras = shape.cameras;
        const auto n_cam = static_cast<int64_t>(cameras.size());
        const int64_t p = cfg_.vision.patch;
        const int64_t patch_dim = 3 * p * p;
        const int64_t size = cfg_.vision.image;
        const int64_t sf = cfg_.scale_factor;
        const int64_t tokens_side = side_ / sf;
        HostTensor pixels(DType::F32, {n_cam * patches_, patch_dim});
        float* px = pixels.data<float>();
        for (int64_t c = 0; c < n_cam; ++c) {
            const CameraSpec& spec = spec_.cameras[static_cast<size_t>(cameras[static_cast<size_t>(c)])];
            const image::Image* img = nullptr;
            for (const auto& [name, im] : obs.cameras) {
                if (name == spec.name) img = &im;
            }
            XS_CHECK(img != nullptr, "smolvla: camera ", spec.name, " is missing from the observation");
            const std::vector<float> unit = lerobot::fit_square(*img, size, lerobot::Padding::TopLeft);
            // The patches in the order the connector's pixel shuffle reads them (patch_order): each token's
            // scale_factor x scale_factor patches consecutive. Within a patch (channel, row, column), the conv
            // weight's layout; the value u8 / 255 (resized) * 2 - 1 in f32, as LeRobot computes it. A row of tokens
            // at a time on up to 8 threads.
            parallel_items(
                tokens_side,
                [&](int64_t hb) {
                    for (int64_t wb = 0; wb < tokens_side; ++wb) {
                        for (int64_t i = 0; i < sf; ++i) {
                            for (int64_t j = 0; j < sf; ++j) {
                                const int64_t py = hb * sf + i, pxi = wb * sf + j;
                                const int64_t slot = ((hb * tokens_side + wb) * sf + i) * sf + j;
                                float* out = px + (c * patches_ + slot) * patch_dim;
                                for (int ch = 0; ch < 3; ++ch) {
                                    for (int64_t r = 0; r < p; ++r) {
                                        for (int64_t col = 0; col < p; ++col) {
                                            const int64_t y = py * p + r, x = pxi * p + col;
                                            *out++ = unit[static_cast<size_t>((y * size + x) * 3 + ch)] * 2.0f - 1.0f;
                                        }
                                    }
                                }
                            }
                        }
                    }
                },
                8);
        }
        inputs["pixels"] = std::move(pixels);

        // The prompt, truncated to and padded up to the shape's prompt tokens: pads are masked out as keys and keep
        // the last valid position (make_att_2d_masks with cumsum positions).
        const int64_t slots = shape.prompt_tokens;
        const int64_t valid = std::min<int64_t>(static_cast<int64_t>(prompt_ids.size()), slots);
        const TensorView& table = weights_->get(n_.vlm + "embed_tokens.weight");
        const int64_t width = cfg_.vlm.width;
        HostTensor text(DType::F32, {slots, width});
        float* tx = text.data<float>();
        for (int64_t i = 0; i < slots; ++i) {
            float* row = tx + i * width;
            if (i >= valid) {
                std::fill(row, row + width, 0.0f);
                continue;
            }
            const int32_t id = prompt_ids[static_cast<size_t>(i)];
            XS_CHECK(id >= 0 && id < vocab_, "smolvla: token id ", id, " outside the vocabulary (", vocab_, ")");
            const size_t at = static_cast<size_t>(id) * static_cast<size_t>(width);
            if (table.dtype == DType::F32) {
                std::memcpy(row, static_cast<const float*>(table.data) + at,
                            static_cast<size_t>(width) * sizeof(float));
            } else if (table.dtype == DType::BF16) {
                convert_bf16_to_f32(static_cast<const uint16_t*>(table.data) + at, row, static_cast<size_t>(width));
            } else if (table.dtype == DType::F16) {
                convert_f16_to_f32(static_cast<const uint16_t*>(table.data) + at, row, static_cast<size_t>(width));
            } else {
                fail("smolvla: the token table has dtype ", dtype_name(table.dtype));
            }
            for (int64_t d = 0; d < width; ++d)
                row[d] *= embed_scale_;
        }
        inputs["text"] = std::move(text);

        // The state, normalized and padded with zeros to max_state_dim (pad_vector).
        HostTensor state(DType::F32, {1, cfg_.max_state_dim});
        std::fill(state.data<float>(), state.data<float>() + cfg_.max_state_dim, 0.0f);
        const std::vector<float> s = cfg_.state_norm.normalize(obs.state);
        std::copy(s.begin(), s.end(), state.data<float>());
        inputs["state"] = std::move(state);

        // Visibility: the cameras and the prompt see each other (not the prompt's pads, not the state); the state
        // sees them and itself (cache_bias, which the expert reads too). Positions count the valid tokens.
        const int64_t images = n_cam * image_tokens_;
        const int64_t prefix = images + slots + 1;
        constexpr float kMasked = -std::numeric_limits<float>::infinity();
        HostTensor prefix_bias(DType::F32, {prefix});
        HostTensor cache_bias(DType::F32, {prefix});
        HostTensor pos(DType::I32, {prefix});
        for (int64_t i = 0; i < prefix; ++i) {
            const bool pad = i >= images + valid && i < images + slots;
            const bool is_state = i == prefix - 1;
            prefix_bias.data<float>()[i] = pad || is_state ? kMasked : 0.0f;
            cache_bias.data<float>()[i] = pad ? kMasked : 0.0f;
            pos.data<int32_t>()[i] = static_cast<int32_t>(is_state ? images + valid : std::min(i, images + valid - 1));
        }
        inputs["prefix_bias"] = std::move(prefix_bias);
        inputs["cache_bias"] = std::move(cache_bias);
        inputs["positions"] = std::move(pos);
        HostTensor suffix(DType::I32, {cfg_.horizon});
        for (int64_t i = 0; i < cfg_.horizon; ++i)
            suffix.data<int32_t>()[i] = static_cast<int32_t>(images + valid + 1 + i);
        inputs["suffix_positions"] = std::move(suffix);
        XS_CHECK(noise.dtype() == DType::F32 && noise.shape() == (Dims{cfg_.horizon, cfg_.max_action_dim}),
                 "smolvla: noise must be f32 [", cfg_.horizon, ", ", cfg_.max_action_dim, "], got ",
                 dims_to_string(noise.shape()));
        inputs["noise"] = noise;
    }

    HostTensor finish(const TensorMap& outputs) const override {
        const HostTensor& all = outputs.at("actions");
        HostTensor out(DType::F32, {cfg_.horizon, cfg_.action_dim});
        for (int64_t t = 0; t < cfg_.horizon; ++t) {
            float* row = out.data<float>() + t * cfg_.action_dim;
            std::copy(all.data<float>() + t * cfg_.max_action_dim,
                      all.data<float>() + t * cfg_.max_action_dim + cfg_.action_dim, row);
            cfg_.action_norm.unnormalize(std::span<float>(row, static_cast<size_t>(cfg_.action_dim)));
        }
        return out;
    }

private:
    // smolvlm_with_expert.py: expert layer l attends to the action tokens too (forward_attn_layer), else it
    // cross-attends to the prefix (forward_cross_attn_layer).
    bool self_layer(int64_t l) const { return cfg_.self_attn_every > 0 && l % cfg_.self_attn_every == 0; }

    Value weight(Graph& g, const std::string& name) const { return g.weight(*weights_, name); }
    Value linear_bias(Graph& g, Value x, const std::string& base) const {
        return g.add(g.matmul(x, weight(g, base + "weight")), weight(g, base + "bias"));
    }

    // SmolVLM's vision tower (transformers SmolVLMVisionTransformer: SigLIP layers, last hidden state) and connector
    // (pixel shuffle, then modality_projection), scaled by sqrt(width) as embed_prefix scales it. The patches come
    // in the pixel shuffle's order, each token's group of scale_factor^2 consecutive (prepare): the encoder treats
    // each token alone but for its learned position, which is gathered in the same order, and attention, which does
    // not depend on the order of the keys. So the shuffle is a reshape of the tower's output.
    Value vision(Graph& g, Value pixels, int64_t n_cam) const {
        Graph::Scope s(g, "vision");
        const VisionDims& vd = cfg_.vision;
        const int64_t tokens = n_cam * patches_;
        const int64_t w = vd.width;
        const int64_t head_dim = w / vd.heads;
        const int64_t p = vd.patch;
        const Value patch_w = g.reshape(weight(g, n_.vision + "embeddings.patch_embedding.weight"), {w, 3 * p * p});
        Value x = g.add(g.matmul(pixels, patch_w), weight(g, n_.vision + "embeddings.patch_embedding.bias"));
        const Value position =
            g.gather(weight(g, n_.vision + "embeddings.position_embedding.weight"), g.constant(patch_order()));
        x = g.reshape(g.add(g.reshape(x, {n_cam, patches_, w}), position), {tokens, w});
        AttentionAttrs attrs;
        attrs.causal = false;
        attrs.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));
        attrs.block = patches_;
        const auto heads = [&](Value t) { return g.reshape(t, {tokens, vd.heads, head_dim}); };
        for (int64_t l = 0; l < vd.depth; ++l) {
            Graph::Scope ls(g, "layers." + std::to_string(l));
            const std::string L = n_.vision + "encoder.layers." + std::to_string(l) + ".";
            Value h = g.layer_norm(x, weight(g, L + "layer_norm1.weight"), weight(g, L + "layer_norm1.bias"),
                                   cfg_.vision_eps);
            const Value q = linear_bias(g, h, L + "self_attn.q_proj.");
            const Value k = linear_bias(g, h, L + "self_attn.k_proj.");
            const Value v = linear_bias(g, h, L + "self_attn.v_proj.");
            const Value att = g.reshape(g.attention(heads(q), heads(k), heads(v), attrs), {tokens, w});
            x = g.add(x, linear_bias(g, att, L + "self_attn.out_proj."));
            h = g.layer_norm(x, weight(g, L + "layer_norm2.weight"), weight(g, L + "layer_norm2.bias"),
                             cfg_.vision_eps);
            h = g.gelu_tanh(linear_bias(g, h, L + "mlp.fc1."));
            x = g.add(x, linear_bias(g, h, L + "mlp.fc2."));
        }
        x = g.layer_norm(x, weight(g, n_.vision + "post_layernorm.weight"),
                         weight(g, n_.vision + "post_layernorm.bias"), cfg_.vision_eps);
        const Value shuffled = g.reshape(x, {n_cam * image_tokens_, group_ * w});
        return g.scale(g.matmul(shuffled, weight(g, n_.connector)), embed_scale_);
    }

    // The position (row-major patch index) of each patch in the pixel shuffle's order (prepare's slots).
    HostTensor patch_order() const {
        const int64_t sf = cfg_.scale_factor;
        const int64_t tokens_side = side_ / sf;
        HostTensor ids(DType::I32, {patches_});
        for (int64_t hb = 0; hb < tokens_side; ++hb) {
            for (int64_t wb = 0; wb < tokens_side; ++wb) {
                for (int64_t i = 0; i < sf; ++i) {
                    for (int64_t j = 0; j < sf; ++j) {
                        const int64_t slot = ((hb * tokens_side + wb) * sf + i) * sf + j;
                        ids.data<int32_t>()[slot] = static_cast<int32_t>((hb * sf + i) * side_ + wb * sf + j);
                    }
                }
            }
        }
        return ids;
    }

    // One SmolLM2 layer over the prefix: the cameras' and the prompt's rows see each other (prefix_bias), the state's
    // row sees them and itself (cache_bias). The expert reads only each layer's keys and values, so the last layer
    // stops there.
    Value prefix_layer(Graph& g, int64_t l, Value h, Value positions, Value inv_freq, Value prefix_bias,
                       Value cache_bias, std::vector<std::pair<Value, Value>>& kv) const {
        Graph::Scope s(g, "layers." + std::to_string(l));
        const std::string L = n_.vlm + "layers." + std::to_string(l) + ".";
        const LlamaDims& d = cfg_.vlm;
        const int64_t tokens = g.type(h).shape[0];
        const Value x = g.rms_norm(h, weight(g, L + "input_layernorm.weight"), cfg_.rms_eps);
        const Value k =
            g.rope(g.reshape(g.matmul(x, weight(g, L + "self_attn.k_proj.weight")), {tokens, d.kv_heads, d.head_dim}),
                   positions, inv_freq);
        const Value v =
            g.reshape(g.matmul(x, weight(g, L + "self_attn.v_proj.weight")), {tokens, d.kv_heads, d.head_dim});
        kv.emplace_back(k, v);
        if (l + 1 == d.depth) return h;
        const Value q =
            g.rope(g.reshape(g.matmul(x, weight(g, L + "self_attn.q_proj.weight")), {tokens, d.heads, d.head_dim}),
                   positions, inv_freq);
        AttentionAttrs attrs;
        attrs.causal = false;
        attrs.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(d.head_dim)));
        const Value rows = g.attention(g.slice(q, 0, 0, tokens - 1), k, v, prefix_bias, attrs);
        const Value state = g.attention(g.slice(q, 0, tokens - 1, tokens), k, v, cache_bias, attrs);
        const Value att = g.reshape(g.concat({rows, state}, 0), {tokens, d.heads * d.head_dim});
        h = g.add(h, g.matmul(att, weight(g, L + "self_attn.o_proj.weight")));
        const Value y = g.rms_norm(h, weight(g, L + "post_attention_layernorm.weight"), cfg_.rms_eps);
        return g.add(h,
                     blocks::gated_mlp(g, y, blocks::matmul_by(g, weight(g, L + "mlp.gate_proj.weight")),
                                       blocks::matmul_by(g, weight(g, L + "mlp.up_proj.weight")),
                                       blocks::matmul_by(g, weight(g, L + "mlp.down_proj.weight")), blocks::Act::Silu));
    }

    // The flow time's half of action_time_mlp_in's input: create_sinusoidal_pos_embedding in float64, as float32,
    // one row an action token.
    HostTensor time_rows(float t) const {
        const int64_t width = cfg_.expert.width;
        const int64_t half = width / 2;
        std::vector<float> emb(static_cast<size_t>(width));
        for (int64_t i = 0; i < half; ++i) {
            const double fraction = half > 1 ? static_cast<double>(i) / static_cast<double>(half - 1) : 0.0;
            const double period = cfg_.min_period * std::pow(cfg_.max_period / cfg_.min_period, fraction);
            const double arg = static_cast<double>(t) * (1.0 / period * 2.0 * kPi);
            emb[static_cast<size_t>(i)] = static_cast<float>(std::sin(arg));
            emb[static_cast<size_t>(i + half)] = static_cast<float>(std::cos(arg));
        }
        HostTensor rows(DType::F32, {cfg_.horizon, width});
        for (int64_t r = 0; r < cfg_.horizon; ++r)
            std::copy(emb.begin(), emb.end(), rows.data<float>() + r * width);
        return rows;
    }

    // One flow step: the expert over the noisy actions at time t; returns the velocity [horizon, max_action_dim].
    Value expert(Graph& g, Value x_t, float t, Value positions, Value cross_positions, Value inv_freq, Value cache_bias,
                 const std::vector<std::pair<Value, Value>>& kv,
                 const std::vector<std::pair<Value, Value>>& cross) const {
        const LlamaDims& e = cfg_.expert;
        const int64_t tokens = cfg_.horizon;
        // embed_suffix: action_time_mlp_out(silu(action_time_mlp_in(cat(action_in_proj(x), time))))
        const Value action = linear_bias(g, x_t, n_.top + "action_in_proj.");
        const Value fused =
            linear_bias(g, g.concat({action, g.constant(time_rows(t))}, 1), n_.top + "action_time_mlp_in.");
        Value h = linear_bias(g, g.silu(fused), n_.top + "action_time_mlp_out.");
        AttentionAttrs attrs;
        attrs.causal = false;
        attrs.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(cfg_.vlm.head_dim)));
        AttentionAttrs causal_after = attrs;
        causal_after.after_cache = true;
        causal_after.causal = true;
        for (int64_t l = 0; l < e.depth; ++l) {
            Graph::Scope s(g, "expert." + std::to_string(l));
            const std::string L = n_.expert + "layers." + std::to_string(l) + ".";
            const Value x = g.rms_norm(h, weight(g, L + "input_layernorm.weight"), cfg_.rms_eps);
            const Value q_rows =
                g.reshape(g.matmul(x, weight(g, L + "self_attn.q_proj.weight")), {tokens, e.heads, e.head_dim});
            Value att;
            if (self_layer(l)) {  // the prefix's keys of this layer, then the action tokens', causal
                const Value q = g.rope(q_rows, positions, inv_freq);
                const Value k = g.rope(
                    g.reshape(g.matmul(x, weight(g, L + "self_attn.k_proj.weight")), {tokens, e.kv_heads, e.head_dim}),
                    positions, inv_freq);
                const Value v =
                    g.reshape(g.matmul(x, weight(g, L + "self_attn.v_proj.weight")), {tokens, e.kv_heads, e.head_dim});
                const auto& [pk, pv] = kv[static_cast<size_t>(l)];
                att = g.attention_after_cache(q, pk, pv, k, v, cache_bias, causal_after);
            } else {  // the prefix alone, the queries' positions from 0
                const auto& [ck, cv] = cross[static_cast<size_t>(l)];
                att = g.attention(g.rope(q_rows, cross_positions, inv_freq), ck, cv, cache_bias, attrs);
            }
            h = g.add(
                h, g.matmul(g.reshape(att, {tokens, e.heads * e.head_dim}), weight(g, L + "self_attn.o_proj.weight")));
            const Value y = g.rms_norm(h, weight(g, L + "post_attention_layernorm.weight"), cfg_.rms_eps);
            h = g.add(
                h, blocks::gated_mlp(g, y, blocks::matmul_by(g, weight(g, L + "mlp.gate_proj.weight")),
                                     blocks::matmul_by(g, weight(g, L + "mlp.up_proj.weight")),
                                     blocks::matmul_by(g, weight(g, L + "mlp.down_proj.weight")), blocks::Act::Silu));
        }
        const Value out = g.rms_norm(h, weight(g, n_.expert + "norm.weight"), cfg_.rms_eps);
        return linear_bias(g, out, n_.top + "action_out_proj.");
    }

    Config cfg_;
    PolicySpec spec_;
    std::unique_ptr<SafetensorsWeights> weights_;
    Names n_;
    int64_t side_ = 0;          // patches a side
    int64_t patches_ = 0;       // a camera's patches
    int64_t group_ = 0;         // patches a token
    int64_t image_tokens_ = 0;  // a camera's tokens
    int64_t vocab_ = 0;
    float embed_scale_ = 1.0f;
};

}  // namespace

std::unique_ptr<Policy> load(const std::filesystem::path& dir, const nlohmann::json& config) {
    Config cfg = parse_config(config, lerobot::feature_order(dir));
    lerobot::Processors p = lerobot::read_processors(
        dir, cfg.state_dim, cfg.action_dim, cfg.prompt_tokens, [](const std::string& name, const nlohmann::json&) {
            return name == "smolvla_new_line_processor";  // the prompt's newline (prompt())
        });
    cfg.state_norm = std::move(p.state);
    cfg.action_norm = std::move(p.action);
    if (!std::filesystem::exists(dir / "tokenizer.json")) {
        fail("smolvla: ", (dir / "tokenizer.json").string(), " is missing; the policy reads the tokenizer of ",
             cfg.vlm_name);
    }
    PolicySpec spec;
    spec.arch = "smolvla";
    spec.id = cfg::model_id(dir);
    spec.cameras = cfg.cameras;
    spec.state_dim = cfg.state_dim;
    spec.action_dim = cfg.action_dim;
    spec.horizon = cfg.horizon;
    spec.noise_dim = cfg.max_action_dim;
    spec.denoise_steps = cfg.steps;
    spec.any_camera_size = true;
    return std::make_unique<SmolVlaPolicy>(std::move(cfg), std::move(spec), SafetensorsWeights::open_dir(dir));
}

}  // namespace xs::smolvla
