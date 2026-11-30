// A Qwen-Image 2.1 pipeline from GGUF files (gguf_import::import_image_gguf): a tiny DiT written as unsloth's files are
// (no metadata, ComfyUI's names, gate and up fused, txt_in and img_in in BF16, matrices in Q8_0) and a tiny Qwen3-VL
// text decoder's file (qwen3vl, Q8_0), beside a base pipeline's configs. The pack's denoiser gives the velocity of
// the twin checkpoint its blocks decode to, its text encoder the twin's rows, on cpu-ref; the rest of the pipeline
// comes from the base; refusals by name. Planted: gate and up taken in each other's place.

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <random>

#include <nlohmann/json.hpp>

#include "backend/backend.h"
#include "backend/cpu_ref/cpu_backend.h"
#include "convert/gguf/gguf_import.h"
#include "io/gguf_test_util.h"
#include "io/safetensors.h"
#include "io/safetensors_writer.h"
#include "models/image_model.h"
#include "models/qwen_image/qwen_image.h"
#include "util/error.h"
#include "util/half.h"

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;
using xs::test::GgufWriter;

constexpr int64_t kD = 64, kHeads = 2, kHeadDim = 32, kCh = 16, kCtx = 64, kFfn = 192, kLayers = 2;
constexpr int64_t kVocab = 96, kTeLayers = 2, kTeHeads = 4, kTeKv = 2, kTeHeadDim = 16, kTeFfn = 128;

void write_json(const fs::path& p, const Json& j) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << j.dump(1);
}

// The base pipeline: its configs, and placeholder files where its other components' would be.
void write_base(const fs::path& dir) {
    write_json(dir / "model_index.json",
               Json::parse(R"({"_class_name": "QwenImage21Pipeline", "processor": ["transformers", "Qwen3VLProcessor"],
                   "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
                   "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration"],
                   "transformer": ["diffusers", "QwenImage21Transformer2DModel"],
                   "vae": ["diffusers", "AutoencoderKLQwenImage21"]})"));
    Json te = Json::parse(R"({"model_type": "qwen3_vl", "text_config": {"attention_bias": false, "hidden_act": "silu",
        "max_position_embeddings": 4096, "rms_norm_eps": 1e-06, "rope_theta": 5000000,
        "rope_scaling": {"mrope_interleaved": true, "mrope_section": [4, 2, 2], "rope_type": "default"}}})");
    te["text_config"]["hidden_size"] = kCtx;
    te["text_config"]["intermediate_size"] = kTeFfn;
    te["text_config"]["num_hidden_layers"] = kTeLayers;
    te["text_config"]["num_attention_heads"] = kTeHeads;
    te["text_config"]["num_key_value_heads"] = kTeKv;
    te["text_config"]["head_dim"] = kTeHeadDim;
    te["text_config"]["vocab_size"] = kVocab;
    write_json(dir / "text_encoder" / "config.json", te);
    write_json(dir / "transformer" / "config.json", Json{{"_class_name", "QwenImage21Transformer2DModel"},
                                                         {"attention_head_dim", kHeadDim},
                                                         {"axes_dims_rope", {8, 12, 12}},
                                                         {"context_in_dim", kCtx},
                                                         {"in_channels", kCh},
                                                         {"num_attention_heads", kHeads},
                                                         {"num_layers", kLayers},
                                                         {"out_channels", kCh},
                                                         {"patch_size", 1},
                                                         {"mlp_ratio", 3},
                                                         {"eps", 1e-6},
                                                         {"causal_condition", true}});
    Json vae = Json::parse(R"({"_class_name": "AutoencoderKLQwenImage21", "attn_scales": [], "base_dim": 8,
        "decoder_base_dim": 8, "dim_mult": [1, 2, 4, 8, 8], "is_residual": true, "num_res_blocks": 2,
        "out_channels": 4, "temperal_downsample": [false, true, true, true], "z_dim": 16})");
    vae["latents_mean"] = std::vector<double>(16, 0.0);
    vae["latents_std"] = std::vector<double>(16, 1.0);
    write_json(dir / "vae" / "config.json", vae);
    write_json(dir / "scheduler" / "scheduler_config.json",
               Json::parse(R"({"_class_name": "FlowMatchEulerDiscreteScheduler", "use_dynamic_shifting": true,
                   "base_image_seq_len": 256, "max_image_seq_len": 8192, "base_shift": 0.5, "max_shift": 0.9,
                   "shift_terminal": 0.02, "time_shift_type": "exponential"})"));
    // the base's other weights: a tensor each, which nothing here reads
    for (const auto& [folder, file] :
         {std::pair<const char*, const char*>{"vae", "diffusion_pytorch_model.safetensors"},
          {"text_encoder", "model.safetensors"}}) {
        xs::OutUnit u;
        u.tensors = {xs::OutTensor{std::string(folder) + ".placeholder", xs::DType::F32, {2}}};
        u.write = [](std::ostream& out) {
            const float v[2] = {1.0f, 2.0f};
            out.write(reinterpret_cast<const char*>(v), sizeof v);
        };
        xs::write_safetensors(dir / folder / file, {u});
    }
    fs::create_directories(dir / "processor");
    std::ofstream(dir / "processor" / "tokenizer.json") << "{}";
}

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

struct Tensor {
    std::vector<float> values;  // as the twin holds them: what the file's encoding decodes to
    xs::Dims shape;             // row-major
};

// A tensor into both the file (in `type`) and the twin (its decoded values).
class Pair {
public:
    explicit Pair(uint32_t seed) : rng_(seed) {}
    void add(GgufWriter& w, const std::string& file_name, const std::string& twin_name, xs::Dims shape, uint32_t type,
             float scale = 0.2f, float offset = 0.0f) {
        std::uniform_real_distribution<float> u(-scale, scale);
        const int64_t n = xs::numel(shape);
        std::vector<float> v(static_cast<size_t>(n));
        for (float& x : v)
            x = offset + u(rng_);
        std::vector<float> decoded(v.size());
        std::string bytes;
        if (type == xs::test::kGgmlQ8_0) {
            bytes = xs::test::encode_q8_0(v.data(), n, decoded.data());
        } else if (type == xs::test::kGgmlBF16) {
            for (size_t i = 0; i < v.size(); ++i) {
                const uint16_t b = xs::f32_to_bf16(v[i]);
                bytes += xs::test::pod_bytes(b);
                decoded[i] = xs::bf16_to_f32(b);
            }
        } else {
            bytes = xs::test::pod_bytes(v);
            decoded = v;
        }
        std::vector<int64_t> dims(shape.rbegin(), shape.rend());
        w.tensor(file_name, dims, type, bytes);
        twin_[twin_name] = Tensor{decoded, shape};
    }
    std::map<std::string, Tensor>& twin() { return twin_; }

private:
    std::mt19937 rng_;
    std::map<std::string, Tensor> twin_;
};

void write_twin(const fs::path& dir, const std::map<std::string, Tensor>& tensors, const Json& config,
                const std::string& file) {
    std::vector<xs::OutUnit> units;
    for (const auto& [name, t] : tensors) {
        xs::OutUnit u;
        u.tensors = {xs::OutTensor{name, xs::DType::F32, t.shape}};
        const std::vector<float>* v = &t.values;
        u.write = [v](std::ostream& out) {
            out.write(reinterpret_cast<const char*>(v->data()), static_cast<std::streamsize>(v->size() * 4));
        };
        units.push_back(std::move(u));
    }
    fs::create_directories(dir);
    xs::write_safetensors(dir / file, units);
    write_json(dir / "config.json", config);
}

// The DiT's file and its twin.
GgufWriter dit_file(Pair& p, bool swap_gate_up = false) {
    GgufWriter w;
    const std::string m = "model.diffusion_model.";
    using xs::test::kGgmlBF16;
    using xs::test::kGgmlF32;
    using xs::test::kGgmlQ8_0;
    p.add(w, m + "img_in.weight", "img_in.weight", {kD, kCh}, kGgmlBF16);
    p.add(w, m + "txt_in.text_norm.weight", "txt_in.text_norm.weight", {kCtx}, kGgmlBF16, 0.1f);
    p.add(w, m + "txt_in.in_layer.weight", "txt_in.in_layer.weight", {kD, kCtx}, kGgmlBF16);
    p.add(w, m + "txt_in.out_layer.weight", "txt_in.out_layer.weight", {kD, kD}, kGgmlBF16);
    p.add(w, m + "time_text_embed.timestep_embedder.linear_1.weight",
          "time_text_embed.timestep_embedder.linear_1.weight", {kD, 256}, kGgmlQ8_0, 0.1f);
    p.add(w, m + "time_text_embed.timestep_embedder.linear_2.weight",
          "time_text_embed.timestep_embedder.linear_2.weight", {kD, kD}, kGgmlQ8_0);
    p.add(w, m + "modulation.1.weight", "modulation.1.weight", {4 * kD, kD}, kGgmlQ8_0);
    p.add(w, m + "norm_out.linear.weight", "norm_out.linear.weight", {kD, kD}, kGgmlF32);
    p.add(w, m + "proj_out.weight", "proj_out.weight", {kCh, kD}, kGgmlQ8_0);
    for (int64_t l = 0; l < kLayers; ++l) {
        const std::string b = "transformer_blocks." + std::to_string(l) + ".";
        for (const char* q : {"to_q", "to_k", "to_v"}) {
            p.add(w, m + b + "attn." + q + ".weight", b + "attn." + q + ".weight", {kD, kD}, kGgmlQ8_0);
        }
        p.add(w, m + b + "attn.to_out.0.weight", b + "attn.to_out.0.weight", {kD, kD}, kGgmlQ8_0);
        p.add(w, m + b + "attn.norm_q.weight", b + "attn.norm_q.weight", {kHeadDim}, kGgmlF32, 0.1f, 1.0f);
        p.add(w, m + b + "attn.norm_k.weight", b + "attn.norm_k.weight", {kHeadDim}, kGgmlF32, 0.1f, 1.0f);
        p.add(w, m + b + "img_mlp.gate_up.weight", b + "img_mlp.gate_up", {2 * kFfn, kD}, kGgmlQ8_0);
        p.add(w, m + b + "img_mlp.out.weight", b + "img_mlp.out.weight", {kD, kFfn}, kGgmlQ8_0);
        // the twin's gate and up: the fused tensor's halves by rows
        auto& twin = p.twin();
        const Tensor gu = twin.at(b + "img_mlp.gate_up");
        twin.erase(b + "img_mlp.gate_up");
        const auto half = static_cast<size_t>(kFfn * kD);
        Tensor gate{std::vector<float>(gu.values.begin(), gu.values.begin() + static_cast<std::ptrdiff_t>(half)),
                    {kFfn, kD}};
        Tensor up{std::vector<float>(gu.values.begin() + static_cast<std::ptrdiff_t>(half), gu.values.end()),
                  {kFfn, kD}};
        twin[b + "img_mlp.gate_layer.weight"] = swap_gate_up ? up : gate;
        twin[b + "img_mlp.proj.weight"] = swap_gate_up ? gate : up;
    }
    return w;
}

// The text decoder's file (qwen3vl) and its twin.
GgufWriter text_file(Pair& p) {
    GgufWriter w;
    w.string("general.architecture", "qwen3vl").u32("general.quantization_version", 2);
    w.u32("qwen3vl.block_count", kTeLayers).u32("qwen3vl.context_length", 4096);
    w.u32("qwen3vl.embedding_length", kCtx).u32("qwen3vl.feed_forward_length", kTeFfn);
    w.u32("qwen3vl.attention.head_count", kTeHeads).u32("qwen3vl.attention.head_count_kv", kTeKv);
    w.u32("qwen3vl.attention.key_length", kTeHeadDim).u32("qwen3vl.attention.value_length", kTeHeadDim);
    w.f32("qwen3vl.rope.freq_base", 5000000.0f).f32("qwen3vl.attention.layer_norm_rms_epsilon", 1e-6f);
    w.i32s("qwen3vl.rope.dimension_sections", {4, 2, 2, 0}).u32("qwen3vl.n_deepstack_layers", 3);
    using xs::test::kGgmlF32;
    using xs::test::kGgmlQ8_0;
    const std::string m = "model.language_model.";
    p.add(w, "token_embd.weight", m + "embed_tokens.weight", {kVocab, kCtx}, kGgmlQ8_0, 0.5f);
    p.add(w, "output_norm.weight", m + "norm.weight", {kCtx}, kGgmlF32, 0.1f, 1.0f);
    p.add(w, "output.weight", "lm_head.weight", {kVocab, kCtx}, kGgmlQ8_0);
    for (int64_t l = 0; l < kTeLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".", L = m + "layers." + std::to_string(l) + ".";
        p.add(w, b + "attn_q.weight", L + "self_attn.q_proj.weight", {kTeHeads * kTeHeadDim, kCtx}, kGgmlQ8_0);
        p.add(w, b + "attn_k.weight", L + "self_attn.k_proj.weight", {kTeKv * kTeHeadDim, kCtx}, kGgmlQ8_0);
        p.add(w, b + "attn_v.weight", L + "self_attn.v_proj.weight", {kTeKv * kTeHeadDim, kCtx}, kGgmlQ8_0);
        p.add(w, b + "attn_output.weight", L + "self_attn.o_proj.weight", {kCtx, kTeHeads * kTeHeadDim}, kGgmlQ8_0);
        p.add(w, b + "attn_q_norm.weight", L + "self_attn.q_norm.weight", {kTeHeadDim}, kGgmlF32, 0.1f, 1.0f);
        p.add(w, b + "attn_k_norm.weight", L + "self_attn.k_norm.weight", {kTeHeadDim}, kGgmlF32, 0.1f, 1.0f);
        p.add(w, b + "attn_norm.weight", L + "input_layernorm.weight", {kCtx}, kGgmlF32, 0.1f, 1.0f);
        p.add(w, b + "ffn_norm.weight", L + "post_attention_layernorm.weight", {kCtx}, kGgmlF32, 0.1f, 1.0f);
        p.add(w, b + "ffn_gate.weight", L + "mlp.gate_proj.weight", {kTeFfn, kCtx}, kGgmlQ8_0);
        p.add(w, b + "ffn_up.weight", L + "mlp.up_proj.weight", {kTeFfn, kCtx}, kGgmlQ8_0);
        p.add(w, b + "ffn_down.weight", L + "mlp.down_proj.weight", {kCtx, kTeFfn}, kGgmlQ8_0);
    }
    return w;
}

// The prefix and one flow step of a pipeline's denoiser over fixed rows and latents, on cpu-ref.
xs::HostTensor velocity(const xs::ImageModel& model) {
    const auto backend = xs::make_cpu_ref_backend();
    const std::vector<xs::graph::Graph> programs = model.denoiser();
    std::vector<const xs::graph::Graph*> list;
    for (const auto& g : programs)
        list.push_back(&g);
    xs::SessionOptions o;
    o.precision = xs::DType::F32;
    const auto session = backend->compile(list, model.weights(xs::ImageComponent::Denoiser), o);
    std::mt19937 rng(9);
    std::normal_distribution<float> n(0.0f, 1.0f);
    xs::HostTensor rows(xs::DType::F32, {7, kCtx}), latents(xs::DType::F32, {4 * 6, kCh});
    for (float& v : rows.span<float>())
        v = n(rng);
    for (float& v : latents.span<float>())
        v = n(rng);
    xs::TensorMap in, out;
    model.prefix_inputs(rows, in);
    session->run(xs::ImageModel::kPrefixProgram, in, out);
    in.clear();
    out.clear();
    model.step_inputs(96, 64, 7, 0.7f, latents, in);
    session->run(xs::ImageModel::kStepProgram, in, out);
    return out.at("velocity");
}

xs::HostTensor text_rows(const xs::ImageModel& model) {
    const auto backend = xs::make_cpu_ref_backend();
    xs::SessionOptions o;
    o.precision = xs::DType::F32;
    const auto session = backend->compile(model.text_encoder(), model.weights(xs::ImageComponent::TextEncoder), o);
    xs::TensorMap in, out;
    model.text_encoder_inputs(std::vector<int32_t>{3, 17, 42, 5, 88, 1}, in);
    session->run(in, out);
    return out.at("hidden");
}

double max_diff(const xs::HostTensor& a, const xs::HostTensor& b) {
    REQUIRE(a.shape() == b.shape());
    double m = 0;
    for (int64_t i = 0; i < a.numel(); ++i) {
        m = std::max(m, static_cast<double>(std::fabs(a.data<float>()[i] - b.data<float>()[i])));
    }
    return m;
}

struct Dirs {
    fs::path root = fs::temp_directory_path() / "xs_gguf_qwen_image";
    fs::path base = root / "base", dit = root / "dit.gguf", te = root / "te.gguf";
    Dirs() {
        fs::remove_all(root);
        write_base(base);
    }
};

xs::gguf_import::ImportReport import(const Dirs& d, const fs::path& out, bool text = true) {
    xs::gguf_import::ImageImportOptions o;
    o.source = d.dit;
    o.base = d.base;
    o.text_encoder = text ? d.te : fs::path();
    o.output = out;
    return xs::gguf_import::import_image_gguf(o);
}

}  // namespace

TEST_CASE(
    "gguf import of an image pipeline: the DiT's and the text decoder's files as their twins, the rest the base's") {
    const Dirs d;
    Pair dit(21), te(22);
    dit_file(dit).write(d.dit);
    text_file(te).write(d.te);
    const fs::path pack = d.root / "pack";
    const auto report = import(d, pack);
    CHECK(report.architecture == "qwen-image");
    CHECK(fs::exists(pack / "transformer" / "xpu_pack.json"));
    CHECK(fs::exists(pack / "text_encoder" / "xpu_pack.json"));
    for (const char* f : {"model_index.json", "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
                          "processor/tokenizer.json", "scheduler/scheduler_config.json"}) {
        CAPTURE(f);
        CHECK(fs::exists(pack / f));
    }

    // the twin: the base pipeline with the decoded weights
    const fs::path twin = d.root / "twin";
    fs::copy(d.base, twin, fs::copy_options::recursive);
    fs::remove(twin / "text_encoder" / "model.safetensors");
    write_twin(twin / "transformer", dit.twin(), Json::parse(std::ifstream(d.base / "transformer" / "config.json")),
               "diffusion_pytorch_model.safetensors");
    write_twin(twin / "text_encoder", te.twin(), Json::parse(std::ifstream(d.base / "text_encoder" / "config.json")),
               "model.safetensors");
    const auto packed = xs::load_image_model(pack);
    const auto ref = xs::load_image_model(twin);
    const xs::HostTensor v = velocity(*packed);
    CHECK(max_diff(v, velocity(*ref)) < 1e-5);
    CHECK(max_diff(text_rows(*packed), text_rows(*ref)) < 1e-5);

    // planted: a twin with gate and up in each other's place
    const fs::path swapped = d.root / "swapped";
    fs::copy(twin, swapped, fs::copy_options::recursive);
    Pair dit2(21);
    dit_file(dit2, true);
    fs::remove_all(swapped / "transformer");
    write_twin(swapped / "transformer", dit2.twin(), Json::parse(std::ifstream(d.base / "transformer" / "config.json")),
               "diffusion_pytorch_model.safetensors");
    CHECK(max_diff(v, velocity(*xs::load_image_model(swapped))) > 1e-3);

    // without a text decoder's file the base's text encoder comes along
    const fs::path base_te = d.root / "base_te";
    import(d, base_te, false);
    CHECK(read_file(base_te / "text_encoder" / "model.safetensors") ==
          read_file(d.base / "text_encoder" / "model.safetensors"));
}

TEST_CASE("gguf import of an image pipeline: refusals by name") {
    const Dirs d;
    {  // a DiT's file imported alone, as a language model's would be
        Pair p(1);
        dit_file(p).write(d.dit);
        xs::gguf_import::ImportOptions o;
        o.source = d.dit;
        o.output = d.root / "alone";
        CHECK_THROWS_WITH_AS(xs::gguf_import::import_gguf(o), doctest::Contains("--base"), xs::Error);
    }
    Pair te(22);
    text_file(te).write(d.te);
    const auto refused = [&](const GgufWriter& w, const std::string& words, bool text = true) {
        CAPTURE(words);
        w.write(d.dit);
        const fs::path out = d.root / "out";
        fs::remove_all(out);
        CHECK_THROWS_WITH_AS(import(d, out, text), doctest::Contains(words), xs::Error);
    };
    {
        Pair p(1);
        GgufWriter w = dit_file(p);
        w.string("general.architecture", "flux");
        refused(w, "not a file of Qwen-Image 2.1's DiT");
    }
    {
        Pair p(1);
        refused(dit_file(p).drop_tensor("model.diffusion_model.proj_out.weight"), "proj_out.weight");
    }
    {
        Pair p(1);
        GgufWriter w = dit_file(p);
        w.drop_tensor("model.diffusion_model.transformer_blocks.1.img_mlp.out.weight");
        p.add(w, "model.diffusion_model.transformer_blocks.1.img_mlp.out.weight", "x", {kD, kFfn + 32},
              xs::test::kGgmlQ8_0);
        refused(w, "img_mlp.out.weight");
    }
    {
        Pair p(1);
        GgufWriter w = dit_file(p);
        p.add(w, "model.diffusion_model.extra.weight", "y", {kD}, xs::test::kGgmlF32);
        refused(w, "extra.weight");
    }
    Pair p(1);
    const GgufWriter good = dit_file(p);
    Pair t(2);
    text_file(t).drop_value("qwen3vl.block_count").u32("qwen3vl.block_count", 3).write(d.te);
    refused(good, "block_count");
    Pair t2(2);
    text_file(t2).drop_value("general.architecture").string("general.architecture", "qwen3").write(d.te);
    refused(good, "qwen3vl");
    Pair t3(2);
    text_file(t3).u32("qwen3vl.rope.scaling.factor", 2).write(d.te);
    refused(good, "rope.scaling.factor");
}
