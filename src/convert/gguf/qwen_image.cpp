// A Qwen-Image 2.1 pipeline from GGUF files: its denoiser from a file of the DiT (unsloth/Qwen-Image-2.1-GGUF:
// ComfyUI's layout, the one city96's ComfyUI-GGUF reads), its text encoder from a Qwen3-VL text decoder's file
// (llama.cpp's `qwen3vl`, unsloth/Qwen3-VL-8B-Instruct-GGUF) or the release's, and the rest (the VAE, the processor,
// the scheduler, model_index.json) from the release. Each component a pack of its own in the pipeline's layout.
//
// The DiT's file carries no metadata at all: the release's transformer/config.json is its config, every tensor of
// the file checked against the shapes it implies. Names are the release's under "model.diffusion_model."; each
// block's SwiGLU gate and up projections are one tensor, gate rows first, cut back into two by rows; txt_in and img_in
// are BF16, the rest of a quantized file the quantization's formats, norms F32. No value is changed.
//
// The text decoder's file is Qwen3's layout (blk.<i>.attn_q, ...; norms as stored, no transform); its metadata must
// agree with the release's text_config, which stays the config (the vision tower, in llama.cpp's mmproj file, is not
// read: text to image does not run it). Its tokenizer is not read: the pipeline tokenizes with the release's processor.

#include <fstream>
#include <map>

#include "convert/gguf/architecture.h"
#include "convert/gguf/gguf_import.h"
#include "convert/gguf/layout.h"
#include "models/config_util.h"
#include "models/qwen_image/qwen_image.h"
#include "util/error.h"
#include "util/log.h"

namespace xs::gguf_import {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

constexpr const char* kDit = "model.diffusion_model.";

Json read_ordered(const fs::path& path) {
    std::ifstream in(path);
    XS_CHECK(in.good(), "gguf import: cannot read ", path.string());
    return Json::parse(in);
}

// The DiT's file: every tensor's entry from the release's transformer config.
ImportPlan denoiser_plan(const gguf::File& file, const Json& config, const qwen_image::DitConfig& c) {
    XS_CHECK(file.find("general.architecture") == nullptr, "qwen-image: ", file.path().filename().string(),
             " has general.architecture; the DiT's files carry no metadata");
    const int64_t d = c.hidden(), ffn = d * c.mlp_ratio, ch = c.in_channels;
    Layout layout;
    const auto top = [&](const std::string& name, Dims shape) {
        layout.top.emplace(kDit + name, one(std::move(shape), name));
    };
    top("img_in.weight", {d, ch});
    top("txt_in.text_norm.weight", {c.context_dim});
    top("txt_in.in_layer.weight", {d, c.context_dim});
    top("txt_in.out_layer.weight", {d, d});
    top("time_text_embed.timestep_embedder.linear_1.weight", {d, 256});
    top("time_text_embed.timestep_embedder.linear_2.weight", {d, d});
    top("modulation.1.weight", {4 * d, d});
    top("norm_out.linear.weight", {d, d});
    top("proj_out.weight", {ch, d});
    for (int64_t l = 0; l < c.layers; ++l) {
        const std::string b = "transformer_blocks." + std::to_string(l) + ".";
        for (const char* p : {"to_q", "to_k", "to_v"})
            top(b + "attn." + p + ".weight", {d, d});
        top(b + "attn.to_out.0.weight", {d, d});
        top(b + "attn.norm_q.weight", {c.head_dim});
        top(b + "attn.norm_k.weight", {c.head_dim});
        top(b + "img_mlp.out.weight", {d, ffn});
        // gate rows, then up rows (ComfyUI's fused SwiGLU)
        layout.top.emplace(kDit + b + "img_mlp.gate_up.weight", Entry{{2 * ffn, d},
                                                                      {Piece{b + "img_mlp.gate_layer.weight", {ffn, d}},
                                                                       Piece{b + "img_mlp.proj.weight", {ffn, d}}}});
    }
    ImportPlan plan;
    plan.config = config;
    map_tensors(file, "qwen-image", layout, plan);
    return plan;
}

// A Qwen3-VL text decoder's file (qwen3vl): its metadata against the release's text_config, then Qwen3's names.
ImportPlan text_plan(const gguf::File& file, const Json& config, const qwen3::Config& t) {
    const std::string arch(file.get_string("general.architecture"));
    if (arch != "qwen3vl") {
        fail("qwen-image: the text encoder's file is general.architecture '", arch,
             "'; Qwen3-VL's text decoder "
             "(qwen3vl) is");
    }
    refuse_unknown_keys(file, "qwen3vl",
                        {"block_count", "context_length", "embedding_length", "feed_forward_length",
                         "attention.head_count", "attention.head_count_kv", "attention.key_length",
                         "attention.value_length", "attention.layer_norm_rms_epsilon", "rope.freq_base",
                         "rope.dimension_sections", "n_deepstack_layers", "vocab_size"});
    const auto agree = [&](const std::string& key, int64_t expected) {
        const int64_t got = positive(file, "qwen3vl", "qwen3vl." + key);
        XS_CHECK(got == expected, "qwen-image: the text encoder's file has qwen3vl.", key, " ", got,
                 "; the pipeline's text encoder ", expected);
    };
    agree("block_count", t.num_layers);
    agree("embedding_length", t.hidden_size);
    agree("feed_forward_length", t.intermediate_size);
    agree("attention.head_count", t.num_heads);
    agree("attention.head_count_kv", t.num_kv_heads);
    agree("attention.key_length", t.head_dim);
    agree("attention.value_length", t.head_dim);
    const double theta = file.get_float("qwen3vl.rope.freq_base");
    XS_CHECK(theta == t.rope_theta, "qwen-image: the text encoder's file has rope.freq_base ", theta,
             "; the pipeline's text encoder ", t.rope_theta);
    const double eps = static_cast<float>(file.get_float("qwen3vl.attention.layer_norm_rms_epsilon"));
    XS_CHECK(eps == static_cast<float>(t.rms_norm_eps), "qwen-image: the text encoder's file has an RMS norm epsilon ",
             eps, "; the pipeline's text encoder ", t.rms_norm_eps);
    const int64_t d = t.hidden_size, hd = t.head_dim, ffn = t.intermediate_size;
    const int64_t vocab = file.find_tensor("token_embd.weight") != nullptr
                              ? file.find_tensor("token_embd.weight")->shape()[0]
                              : t.vocab_size;
    XS_CHECK(vocab == t.vocab_size, "qwen-image: the text encoder's file has a vocabulary of ", vocab,
             "; the pipeline's text encoder ", t.vocab_size);
    const std::string m = "model.language_model.";
    Layout layout;
    layout.top.emplace("token_embd.weight", one({vocab, d}, m + "embed_tokens.weight"));
    layout.top.emplace("output_norm.weight", one({d}, m + "norm.weight"));
    layout.top.emplace("output.weight", one({vocab, d}, "lm_head.weight"));
    layout.block_kind = [](int64_t) { return std::string("decoder layer"); };
    for (int64_t l = 0; l < t.num_layers; ++l) {
        const std::string L = m + "layers." + std::to_string(l) + ".";
        Entries e;
        e.emplace("attn_q.weight", one({t.num_heads * hd, d}, L + "self_attn.q_proj.weight"));
        e.emplace("attn_k.weight", one({t.num_kv_heads * hd, d}, L + "self_attn.k_proj.weight"));
        e.emplace("attn_v.weight", one({t.num_kv_heads * hd, d}, L + "self_attn.v_proj.weight"));
        e.emplace("attn_output.weight", one({d, t.num_heads * hd}, L + "self_attn.o_proj.weight"));
        e.emplace("attn_q_norm.weight", one({hd}, L + "self_attn.q_norm.weight"));
        e.emplace("attn_k_norm.weight", one({hd}, L + "self_attn.k_norm.weight"));
        e.emplace("attn_norm.weight", one({d}, L + "input_layernorm.weight"));
        e.emplace("ffn_norm.weight", one({d}, L + "post_attention_layernorm.weight"));
        e.emplace("ffn_gate.weight", one({ffn, d}, L + "mlp.gate_proj.weight"));
        e.emplace("ffn_up.weight", one({ffn, d}, L + "mlp.up_proj.weight"));
        e.emplace("ffn_down.weight", one({d, ffn}, L + "mlp.down_proj.weight"));
        layout.blocks.push_back(std::move(e));
    }
    ImportPlan plan;
    plan.config = config;
    map_tensors(file, "qwen3vl", layout, plan);
    return plan;
}

Json source_of(const gguf::File& f, std::string_view what) {
    Json s;
    s["name"] = f.path().filename().string();
    s["format"] = "gguf";
    s["component"] = std::string(what);
    for (const char* key : {"general.architecture", "general.name", "general.quantized_by"}) {
        if (const gguf::Value* v = f.find(key)) s[key] = std::string(v->as_string());
    }
    return s;
}

// A file of the release into the pack: a hard link when the two share a file system, else a copy. A link is to the
// file itself (a Hugging Face snapshot's files are relative links to its blobs, which a hard link to the link would
// leave dangling).
void place(const fs::path& from, const fs::path& to) {
    fs::create_directories(to.parent_path());
    const fs::path file = fs::canonical(from);
    std::error_code ec;
    fs::create_hard_link(file, to, ec);
    if (ec) fs::copy_file(file, to);
}

void place_folder(const fs::path& from, const fs::path& to) {
    XS_CHECK(fs::is_directory(from), "qwen-image: the pipeline has no ", from.filename().string(), " folder");
    for (const auto& e : fs::recursive_directory_iterator(from)) {
        // lexically: fs::relative follows a snapshot's link to its blob, out of the folder
        if (e.is_regular_file()) place(e.path(), to / e.path().lexically_relative(from));
    }
}

uint64_t folder_bytes(const fs::path& dir) {
    uint64_t n = 0;
    for (const auto& e : fs::recursive_directory_iterator(dir)) {
        if (e.is_regular_file()) n += e.file_size();
    }
    return n;
}

}  // namespace

std::string image_text_encoder_release(const fs::path& base) {
    const Json index = read_ordered(base / "model_index.json");
    return index.value("_class_name", "") == "QwenImage21Pipeline" ? "Qwen/Qwen3-VL-8B-Instruct" : "";
}

bool is_image_text_encoder_file(const gguf::File& file) {
    const gguf::Value* arch = file.find("general.architecture");
    return arch != nullptr && arch->as_string() == "qwen3vl";
}

bool is_image_denoiser_file(const gguf::File& file) {
    return file.find("general.architecture") == nullptr &&
           file.find_tensor(std::string(kDit) + "img_in.weight") != nullptr &&
           file.find_tensor(std::string(kDit) + "transformer_blocks.0.img_mlp.gate_up.weight") != nullptr;
}

ImportReport import_image_gguf(const ImageImportOptions& o) {
    if (fs::exists(o.output) && !fs::is_empty(o.output)) {
        fail("convert: '", o.output.string(), "' exists and is not empty");
    }
    const qwen_image::Config cfg = qwen_image::parse_config(o.base);  // refuses a pipeline this code does not read
    ImportReport report;
    report.architecture = "qwen-image";
    std::map<std::string, FormatShare> formats;
    const auto count = [&](const gguf::File& f) {
        for (const gguf::TensorInfo& t : f.tensors()) {
            FormatShare& s = formats[t.type_name()];
            s.format = t.type_name();
            ++s.tensors;
            s.weights += t.numel();
            s.bytes += t.nbytes;
            ++report.tensors;
            report.weights += t.numel();
        }
    };
    const fs::path partial = o.output;
    {
        const gguf::File dit(o.source);
        check_file(dit);
        XS_CHECK(is_image_denoiser_file(dit), "qwen-image: ", o.source.filename().string(),
                 " is not a file of "
                 "Qwen-Image 2.1's DiT (tensors under ",
                 kDit, ", no metadata)");
        ImportPlan plan = denoiser_plan(dit, read_ordered(o.base / "transformer" / "config.json"), cfg.dit);
        check_plan_coverage({&dit}, plan);
        write_pack(partial / "transformer", plan, source_of(dit, "transformer"), o.converter);
        count(dit);
        report.model_name = o.source.stem().string();
    }
    if (!o.text_encoder.empty()) {
        const gguf::File te(o.text_encoder);
        check_file(te);
        ImportPlan plan = text_plan(te, read_ordered(o.base / "text_encoder" / "config.json"), cfg.text);
        check_plan_coverage({&te}, plan);
        write_pack(partial / "text_encoder", plan, source_of(te, "text_encoder"), o.converter);
        count(te);
    } else {
        place_folder(o.base / "text_encoder", partial / "text_encoder");
    }
    for (const char* folder : {"vae", "scheduler", "processor"})
        place_folder(o.base / folder, partial / folder);
    place(o.base / "model_index.json", partial / "model_index.json");
    for (auto& [name, share] : formats)
        report.formats.push_back(share);
    std::sort(report.formats.begin(), report.formats.end(),
              [](const FormatShare& a, const FormatShare& b) { return a.weights > b.weights; });
    report.output_bytes = folder_bytes(partial);
    log::info("qwen-image: wrote ", partial.string(), " (the denoiser from ", o.source.filename().string(),
              o.text_encoder.empty() ? ", the release's text encoder"
                                     : ", the text encoder from " + o.text_encoder.filename().string(),
              ")");
    return report;
}

}  // namespace xs::gguf_import
