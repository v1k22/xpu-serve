// Muse Glimmer 1.5 config, model graph, HF vs GGUF interleaved-RoPE parity, DFlash 2 GGUF import, and Hub selection.
#include <doctest/doctest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "backend/backend.h"
#include "backend/cpu_ref/cpu_backend.h"
#include "convert/gguf/gguf_import.h"
#include "convert/import_test_util.h"
#include "hub/select.h"
#include "io/gguf_test_util.h"
#include "io/safetensors_writer.h"
#include "model/parity_util.h"
#include "models/muse_glimmer/muse_glimmer.h"
#include "test_support.h"

namespace {

using nlohmann::json;
namespace fs = std::filesystem;

struct TinySpec {
    int64_t vocab = 64;
    int64_t hidden = 32;
    int64_t ffn = 48;
    int64_t layers = 4;  // 3 sliding + 1 full NoPE (matches 3:1 Muse Glimmer pattern)
    int64_t heads = 4;
    int64_t kv_heads = 2;
    int64_t head_dim = 8;
    int64_t window = 4;
    float rms_eps = 1e-5f;
    float post_eps = 1e-8f;
    float qk_scale = 3.87f;
    float out_mult = 0.25f;
    float softcap = 20.0f;
    float rope_theta = 500000.0f;
};

// Same _unpermute_for_rope transform llama.cpp's conversion/muse_glimmer.py applies to q_proj and k_proj.
std::vector<float> unpermute_for_rope(const std::vector<float>& w, int64_t heads, int64_t head_dim, int64_t in_dim) {
    const int64_t half = head_dim / 2;
    std::vector<float> out(w.size());
    for (int64_t h = 0; h < heads; ++h) {
        for (int64_t i = 0; i < half; ++i) {
            for (int64_t c = 0; c < in_dim; ++c) {
                const int64_t src_even = (h * head_dim + i) * in_dim + c;
                const int64_t src_odd = (h * head_dim + half + i) * in_dim + c;
                const int64_t dst_even = (h * head_dim + 2 * i) * in_dim + c;
                const int64_t dst_odd = (h * head_dim + 2 * i + 1) * in_dim + c;
                out[static_cast<size_t>(dst_even)] = w[static_cast<size_t>(src_even)];
                out[static_cast<size_t>(dst_odd)] = w[static_cast<size_t>(src_odd)];
            }
        }
    }
    return out;
}

std::vector<float> rand_vec(std::mt19937& rng, int64_t n, float scale = 0.2f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(static_cast<size_t>(n));
    for (float& x : v) x = dist(rng);
    return v;
}

std::vector<float> add_one(const std::vector<float>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = v[i] + 1.0f;
    return out;
}

// Writes BOTH an HF checkpoint dir and an equivalent llama.cpp GGUF file from the same random weights.
void write_hf_and_gguf(const TinySpec& s, const fs::path& hf_dir, const fs::path& gguf_path) {
    fs::create_directories(hf_dir);
    std::mt19937 rng(42);

    json text_cfg = {
        {"model_type", "muse_glimmer_text"},
        {"vocab_size", s.vocab},
        {"hidden_size", s.hidden},
        {"intermediate_size", s.ffn},
        {"num_hidden_layers", s.layers},
        {"num_attention_heads", s.heads},
        {"num_key_value_heads", s.kv_heads},
        {"head_dim", s.head_dim},
        {"max_position_embeddings", 256},
        {"sliding_window", s.window},
        {"layer_types", {"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"}},
        {"layer_rope_theta", {s.rope_theta, s.rope_theta, s.rope_theta, 0}},
        {"rope_parameters", {{"rope_theta", s.rope_theta}, {"rope_type", "default"}}},
        {"rms_norm_eps", s.rms_eps},
        {"post_norm_eps", s.post_eps},
        {"qk_scale_factor", s.qk_scale},
        {"output_multiplier", s.out_mult},
        {"final_logit_softcapping", s.softcap},
        {"hidden_activation", "silu"},
        {"attention_bias", false},
        {"tie_word_embeddings", false},
        {"bos_token_id", 0},
        {"eos_token_id", 1},
    };
    json root_cfg = {
        {"architectures", {"MuseGlimmerForConditionalGeneration"}},
        {"model_type", "muse_glimmer"},
        {"text_config", text_cfg},
    };
    {
        std::ofstream out(hf_dir / "config.json");
        out << root_cfg.dump(2);
    }

    xs::test::GgufWriter gw;
    gw.string("general.architecture", "muse-glimmer")
        .string("general.type", "model")
        .string("general.name", "tiny-muse-glimmer")
        .u32("general.quantization_version", 2)
        .u32("muse-glimmer.block_count", static_cast<uint32_t>(s.layers))
        .u32("muse-glimmer.context_length", 256)
        .u32("muse-glimmer.embedding_length", static_cast<uint32_t>(s.hidden))
        .u32("muse-glimmer.feed_forward_length", static_cast<uint32_t>(s.ffn))
        .u32("muse-glimmer.attention.head_count", static_cast<uint32_t>(s.heads))
        .u32("muse-glimmer.attention.head_count_kv", static_cast<uint32_t>(s.kv_heads))
        .u32("muse-glimmer.attention.key_length", static_cast<uint32_t>(s.head_dim))
        .u32("muse-glimmer.attention.value_length", static_cast<uint32_t>(s.head_dim))
        .f32("muse-glimmer.rope.freq_base", s.rope_theta)
        .f32("muse-glimmer.attention.layer_norm_rms_epsilon", s.rms_eps)
        .f32("muse-glimmer.final_logit_softcapping", s.softcap)
        .f32("muse-glimmer.logit_scale", s.out_mult)
        .u32("muse-glimmer.attention.sliding_window", static_cast<uint32_t>(s.window))
        .bools("muse-glimmer.attention.sliding_window_pattern", {true, true, true, false})
        .string("tokenizer.ggml.model", "gpt2")
        .string("tokenizer.ggml.pre", "inkling2")
        .u32("tokenizer.ggml.bos_token_id", 0)
        .u32("tokenizer.ggml.eos_token_id", 1)
        .u32("tokenizer.ggml.eot_token_id", 2)
        .string("tokenizer.chat_template", "{{ messages[0]['content'] }}");

    std::vector<std::string> toks(static_cast<size_t>(s.vocab));
    std::vector<int32_t> ttypes(static_cast<size_t>(s.vocab), 1);
    toks[0] = "<|begin_of_text|>";
    ttypes[0] = 3;
    toks[1] = "<|end_of_text|>";
    ttypes[1] = 3;
    toks[2] = "<|eot|>";
    ttypes[2] = 3;
    for (int64_t i = 3; i < s.vocab; ++i) toks[static_cast<size_t>(i)] = "t" + std::to_string(i);
    gw.strings("tokenizer.ggml.tokens", toks).i32s("tokenizer.ggml.token_type", ttypes).strings("tokenizer.ggml.merges", {});

    std::vector<xs::OutUnit> st_units;
    auto add_st = [&](const std::string& name, const xs::Dims& shape, const std::vector<float>& vals) {
        auto copy = std::make_shared<std::vector<float>>(vals);
        xs::OutUnit u;
        u.tensors = {xs::OutTensor{name, xs::DType::F32, shape}};
        u.write = [copy](std::ostream& os) {
            os.write(reinterpret_cast<const char*>(copy->data()),
                     static_cast<std::streamsize>(copy->size() * sizeof(float)));
        };
        st_units.push_back(std::move(u));
    };

    const auto emb = rand_vec(rng, s.vocab * s.hidden);
    const auto head = rand_vec(rng, s.vocab * s.hidden);
    const auto norm = add_one(rand_vec(rng, s.hidden, 0.1f));
    add_st("model.language_model.embed_tokens.weight", {s.vocab, s.hidden}, emb);
    add_st("lm_head.weight", {s.vocab, s.hidden}, head);
    add_st("model.language_model.norm.weight", {s.hidden}, norm);
    gw.f32_tensor("token_embd.weight", {s.hidden, s.vocab}, emb);
    gw.f32_tensor("output.weight", {s.hidden, s.vocab}, head);
    gw.f32_tensor("output_norm.weight", {s.hidden}, norm);

    const int64_t qdim = s.heads * s.head_dim;
    const int64_t kvdim = s.kv_heads * s.head_dim;
    const std::vector<float> qnorm_vec(static_cast<size_t>(s.head_dim), s.qk_scale);
    const std::vector<float> knorm_vec(static_cast<size_t>(s.head_dim), 1.0f);

    for (int64_t i = 0; i < s.layers; ++i) {
        const std::string pfx = "model.language_model.layers." + std::to_string(i) + ".";
        const std::string blk = "blk." + std::to_string(i) + ".";
        const auto in_norm = rand_vec(rng, s.hidden, 0.1f);
        const auto post_attn = rand_vec(rng, s.hidden, 0.1f);
        const auto pre_ffn = rand_vec(rng, s.hidden, 0.1f);
        const auto post_ffn = rand_vec(rng, s.hidden, 0.1f);
        const auto wq = rand_vec(rng, qdim * s.hidden);
        const auto wk = rand_vec(rng, kvdim * s.hidden);
        const auto wv = rand_vec(rng, kvdim * s.hidden);
        const auto wg = rand_vec(rng, qdim * s.hidden);
        const auto wo = rand_vec(rng, s.hidden * qdim);
        const auto fgate = rand_vec(rng, s.ffn * s.hidden);
        const auto fup = rand_vec(rng, s.ffn * s.hidden);
        const auto fdown = rand_vec(rng, s.hidden * s.ffn);

        add_st(pfx + "input_layernorm.weight", {s.hidden}, in_norm);
        add_st(pfx + "post_attention_layernorm.weight", {s.hidden}, post_attn);
        add_st(pfx + "pre_feedforward_layernorm.weight", {s.hidden}, pre_ffn);
        add_st(pfx + "post_feedforward_layernorm.weight", {s.hidden}, post_ffn);
        add_st(pfx + "self_attn.q_proj.weight", {qdim, s.hidden}, wq);
        add_st(pfx + "self_attn.k_proj.weight", {kvdim, s.hidden}, wk);
        add_st(pfx + "self_attn.v_proj.weight", {kvdim, s.hidden}, wv);
        add_st(pfx + "self_attn.gate_proj.weight", {qdim, s.hidden}, wg);
        add_st(pfx + "self_attn.o_proj.weight", {s.hidden, qdim}, wo);
        add_st(pfx + "mlp.gate_proj.weight", {s.ffn, s.hidden}, fgate);
        add_st(pfx + "mlp.up_proj.weight", {s.ffn, s.hidden}, fup);
        add_st(pfx + "mlp.down_proj.weight", {s.hidden, s.ffn}, fdown);

        // GGUF converter shifts sandwich norms by +1 and unpermutes Q/K for interleaved RoPE.
        gw.f32_tensor(blk + "attn_norm.weight", {s.hidden}, add_one(in_norm));
        gw.f32_tensor(blk + "post_attention_norm.weight", {s.hidden}, add_one(post_attn));
        gw.f32_tensor(blk + "ffn_norm.weight", {s.hidden}, add_one(pre_ffn));
        gw.f32_tensor(blk + "post_ffw_norm.weight", {s.hidden}, add_one(post_ffn));
        gw.f32_tensor(blk + "attn_q.weight", {s.hidden, qdim}, unpermute_for_rope(wq, s.heads, s.head_dim, s.hidden));
        gw.f32_tensor(blk + "attn_k.weight", {s.hidden, kvdim}, unpermute_for_rope(wk, s.kv_heads, s.head_dim, s.hidden));
        gw.f32_tensor(blk + "attn_v.weight", {s.hidden, kvdim}, wv);
        gw.f32_tensor(blk + "attn_gate.weight", {s.hidden, qdim}, wg);
        gw.f32_tensor(blk + "attn_output.weight", {qdim, s.hidden}, wo);
        gw.f32_tensor(blk + "attn_q_norm.weight", {s.head_dim}, qnorm_vec);
        gw.f32_tensor(blk + "attn_k_norm.weight", {s.head_dim}, knorm_vec);
        gw.f32_tensor(blk + "ffn_gate.weight", {s.hidden, s.ffn}, fgate);
        gw.f32_tensor(blk + "ffn_up.weight", {s.hidden, s.ffn}, fup);
        gw.f32_tensor(blk + "ffn_down.weight", {s.ffn, s.hidden}, fdown);
    }

    xs::write_safetensors(hf_dir / "model.safetensors", st_units, {{"format", "pt"}});
    const std::string gbytes = gw.bytes();
    std::ofstream gout(gguf_path, std::ios::binary);
    gout.write(gbytes.data(), static_cast<std::streamsize>(gbytes.size()));
}

void write_dflash2_gguf(const TinySpec& s, const fs::path& gguf_path) {
    std::mt19937 rng(99);
    const int64_t d_layers = 2;
    const int64_t d_kv = 2;
    const int64_t conv_k = 2;
    const int64_t conv_g = 4;
    const int64_t groups = s.hidden / conv_g;
    const int64_t conv_proj_rows = 2 * conv_k * groups;
    const int64_t sel_rank = 8;
    const int64_t top_k = 4;
    const int64_t block_size = 4;
    const int64_t qdim = s.heads * s.head_dim;
    const int64_t kvdim = d_kv * s.head_dim;

    xs::test::GgufWriter gw;
    gw.string("general.architecture", "dflash")
        .string("general.type", "model")
        .string("general.name", "tiny-muse-glimmer-assistant")
        .u32("general.quantization_version", 2)
        .u32("dflash.block_count", static_cast<uint32_t>(d_layers))
        .u32("dflash.context_length", 256)
        .u32("dflash.embedding_length", static_cast<uint32_t>(s.hidden))
        .u32("dflash.feed_forward_length", static_cast<uint32_t>(s.ffn))
        .u32("dflash.attention.head_count", static_cast<uint32_t>(s.heads))
        .u32("dflash.attention.head_count_kv", static_cast<uint32_t>(d_kv))
        .u32("dflash.attention.key_length", static_cast<uint32_t>(s.head_dim))
        .u32("dflash.attention.value_length", static_cast<uint32_t>(s.head_dim))
        .boolean("dflash.attention.causal", false)
        .f32("dflash.rope.freq_base", s.rope_theta)
        .f32("dflash.attention.layer_norm_rms_epsilon", s.rms_eps)
        .u32("dflash.block_size", static_cast<uint32_t>(block_size))
        .u32("dflash.conv_kernel_size", static_cast<uint32_t>(conv_k))
        .u32("dflash.conv_group_size", static_cast<uint32_t>(conv_g))
        .u32("dflash.selector_rank", static_cast<uint32_t>(sel_rank))
        .u32("dflash.selector_top_k", static_cast<uint32_t>(top_k))
        // 1-based layer-input indices [2, 4] -> 0-based target_layer_ids [1, 3].
        .i32s("dflash.target_layers", {2, 4})
        .u32("dflash.attention.sliding_window", static_cast<uint32_t>(s.window))
        .bools("dflash.attention.sliding_window_pattern", {true, true})
        .u32("tokenizer.ggml.mask_token_id", 63);

    gw.f32_tensor("fc.weight", {2 * s.hidden, s.hidden}, rand_vec(rng, 2 * s.hidden * s.hidden));
    gw.f32_tensor("enc.output_norm.weight", {s.hidden}, add_one(rand_vec(rng, s.hidden, 0.1f)));
    gw.f32_tensor("output_norm.weight", {s.hidden}, add_one(rand_vec(rng, s.hidden, 0.1f)));
    gw.f32_tensor("selector_hidden.weight", {s.hidden, sel_rank}, rand_vec(rng, s.hidden * sel_rank));
    gw.f32_tensor("selector_predecessor.weight", {sel_rank, s.vocab}, rand_vec(rng, s.vocab * sel_rank));
    gw.f32_tensor("selector_successor.weight", {sel_rank, s.vocab}, rand_vec(rng, s.vocab * sel_rank));

    for (int64_t i = 0; i < d_layers; ++i) {
        const std::string blk = "blk." + std::to_string(i) + ".";
        gw.f32_tensor(blk + "attn_norm.weight", {s.hidden}, add_one(rand_vec(rng, s.hidden, 0.1f)));
        gw.f32_tensor(blk + "ffn_norm.weight", {s.hidden}, add_one(rand_vec(rng, s.hidden, 0.1f)));
        gw.f32_tensor(blk + "attn_q.weight", {s.hidden, qdim}, rand_vec(rng, qdim * s.hidden));
        gw.f32_tensor(blk + "attn_k.weight", {s.hidden, kvdim}, rand_vec(rng, kvdim * s.hidden));
        gw.f32_tensor(blk + "attn_v.weight", {s.hidden, kvdim}, rand_vec(rng, kvdim * s.hidden));
        gw.f32_tensor(blk + "attn_output.weight", {qdim, s.hidden}, rand_vec(rng, s.hidden * qdim));
        gw.f32_tensor(blk + "attn_q_norm.weight", {s.head_dim}, add_one(rand_vec(rng, s.head_dim, 0.1f)));
        gw.f32_tensor(blk + "attn_k_norm.weight", {s.head_dim}, add_one(rand_vec(rng, s.head_dim, 0.1f)));
        gw.f32_tensor(blk + "ffn_gate.weight", {s.hidden, s.ffn}, rand_vec(rng, s.ffn * s.hidden));
        gw.f32_tensor(blk + "ffn_up.weight", {s.hidden, s.ffn}, rand_vec(rng, s.ffn * s.hidden));
        gw.f32_tensor(blk + "ffn_down.weight", {s.ffn, s.hidden}, rand_vec(rng, s.hidden * s.ffn));
        gw.f32_tensor(blk + "attn_conv_base", {s.hidden, conv_k, 2}, rand_vec(rng, 2 * conv_k * s.hidden));
        gw.f32_tensor(blk + "attn_conv_proj.weight", {s.hidden, conv_proj_rows}, rand_vec(rng, conv_proj_rows * s.hidden));
        gw.f32_tensor(blk + "ffn_conv_base", {s.hidden, conv_k, 2}, rand_vec(rng, 2 * conv_k * s.hidden));
        gw.f32_tensor(blk + "ffn_conv_proj.weight", {s.hidden, conv_proj_rows}, rand_vec(rng, conv_proj_rows * s.hidden));
    }

    const std::string gbytes = gw.bytes();
    std::ofstream gout(gguf_path, std::ios::binary);
    gout.write(gbytes.data(), static_cast<std::streamsize>(gbytes.size()));
}

}  // namespace

TEST_CASE("muse_glimmer: HF checkpoint vs GGUF import parity + DFlash 2 drafter") {
    const fs::path base = fs::temp_directory_path() / "xs_muse_glimmer_test";
    fs::remove_all(base);
    fs::create_directories(base);
    struct Cleanup {
        fs::path p;
        ~Cleanup() { fs::remove_all(p); }
    } cleanup{base};
    const TinySpec s;
    const fs::path hf_dir = base / "hf";
    const fs::path model_gguf = base / "Muse-Glimmer-1.5-tiny.gguf";
    const fs::path drafter_gguf = base / "dflash-Muse-Glimmer-1.5-tiny.gguf";
    const fs::path model_pack = base / "pack_model";
    const fs::path drafter_pack = base / "pack_drafter";

    write_hf_and_gguf(s, hf_dir, model_gguf);
    write_dflash2_gguf(s, drafter_gguf);

    xs::test::import_into(model_gguf, model_pack);
    xs::test::import_into(drafter_gguf, drafter_pack);

    // 1. HF (rotate_half) vs GGUF pack (interleaved RoPE + undone +1 shift + derived QK scale) must produce identical logits.
    const auto hf_model = xs::load_model(hf_dir);
    const auto gguf_model = xs::load_model(model_pack);
    const std::vector<int32_t> prompt{0, 5, 12, 23, 7, 19};
    const std::vector<int32_t> steps{11, 31, 4};

    const auto hf_logits = xs::test::step_logits(*hf_model, prompt, steps);
    const auto gguf_logits = xs::test::step_logits(*gguf_model, prompt, steps);
    REQUIRE(hf_logits.size() == gguf_logits.size());
    for (size_t i = 0; i < hf_logits.size(); ++i) {
        const auto cmp = xs::test::compare(gguf_logits[i], hf_logits[i]);
        CHECK(cmp.cosine > 0.999999);
        CHECK(cmp.max_abs < 1e-4);
        CHECK(cmp.argmax_ours == cmp.argmax_ref);
    }

    // 2. Load GGUF pack with the GGUF-imported DFlash 2 drafter and verify prefill + draft execution.
    xs::LoadOptions spec_opts;
    spec_opts.speculation = true;
    spec_opts.drafter = drafter_pack;
    spec_opts.draft_shortlist = 0;
    const auto spec_model = xs::load_model(model_pack, spec_opts);
    REQUIRE(spec_model->speculation() != nullptr);
    CHECK(spec_model->speculation()->drafter_name() == "dflash2");
    REQUIRE(spec_model->speculation()->block() != nullptr);
    CHECK(spec_model->speculation()->block()->block_drafts() == 3);

    const xs::graph::Graph* progs[] = {&spec_model->graph(), &spec_model->speculation()->prefill_graph(),
                                       &spec_model->speculation()->verify_graph(),
                                       &spec_model->speculation()->draft_graph()};
    const auto cpu = xs::make_cpu_ref_backend();
    const auto sess = cpu->compile(progs, spec_model->weights(), xs::test::f32_session());
    xs::TensorMap in, out;
    spec_model->prepare_inputs(prompt, 0, {}, in);
    sess->run(1, in, out);  // prefill + append drafter context
    const auto& plog = out.at("logits");
    const auto cmp_pf = xs::test::compare({plog.data<float>(), static_cast<size_t>(plog.numel())}, hf_logits[0]);
    CHECK(cmp_pf.max_abs < 1e-4);

    xs::TensorMap din, dout;
    spec_model->speculation()->block()->prepare_block(cmp_pf.argmax_ours, static_cast<int64_t>(prompt.size()), din);
    sess->run(3, din, dout);  // DFlash 2 block draft
    REQUIRE(dout.contains("candidates"));
    REQUIRE(dout.contains("scores"));
    CHECK(dout.at("candidates").shape() == (xs::Dims{3, 4}));
    CHECK(dout.at("scores").shape() == (xs::Dims{3, 4, 4}));

    // 3. SYCL parity when a SYCL backend is available.
#ifdef XS_HAVE_SYCL
    const auto sycl = xs::make_backend("sycl");
    const auto sycl_logits = xs::test::step_logits(*sycl, *gguf_model, xs::test::f32_session(), prompt, steps);
    for (size_t i = 0; i < sycl_logits.size(); ++i) {
        const auto cmp = xs::test::compare(sycl_logits[i], gguf_logits[i]);
        CHECK(cmp.cosine > 0.9999);
        CHECK(cmp.max_abs < 1e-3);
        CHECK(cmp.argmax_ours == cmp.argmax_ref);
    }
#endif
}

TEST_CASE("hub select: dflash-* GGUF drafters are separated from main models and selected by FileRole::Drafter") {
    xs::hub::RepoListing l;
    l.repo = "unsloth/Muse-Glimmer-1.5-30B-GGUF";
    l.files = {
        {"Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", 1000, "", ""},
        {"Muse-Glimmer-1.5-30B-Q8_0.gguf", 2000, "", ""},
        {"Muse-Glimmer-1.5-30B-NVFP4.gguf", 1100, "", ""},
        {"dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", 200, "", ""},
        {"dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf", 300, "", ""},
        {"dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf", 200, "", ""},
        {"mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", 400, "", ""},
    };
    // Main model selection ignores dflash-*.gguf and mmproj-*.gguf.
    const auto m_q4 = xs::hub::select_files(l, xs::hub::parse_hub_spec("unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL"),
                                            xs::hub::FileRole::Model);
    CHECK(m_q4.gguf == "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf");
    const auto m_def = xs::hub::select_files(l, xs::hub::parse_hub_spec("unsloth/Muse-Glimmer-1.5-30B-GGUF"),
                                             xs::hub::FileRole::Model);
    CHECK(m_def.gguf == "Muse-Glimmer-1.5-30B-Q8_0.gguf");
    // Drafter selection picks dflash-*.gguf (Q8_0 by default, or explicit quant).
    const auto d_def = xs::hub::select_files(l, xs::hub::parse_hub_spec("unsloth/Muse-Glimmer-1.5-30B-GGUF"),
                                             xs::hub::FileRole::Drafter);
    CHECK(d_def.gguf == "dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf");
    const auto d_q4 = xs::hub::select_files(l, xs::hub::parse_hub_spec("unsloth/Muse-Glimmer-1.5-30B-GGUF:Q4_K_M"),
                                            xs::hub::FileRole::Drafter);
    CHECK(d_q4.gguf == "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf");
    const auto d_nv = xs::hub::select_files(l, xs::hub::parse_hub_spec("unsloth/Muse-Glimmer-1.5-30B-GGUF:NVFP4"),
                                            xs::hub::FileRole::Drafter);
    CHECK(d_nv.gguf == "dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf");
}
