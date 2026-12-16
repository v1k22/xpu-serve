#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <numbers>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend.h"
#include "models/caramel2/caramel2.h"
#include "models/common/blocks.h"
#include "util/error.h"
#include "util/log.h"
#include "util/timer.h"

namespace xs::caramel2 {

namespace {

using graph::Graph;
using graph::kSliceEnd;
using graph::kT;
using graph::Value;

// Programs in the acoustic session (`lm_`). Prefill & ArStep come BEFORE SeedKv so KV slot dtypes are established
// before the unread SeedKv program binds to the same labeled slots.
constexpr size_t kPrefill = 0;
constexpr size_t kArStep = 1;
constexpr size_t kSeedKv = 2;
constexpr size_t kFlowStep = 3;
constexpr size_t kTimeEmbed = 4;

// Clean voice conditioning for non-streaming output (72 Hz 2nd-order Butterworth high-pass + +1 dB 2.7 kHz presence
// peaking EQ + gentle peak ceiling at -1.35 dBFS), matching Caramel-2's mastering curve with zero external tools.
void master_audio(std::vector<float>& audio, int sample_rate) {
    if (audio.empty()) return;
    double max_abs = 0.0;
    for (float v : audio) max_abs = std::max(max_abs, std::fabs(static_cast<double>(v)));
    if (max_abs < 1e-3) return;

    const double sr = static_cast<double>(sample_rate);
    // 1. 2nd-order Butterworth high-pass at 72 Hz (bilinear transform)
    const double k = std::tan(std::numbers::pi * 72.0 / sr);
    const double norm_hp = 1.0 / (1.0 + std::numbers::sqrt2 * k + k * k);
    const double hp_b0 = norm_hp;
    const double hp_b1 = -2.0 * norm_hp;
    const double hp_b2 = norm_hp;
    const double hp_a1 = 2.0 * (k * k - 1.0) * norm_hp;
    const double hp_a2 = (1.0 - std::numbers::sqrt2 * k + k * k) * norm_hp;

    // 2. +1 dB peaking EQ at 2700 Hz, Q = 0.8
    const double w = 2.0 * std::numbers::pi * 2700.0 / sr;
    const double amp = std::pow(10.0, 1.0 / 40.0);
    const double alpha = std::sin(w) / 1.6;
    const double mid = -2.0 * std::cos(w);
    const double eq_a0 = 1.0 + alpha / amp;
    const double eq_b0 = (1.0 + alpha * amp) / eq_a0;
    const double eq_b1 = mid / eq_a0;
    const double eq_b2 = (1.0 - alpha * amp) / eq_a0;
    const double eq_a1 = mid / eq_a0;
    const double eq_a2 = (1.0 - alpha / amp) / eq_a0;

    double h_x1 = 0, h_x2 = 0, h_y1 = 0, h_y2 = 0;
    double e_x1 = 0, e_x2 = 0, e_y1 = 0, e_y2 = 0;
    double peak = 0.0;
    for (float& s : audio) {
        const double x0 = static_cast<double>(s);
        const double y0 = hp_b0 * x0 + hp_b1 * h_x1 + hp_b2 * h_x2 - hp_a1 * h_y1 - hp_a2 * h_y2;
        h_x2 = h_x1;
        h_x1 = x0;
        h_y2 = h_y1;
        h_y1 = y0;

        const double z0 = eq_b0 * y0 + eq_b1 * e_x1 + eq_b2 * e_x2 - eq_a1 * e_y1 - eq_a2 * e_y2;
        e_x2 = e_x1;
        e_x1 = y0;
        e_y2 = e_y1;
        e_y1 = z0;

        s = static_cast<float>(z0);
        peak = std::max(peak, std::fabs(z0));
    }

    // 3. Soft true-peak ceiling (-1.35 dBFS ≈ 0.856)
    const double ceiling = std::pow(10.0, -1.35 / 20.0);
    if (peak > ceiling) {
        const float gain = static_cast<float>(ceiling / peak);
        for (float& s : audio) s *= gain;
    }
}

class Builder {
public:
    Builder(Graph& g, const WeightStore& w) : g_(g), w_(w) {}

    Value w(const std::string& name) { return g_.weight(w_, name); }

    Value linear(Value x, const std::string& prefix, bool has_bias = true) {
        Value y = g_.matmul(x, w(prefix + ".weight"));
        return has_bias ? g_.add(y, w(prefix + ".bias")) : y;
    }

    Value transformer_stack(Value x, Value pos, Value inv_freq, const std::string& prefix,
                            const std::string& kv_prefix, int64_t layers, int64_t heads, int64_t kv_heads,
                            int64_t head_dim, float eps, bool causal, bool kv_cache, int64_t block = 0) {
        for (int64_t i = 0; i < layers; ++i) {
            const std::string lp = prefix + ".layers." + std::to_string(i);
            Graph::Scope sc(g_, lp);

            blocks::AttentionSpec spec;
            spec.heads = heads;
            spec.kv_heads = kv_heads;
            spec.head_dim = head_dim;
            spec.attrs.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_dim)));
            spec.attrs.causal = causal;
            spec.attrs.block = block;
            spec.kv_cache = kv_cache;
            if (kv_cache) spec.kv_label = kv_prefix + "." + std::to_string(i);

            blocks::AttentionParts parts;
            parts.q = blocks::matmul_by(g_, w(lp + ".self_attn.q_proj.weight"));
            parts.k = blocks::matmul_by(g_, w(lp + ".self_attn.k_proj.weight"));
            parts.v = blocks::matmul_by(g_, w(lp + ".self_attn.v_proj.weight"));
            parts.o = blocks::matmul_by(g_, w(lp + ".self_attn.o_proj.weight"));

            const Value an = g_.rms_norm(x, w(lp + ".input_layernorm.weight"), eps);
            x = g_.add(x, blocks::attention(g_, spec, parts, an, pos, inv_freq).out);

            const Value mn = g_.rms_norm(x, w(lp + ".post_attention_layernorm.weight"), eps);
            const Value ff = blocks::gated_mlp(
                g_, mn, blocks::matmul_by(g_, w(lp + ".mlp.gate_proj.weight")),
                blocks::matmul_by(g_, w(lp + ".mlp.up_proj.weight")),
                blocks::matmul_by(g_, w(lp + ".mlp.down_proj.weight")), blocks::Act::Silu);
            x = g_.add(x, ff);
        }
        return g_.rms_norm(x, w(prefix + ".norm.weight"), eps);
    }

private:
    Graph& g_;
    const WeightStore& w_;
};

class Caramel2Model final : public SpeechModel {
public:
    Caramel2Model(Config cfg, SpeechModelSpec spec, CheckpointData data)
        : cfg_(std::move(cfg)), spec_(std::move(spec)), data_(std::move(data)) {}

    const SpeechModelSpec& spec() const override { return spec_; }
    const WeightStore& weights() const override { return *data_.weights; }

    std::vector<Graph> programs() const override {
        return {build_prefill(), build_ar_step(), build_seed_kv(), build_flow_step(), build_time_embed()};
    }

    Graph codec_audio(int64_t rows) const override {
        codec_window_ = rows;
        Graph g;
        Builder b(g, *data_.weights);

        const Value latent = g.input("latent", DType::F32, {rows, cfg_.feat_dim});
        // [rows, 64] -> [1, 64, 1, rows]
        Value x = g.reshape(g.transpose(latent, {1, 0}), {1, cfg_.feat_dim, 1, rows});

        // Entry causal depthwise conv (k=7, pad_left=6, groups=64) + pointwise conv (k=1)
        {
            graph::Conv2dAttrs a;
            a.pad_left = 6;
            a.groups = cfg_.feat_dim;
            x = g.conv2d(x, b.w("voc.in0.w"), b.w("voc.in0.b"), a);
            x = g.conv2d(x, b.w("voc.in1.w"), b.w("voc.in1.b"), {});
        }

        int64_t cur_t = rows;
        for (size_t bi = 0; bi < cfg_.vocoder_rates.size(); ++bi) {
            const std::string bp = "voc.b" + std::to_string(bi);
            const int64_t stride = cfg_.vocoder_rates[bi];
            const int64_t c_out = data_.weights->get(bp + ".up_b").numel();

            // Sample-rate affine conditioning + Snake
            x = g.add(g.mul(x, b.w(bp + ".sr_scale")), b.w(bp + ".sr_bias"));
            x = g.snake(x, b.w(bp + ".up_a.alpha"), b.w(bp + ".up_a.beta"), 1);

            // Polyphase causal transposed conv: [1, C_in, 1, cur_t] -> [1, C_out, 1, cur_t * stride]
            {
                graph::Conv2dAttrs a;
                a.pad_left = 1;
                const Value y = g.conv2d(x, b.w(bp + ".up_w"), Value{}, a);
                const Value shuf = g.transpose(g.reshape(y, {c_out, stride, cur_t}), {0, 2, 1});
                cur_t *= stride;
                x = g.add(g.reshape(shuf, {1, c_out, 1, cur_t}), b.w(bp + ".up_b"));
            }

            // 3 dilated causal residual units (dil = 1, 3, 9)
            constexpr int64_t kDils[3] = {1, 3, 9};
            for (int ri = 0; ri < 3; ++ri) {
                const std::string rp = bp + ".r" + std::to_string(ri);
                const int64_t dil = kDils[ri];
                Value y = g.snake(x, b.w(rp + ".a0.alpha"), b.w(rp + ".a0.beta"), 1);
                graph::Conv2dAttrs a;
                a.pad_left = 6 * dil;
                a.dilation_w = dil;
                a.groups = c_out;
                y = g.conv2d(y, b.w(rp + ".w1"), b.w(rp + ".b1"), a);
                y = g.snake(y, b.w(rp + ".a2.alpha"), b.w(rp + ".a2.beta"), 1);
                y = g.conv2d(y, b.w(rp + ".w3"), b.w(rp + ".b3"), {});
                x = g.add(x, y);
            }
        }

        // Output head: Snake -> causal conv (k=7, pad_left=6) -> tanh
        x = g.snake(x, b.w("voc.out.a.alpha"), b.w("voc.out.a.beta"), 1);
        {
            graph::Conv2dAttrs a;
            a.pad_left = 6;
            x = g.conv2d(x, b.w("voc.out.w"), b.w("voc.out.b"), a);
        }
        x = g.tanh(x);
        g.output("audio", g.reshape(x, {cur_t}));
        g.validate();
        return g;
    }

    // Unused dual-autoregressive hooks (Caramel-2 uses synthesize()).
    std::vector<Graph> reference_encoder() const override { return {}; }
    SpeechRows prompt(const tok::Tokenizer&, std::string_view, std::span<const SpeechVoice>) const override {
        fail("caramel2: uses custom synthesize()");
    }
    void append_frame(SpeechRows&, std::span<const int32_t>) const override {
        fail("caramel2: uses custom synthesize()");
    }
    void backbone_inputs(const SpeechRows&, int64_t, int64_t, TensorMap&) const override {
        fail("caramel2: uses custom synthesize()");
    }
    void predictor_first_inputs(const HostTensor&, int32_t, TensorMap&) const override {
        fail("caramel2: uses custom synthesize()");
    }
    void predictor_next_inputs(int64_t, int32_t, TensorMap&) const override {
        fail("caramel2: uses custom synthesize()");
    }
    void predictor_frame_inputs(const HostTensor&, int32_t, HostTensor, TensorMap&) const override {
        fail("caramel2: uses custom synthesize()");
    }
    void codec_latent_inputs(std::span<const int32_t>, int64_t, int64_t, TensorMap&) const override {
        fail("caramel2: uses custom synthesize()");
    }
    void codec_audio_inputs(const HostTensor&, TensorMap&) const override {
        fail("caramel2: uses custom synthesize()");
    }
    void reference_inputs(size_t, std::span<const float>, const HostTensor*, int64_t, TensorMap&) const override {
        fail("caramel2: uses custom synthesize()");
    }

    SynthesisResult synthesize(Session& session, Session* codec_session, const tok::Tokenizer* tokenizer,
                               std::string_view text, std::string_view voice, std::string_view instructions,
                               double /*speed*/, uint64_t seed, int64_t max_frames,
                               const std::function<bool(std::span<const float>)>& sink) const override {
        XS_CHECK(codec_session != nullptr, "caramel2: codec session is required");
        XS_CHECK(tokenizer != nullptr, "caramel2: tokenizer is required");
        Timer total_clock;
        SynthesisResult res;

        // Resolve voice (supports "default", "caramel-2-female", "caramel-2-male", or "voice:tone")
        std::string vname(voice);
        std::string eff_inst(instructions);
        if (const size_t colon = vname.find(':'); colon != std::string::npos && eff_inst.empty()) {
            eff_inst = vname.substr(colon + 1);
            vname = vname.substr(0, colon);
        }
        std::transform(vname.begin(), vname.end(), vname.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (vname.empty() || vname == "default") vname = data_.default_voice;
        const auto vit = data_.voices.find(vname);
        if (vit == data_.voices.end()) {
            throw SpeechRefused("caramel2: unknown voice '" + vname + "' (available: caramel-2-female, caramel-2-male)");
        }
        const VoicePrefix& vp = vit->second;

        // Tokenize text with optional tone / pause tags
        Timer ts;
        const std::vector<int32_t> text_ids = tokenize_text(*tokenizer, text, eff_inst);
        const int64_t text_len = static_cast<int64_t>(text_ids.size());
        res.text_tokens = text_len;

        const int64_t prefix_len = vp.ref_len + text_len;
        if (prefix_len + 4 >= spec_.max_context) {
            throw SpeechRefused("caramel2: prompt exceeds max_context");
        }
        int64_t cap = std::min<int64_t>(4096, 6 * (text_len - 1) + 10);
        cap = std::min<int64_t>(cap, spec_.max_context - prefix_len - 1);
        if (max_frames > 0) {
            const int64_t max_patches = std::max<int64_t>(1, (max_frames + cfg_.patch_size - 1) / cfg_.patch_size);
            cap = std::min(cap, max_patches);
        }

        // Seed KV cache with voice reference prefix + run text prefill
        session.reset();
        {
            TensorMap in, out;
            in["bk"] = vp.bk;
            in["bv"] = vp.bv;
            in["rk"] = vp.rk;
            in["rv"] = vp.rv;
            session.run(kSeedKv, in, out);
        }

        HostTensor lm_h, pos_mu, cond;
        {
            HostTensor ids_t = HostTensor::from_vector(DType::I32, {text_len}, text_ids);
            HostTensor pos_t(DType::I32, {text_len});
            for (int64_t i = 0; i < text_len; ++i) pos_t.data<int32_t>()[i] = static_cast<int32_t>(vp.ref_len + i);
            TensorMap in, out;
            in["input_ids"] = std::move(ids_t);
            in["positions"] = std::move(pos_t);
            session.run(kPrefill, in, out);
            lm_h = std::move(out.at("lm_h"));
            pos_mu = std::move(out.at("pos_mu"));
            cond = std::move(out.at("cond"));
        }
        res.text_ms = ts.elapsed_ms();

        // Schedule: 7 steps (6 active ODE steps) for low-latency streaming, 16 steps (15 active) for whole-file quality.
        const bool streaming = static_cast<bool>(sink);
        const int n_steps = streaming ? 7 : 16;
        const FlowSchedule& sched = get_schedule(session, n_steps);

        // Box-Muller normal noise generator seeded deterministically
        std::mt19937_64 rng(seed == 0 ? 42ull : seed);
        std::normal_distribution<float> norm_dist(0.0f, 1.0f);

        // Vocoder windowed decoding state (causal halo = 20 latent frames)
        const int64_t halo = spec_.codec_halo;
        const int64_t win_rows = codec_window_;
        const int64_t spf = cfg_.samples_per_frame();
        const int64_t fdim = cfg_.feat_dim;
        const int64_t psize = cfg_.patch_size;
        const int64_t max_chunk_frames = std::max<int64_t>(psize, win_rows - halo);
        const int64_t stream_chunk_frames = std::min<int64_t>(max_chunk_frames, 2 * psize);  // 2 patches = 320 ms

        std::vector<float> latents;  // [emitted_or_buffered_frames, feat_dim]
        int64_t total_frames = 0;
        int64_t decoded_frames = 0;
        bool client_stopped = false;

        const auto run_vocoder = [&](bool flush_all) {
            const int64_t step_limit = streaming ? stream_chunk_frames : max_chunk_frames;
            while (!client_stopped && decoded_frames < total_frames &&
                   (flush_all || total_frames - decoded_frames >= step_limit)) {
                Timer vt;
                const int64_t start = std::max<int64_t>(0, decoded_frames - halo);
                const int64_t stop = std::min<int64_t>(total_frames, start + win_rows);
                HostTensor win(DType::F32, {win_rows, fdim});
                std::fill_n(win.data<float>(), win.numel(), 0.0f);
                const int64_t have = stop - start;
                std::copy_n(latents.data() + start * fdim, have * fdim, win.data<float>());

                TensorMap cin, cout;
                cin["latent"] = std::move(win);
                codec_session->run(0, cin, cout, std::vector<std::string>{"audio"});
                const HostTensor& aud = cout.at("audio");
                const float* ap = aud.data<float>();
                const int64_t skip = (decoded_frames - start) * spf;
                const int64_t take = (stop - decoded_frames) * spf;
                res.decoder_ms += vt.elapsed_ms();

                const size_t prev_sz = res.audio.size();
                res.audio.insert(res.audio.end(), ap + skip, ap + skip + take);
                decoded_frames = stop;
                if (streaming) {
                    if (res.first_audio_ms == 0.0) res.first_audio_ms = total_clock.elapsed_ms();
                    if (!sink(std::span<const float>(res.audio.data() + prev_sz, static_cast<size_t>(take)))) {
                        client_stopped = true;
                    }
                }
                if (!flush_all) break;
            }
        };

        // Autoregressive patch loop: ODE flow matching -> AR step -> causal vocoder
        ts.reset();
        double codec_in_loop_ms = 0.0;
        HostTensor x(DType::F32, {psize, fdim});
        HostTensor w_t(DType::F32, {1, 1});
        HostTensor neg_dt_t(DType::F32, {1, 1});
        HostTensor pos1(DType::I32, {1});

        for (int64_t i = 0; i < cap && !client_stopped; ++i) {
            for (int64_t k = 0; k < psize * fdim; ++k) x.data<float>()[k] = norm_dist(rng);

            for (int j = sched.zero_steps; j < n_steps; ++j) {
                w_t.data<float>()[0] = sched.weights[static_cast<size_t>(j)];
                neg_dt_t.data<float>()[0] = -sched.dts[static_cast<size_t>(j)];
                TensorMap fin, fout;
                fin["x"] = x;
                fin["pos_mu"] = pos_mu;
                fin["cond"] = cond;
                fin["t_emb"] = sched.t_embs[static_cast<size_t>(j)];
                fin["w_s"] = w_t;
                fin["neg_dt"] = neg_dt_t;
                session.run(kFlowStep, fin, fout);
                x = std::move(fout.at("x"));
            }

            // Append generated patch [4, 64] to latent buffer
            latents.insert(latents.end(), x.data<float>(), x.data<float>() + psize * fdim);
            total_frames += psize;
            res.frames = total_frames;

            // Advance base_lm + FSQ + residual_lm + stop head
            pos1.data<int32_t>()[0] = static_cast<int32_t>(prefix_len + i);
            TensorMap ain, aout;
            ain["lm_h"] = std::move(lm_h);
            ain["pred_patch"] = x;
            ain["position"] = pos1;
            session.run(kArStep, ain, aout);

            const float* sl = aout.at("stop_logits").data<float>();
            const bool stop = (i > 2) && (sl[1] > sl[0]);
            lm_h = std::move(aout.at("lm_h"));
            pos_mu = std::move(aout.at("pos_mu"));
            cond = std::move(aout.at("cond"));

            if (streaming) {
                const double before_v = res.decoder_ms;
                run_vocoder(/*flush_all=*/false);
                codec_in_loop_ms += (res.decoder_ms - before_v);
            }
            if (stop) break;
        }
        res.prosody_ms = ts.elapsed_ms() - codec_in_loop_ms;

        // Flush remaining latent frames through the vocoder
        if (!client_stopped) run_vocoder(/*flush_all=*/true);
        if (!streaming) master_audio(res.audio, cfg_.sample_rate);
        return res;
    }

private:
    struct FlowSchedule {
        int zero_steps = 1;
        std::vector<float> dts;
        std::vector<float> weights;
        std::vector<HostTensor> t_embs;  // [1, flow_hidden] per step
    };

    const FlowSchedule& get_schedule(Session& session, int n_steps) const {
        std::lock_guard<std::mutex> lock(sched_mu_);
        auto it = schedules_.find(n_steps);
        if (it != schedules_.end()) return it->second;

        FlowSchedule fs;
        std::vector<float> t_span;
        guidance_schedule(n_steps, t_span, fs.weights, fs.zero_steps);
        fs.dts.resize(static_cast<size_t>(n_steps));
        const int64_t h = cfg_.flow.hidden_size;
        HostTensor sin_t(DType::F32, {n_steps, h});
        for (int i = 0; i < n_steps; ++i) {
            fs.dts[static_cast<size_t>(i)] = t_span[static_cast<size_t>(i)] - t_span[static_cast<size_t>(i + 1)];
            const std::vector<float> emb = sinusoidal_embedding(t_span[static_cast<size_t>(i)], h);
            std::copy_n(emb.data(), h, sin_t.data<float>() + i * h);
        }
        const std::vector<float> emb0 = sinusoidal_embedding(0.0f, h);
        HostTensor sin_dt0 = HostTensor::from_vector(DType::F32, {1, h}, emb0);

        TensorMap in, out;
        in["sin_t"] = std::move(sin_t);
        in["sin_dt0"] = std::move(sin_dt0);
        session.run(kTimeEmbed, in, out);
        const HostTensor& table = out.at("t_embs");
        fs.t_embs.reserve(static_cast<size_t>(n_steps));
        for (int i = 0; i < n_steps; ++i) {
            HostTensor row(DType::F32, {1, h});
            std::copy_n(table.data<float>() + i * h, h, row.data<float>());
            fs.t_embs.push_back(std::move(row));
        }
        return schedules_.emplace(n_steps, std::move(fs)).first->second;
    }

    Graph build_prefill() const {
        Graph g;
        Builder b(g, *data_.weights);
        const auto& bb = cfg_.backbone;
        const Value lm_inv_freq = g.constant(long_rope_inv_freq(bb, bb.head_dim));
        const Value res_inv_freq = bb.residual_no_rope ? Value{} : lm_inv_freq;

        const Value ids = g.input("input_ids", DType::I32, {kT});
        const Value pos = g.input("positions", DType::I32, {kT});
        const Value emb = g.gather(b.w("base_lm.embed_tokens.weight"), ids);

        const Value enc_out = b.transformer_stack(emb, pos, lm_inv_freq, "base_lm", "base_lm", bb.num_layers,
                                                  bb.num_heads, bb.num_kv_heads, bb.head_dim, bb.rms_eps,
                                                  /*causal=*/true, /*kv_cache=*/true);

        const Value zeros = g.scale(enc_out, 0.0f);
        const Value res_in = b.linear(g.concat({enc_out, zeros}, 1), "fusion_concat_proj");
        const Value res_out = b.transformer_stack(res_in, pos, res_inv_freq, "residual_lm", "residual_lm",
                                                  bb.residual_layers, bb.num_heads, bb.num_kv_heads, bb.head_dim,
                                                  bb.rms_eps, /*causal=*/true, /*kv_cache=*/true);

        const Value lm_h = g.slice(enc_out, 0, -1, kSliceEnd);
        const Value res_h = g.slice(res_out, 0, -1, kSliceEnd);
        const Value pos_mu = g.concat({b.linear(lm_h, "lm_to_dit_proj"), b.linear(res_h, "res_to_dit_proj")}, 0);

        HostTensor z_patch(DType::F32, {cfg_.patch_size, cfg_.feat_dim});
        std::fill_n(z_patch.data<float>(), z_patch.numel(), 0.0f);
        const Value cond0 = b.linear(g.constant(std::move(z_patch)), "feat_decoder.estimator.cond_proj");

        g.output("lm_h", lm_h);
        g.output("pos_mu", pos_mu);
        g.output("cond", cond0);
        g.validate();
        return g;
    }

    Graph build_ar_step() const {
        Graph g;
        Builder b(g, *data_.weights);
        const auto& bb = cfg_.backbone;
        const auto& enc = cfg_.encoder;

        const Value lm_inv_freq = g.constant(long_rope_inv_freq(bb, bb.head_dim));
        const Value res_inv_freq = bb.residual_no_rope ? Value{} : lm_inv_freq;
        const Value local_inv_freq = g.constant(long_rope_inv_freq(bb, enc.head_dim));

        const Value lm_h = g.input("lm_h", DType::F32, {kT, bb.hidden_size});
        const Value pred_patch = g.input("pred_patch", DType::F32, {cfg_.patch_size, cfg_.feat_dim});
        const Value pos = g.input("position", DType::I32, {kT});

        // 1. Stop classifier on current lm_h (before advancing with pred_patch)
        const Value stop_h = g.silu(b.linear(lm_h, "stop_proj"));
        const Value stop_logits = b.linear(stop_h, "stop_head", /*has_bias=*/false);

        // 2. PatchEncoder (non-causal 12-layer transformer over [CLS, patch[0..3]])
        const Value hp = b.linear(pred_patch, "feat_encoder.in_proj");
        const Value cls =
            g.constant(blocks::float_values(*data_.weights, "feat_encoder.special_token").reshaped({1, enc.hidden_size}));
        const Value enc_in = g.concat({cls, hp}, 0);
        HostTensor enc_pos_t(DType::I32, {cfg_.patch_size + 1});
        for (int64_t i = 0; i <= cfg_.patch_size; ++i) enc_pos_t.data<int32_t>()[i] = static_cast<int32_t>(i);
        const Value enc_out = b.transformer_stack(enc_in, g.constant(std::move(enc_pos_t)), local_inv_freq,
                                                  "feat_encoder.encoder", "", enc.num_layers, enc.num_heads,
                                                  bb.num_kv_heads, enc.head_dim, bb.rms_eps, /*causal=*/false,
                                                  /*kv_cache=*/false);
        const Value emb_1 = b.linear(g.slice(enc_out, 0, 0, 1), "enc_to_lm_proj");
        // Broadcast [1, H] with [kT, H] (kT=1) so base_lm/residual_lm advance their KV slots by step.tokens = 1.
        const Value emb = g.add(emb_1, g.scale(lm_h, 0.0f));

        // 3. base_lm 1-token step + FSQ bottleneck quantizer
        const Value nlm = b.transformer_stack(emb, pos, lm_inv_freq, "base_lm", "base_lm", bb.num_layers, bb.num_heads,
                                              bb.num_kv_heads, bb.head_dim, bb.rms_eps, /*causal=*/true,
                                              /*kv_cache=*/true);
        const float fsq_s = static_cast<float>(cfg_.fsq_scale);
        const Value fh = g.tanh(b.linear(nlm, "fsq_layer.in_proj"));
        const Value fq = g.scale(g.round(g.scale(fh, fsq_s)), 1.0f / fsq_s);
        const Value nlm_q = b.linear(fq, "fsq_layer.out_proj");

        // 4. residual_lm 1-token step
        const Value rin = b.linear(g.concat({nlm_q, emb}, 1), "fusion_concat_proj");
        const Value nres = b.transformer_stack(rin, pos, res_inv_freq, "residual_lm", "residual_lm",
                                               bb.residual_layers, bb.num_heads, bb.num_kv_heads, bb.head_dim,
                                               bb.rms_eps, /*causal=*/true, /*kv_cache=*/true);

        // 5. Next-step FlowEstimator conditioning (static [1, H] via last-row slice)
        const Value nlm_q1 = g.slice(nlm_q, 0, -1, kSliceEnd);
        const Value nres1 = g.slice(nres, 0, -1, kSliceEnd);
        const Value pos_mu = g.concat({b.linear(nlm_q1, "lm_to_dit_proj"), b.linear(nres1, "res_to_dit_proj")}, 0);
        const Value cond = b.linear(pred_patch, "feat_decoder.estimator.cond_proj");

        g.output("stop_logits", stop_logits);
        g.output("lm_h", nlm_q1);
        g.output("pos_mu", pos_mu);
        g.output("cond", cond);
        g.validate();
        return g;
    }

    Graph build_seed_kv() const {
        Graph g;
        const auto& bb = cfg_.backbone;
        const int64_t H = bb.num_kv_heads;
        const int64_t D = bb.head_dim;

        const Value bk = g.input("bk", DType::F32, {kT, bb.num_layers * H, D});
        const Value bv = g.input("bv", DType::F32, {kT, bb.num_layers * H, D});
        const Value rk = g.input("rk", DType::F32, {kT, bb.residual_layers * H, D});
        const Value rv = g.input("rv", DType::F32, {kT, bb.residual_layers * H, D});

        for (int64_t i = 0; i < bb.num_layers; ++i) {
            const int slot = g.add_kv_slot(H, D, 0, "base_lm." + std::to_string(i));
            g.kv_cache(slot, g.slice(bk, 1, i * H, (i + 1) * H), g.slice(bv, 1, i * H, (i + 1) * H));
        }
        for (int64_t i = 0; i < bb.residual_layers; ++i) {
            const int slot = g.add_kv_slot(H, D, 0, "residual_lm." + std::to_string(i));
            g.kv_cache(slot, g.slice(rk, 1, i * H, (i + 1) * H), g.slice(rv, 1, i * H, (i + 1) * H));
        }
        g.output("ok", g.constant(HostTensor::from_vector<int32_t>(DType::I32, {1}, {1})));
        g.validate();
        return g;
    }

    Graph build_flow_step() const {
        Graph g;
        Builder b(g, *data_.weights);
        const auto& bb = cfg_.backbone;
        const auto& fl = cfg_.flow;
        const int64_t P = cfg_.patch_size;
        const int64_t F = cfg_.feat_dim;
        const int64_t H = fl.hidden_size;
        const int64_t block_len = 2 + 1 + P + P;  // 11 tokens per CFG branch (22 total)

        const Value local_inv_freq = g.constant(long_rope_inv_freq(bb, fl.head_dim));
        const Value x = g.input("x", DType::F32, {P, F});
        const Value pos_mu = g.input("pos_mu", DType::F32, {2, H});
        const Value cond = g.input("cond", DType::F32, {P, H});
        const Value t_emb = g.input("t_emb", DType::F32, {1, H});
        const Value w_s = g.input("w_s", DType::F32, {1, 1});
        const Value neg_dt = g.input("neg_dt", DType::F32, {1, 1});

        HostTensor z_mu(DType::F32, {2, H});
        std::fill_n(z_mu.data<float>(), z_mu.numel(), 0.0f);
        const Value zero_mu = g.constant(std::move(z_mu));

        const Value xp = b.linear(x, "feat_decoder.estimator.in_proj");
        const Value seq_pos = g.concat({pos_mu, t_emb, cond, xp}, 0);
        const Value seq_neg = g.concat({zero_mu, t_emb, cond, xp}, 0);
        const Value seq = g.concat({seq_pos, seq_neg}, 0);

        HostTensor pos_t(DType::I32, {2 * block_len});
        for (int64_t i = 0; i < block_len; ++i) {
            pos_t.data<int32_t>()[i] = static_cast<int32_t>(i);
            pos_t.data<int32_t>()[block_len + i] = static_cast<int32_t>(i);
        }

        const Value hidden = b.transformer_stack(seq, g.constant(std::move(pos_t)), local_inv_freq,
                                                 "feat_decoder.estimator.decoder", "", fl.num_layers, fl.num_heads,
                                                 bb.num_kv_heads, fl.head_dim, bb.rms_eps, /*causal=*/false,
                                                 /*kv_cache=*/false, /*block=*/block_len);

        const int64_t x_off = 2 + 1 + P;  // 7
        const Value pos_h = g.slice(hidden, 0, x_off, x_off + P);
        const Value neg_h = g.slice(hidden, 0, block_len + x_off, block_len + x_off + P);
        const Value both_v = b.linear(g.concat({pos_h, neg_h}, 0), "feat_decoder.estimator.out_proj");
        const Value pos_v = g.slice(both_v, 0, 0, P);
        const Value neg_v = g.slice(both_v, 0, P, 2 * P);

        // APG projected CFG velocity update
        const Value pf = g.reshape(pos_v, {1, P * F});
        const Value nf = g.reshape(neg_v, {1, P * F});
        const Value dot_pn = g.reshape(g.reduce_sum(g.mul(pf, nf), 1), {1, 1});
        const Value eps = g.constant(HostTensor::from_vector<float>(DType::F32, {1, 1}, {1e-8f}));
        const Value dot_nn = g.add(g.reshape(g.reduce_sum(g.mul(nf, nf), 1), {1, 1}), eps);
        const Value st = g.div(dot_pn, dot_nn);
        const Value base = g.mul(neg_v, st);
        const Value diff = g.add(pos_v, g.scale(base, -1.0f));
        const Value guided = g.add(base, g.mul(w_s, diff));
        const Value x_next = g.add(x, g.mul(neg_dt, guided));

        g.output("x", x_next);
        g.validate();
        return g;
    }

    Graph build_time_embed() const {
        Graph g;
        Builder b(g, *data_.weights);
        const int64_t H = cfg_.flow.hidden_size;
        const Value sin_t = g.input("sin_t", DType::F32, {kT, H});
        const Value sin_dt0 = g.input("sin_dt0", DType::F32, {1, H});

        const Value t_out = b.linear(g.silu(b.linear(sin_t, "feat_decoder.estimator.time_mlp.linear_1")),
                                     "feat_decoder.estimator.time_mlp.linear_2");
        const Value dt0_out = b.linear(g.silu(b.linear(sin_dt0, "feat_decoder.estimator.delta_time_mlp.linear_1")),
                                       "feat_decoder.estimator.delta_time_mlp.linear_2");
        g.output("t_embs", g.add(t_out, dt0_out));
        g.validate();
        return g;
    }

    Config cfg_;
    SpeechModelSpec spec_;
    CheckpointData data_;
    mutable int64_t codec_window_ = 36;
    mutable std::mutex sched_mu_;
    mutable std::map<int, FlowSchedule> schedules_;
};

}  // namespace

std::unique_ptr<SpeechModel> load(const std::filesystem::path& dir, const nlohmann::json& config_json) {
    Config cfg = parse_config(config_json);
    CheckpointData data = load_checkpoint(dir, cfg);

    SpeechModelSpec spec;
    spec.id = dir.filename().string();
    spec.arch = "caramel2";
    spec.sample_rate = cfg.sample_rate;
    spec.samples_per_frame = cfg.samples_per_frame();
    spec.max_context = cfg.max_length;
    spec.default_max_frames = 2000;
    spec.sampling.seed = 42;
    spec.voices = data.voice_names;
    spec.max_reference_seconds = 0;  // built-in voices, no zero-shot cloning
    spec.max_speakers = 1;
    spec.latent_width = cfg.feat_dim;
    spec.codec_halo = vocoder_receptive_frames(cfg.vocoder_rates);  // 20 frames
    spec.tokenizer_dir = ".";
    spec.non_autoregressive = true;  // uses custom synthesize()
    spec.native_speed = false;
    spec.supports_instructions = true;
    return std::make_unique<Caramel2Model>(std::move(cfg), std::move(spec), std::move(data));
}

}  // namespace xs::caramel2
