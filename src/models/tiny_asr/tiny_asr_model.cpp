#include "models/tiny_asr/tiny_asr.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "audio/audio.h"
#include "audio/resample.h"
#include "audio/split.h"
#include "backend/backend.h"
#include "graph/graph.h"
#include "io/safetensors.h"
#include "models/config_util.h"
#include "util/error.h"
#include "util/log.h"

namespace xs::tiny_asr {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr int64_t kFreqWidth = 19;
constexpr int64_t kConv3Ch = 128;
constexpr int64_t kZapNumFreqs = 64;

// Static mel-frame buckets for the 2-D Conv2d + ConvNeXt front-end.
// Covers up to 20 s speech + 0.8 s tail silence (<= 2080 mel frames).
constexpr std::array<int64_t, 4> kSubBuckets = {256, 512, 1024, 2112};
constexpr int64_t kMaxTc = (kSubBuckets.back() - 7) / 2 + 16;  // <= 1068 frames at 50 Hz

int64_t subsampled_tc(int64_t t_mel) { return t_mel >= 9 ? (t_mel - 7) / 2 : 0; }

// CompactRelPositionalEncoding(v, dim) matching icefall / tinyasr model.rs.
void zipformer_rel_pe(float v, int64_t dim, float* out) {
    const float cl = std::sqrt(static_cast<float>(dim));
    const float sign = (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f);
    const float xc = cl * sign * (std::log(std::abs(v) + cl) - std::log(cl));
    const float ls = static_cast<float>(dim) / (2.0f * static_cast<float>(kPi));
    const float a = std::atan(xc / ls);
    for (int64_t f = 0; f < dim / 2; ++f) {
        const float ang = a * static_cast<float>(f + 1);
        out[2 * f] = std::cos(ang);
        out[2 * f + 1] = std::sin(ang);
    }
    out[dim - 1] = 1.0f;
}

// Triangular angular-frequency basis for lags -max_lag .. +max_lag, matching tinyasr zapformer.rs.
// Output shape: [2 * max_lag + 1, 2 * kZapNumFreqs], row idx = max_lag + lag.
std::vector<float> zapformer_angular_basis(int64_t max_lag) {
    constexpr double kLow = 0.001;
    const double lo = std::log(kLow);
    const double hi = std::log(1.0 + kLow);
    std::array<double, kZapNumFreqs> freqs{};
    freqs[0] = 0.0;
    for (int64_t k = 1; k < kZapNumFreqs; ++k) {
        const double a = lo + (hi - lo) * static_cast<double>(k) / static_cast<double>(kZapNumFreqs - 1);
        freqs[static_cast<size_t>(k)] = kPi * (std::exp(a) - kLow);
    }
    std::array<double, kZapNumFreqs> wl{}, wr{}, sf{};
    for (int64_t k = 0; k < kZapNumFreqs; ++k) {
        const auto ku = static_cast<size_t>(k);
        wl[ku] = (k == 0) ? (freqs[1] - freqs[0]) : (freqs[ku] - freqs[ku - 1]);
        wr[ku] = (k + 1 == kZapNumFreqs) ? (freqs[kZapNumFreqs - 1] - freqs[kZapNumFreqs - 2])
                                         : (freqs[ku + 1] - freqs[ku]);
        sf[ku] = 0.5 * (wl[ku] + wr[ku]);
    }

    const int64_t n_lags = 2 * max_lag + 1;
    const int64_t nf2 = 2 * kZapNumFreqs;
    std::vector<float> basis(static_cast<size_t>(n_lags * nf2), 0.0f);
    for (int64_t k = 0; k < kZapNumFreqs; ++k) basis[static_cast<size_t>(max_lag * nf2 + k)] = 1.0f;

    for (int64_t d = 1; d <= max_lag; ++d) {
        const double dt = static_cast<double>(d);
        const double t2 = dt * dt;
        const size_t pos_off = static_cast<size_t>((max_lag + d) * nf2);
        const size_t neg_off = static_cast<size_t>((max_lag - d) * nf2);
        for (int64_t k = 0; k < kZapNumFreqs; ++k) {
            const auto ku = static_cast<size_t>(k);
            const double c = freqs[ku];
            const double ang = c * dt;
            const double ang_r = (c - wr[ku]) * dt;
            const double ang_l = (c + wl[ku]) * dt;
            const double inv_sf = 1.0 / sf[ku];
            const float re = static_cast<float>(
                ((std::cos(ang) - std::cos(ang_r)) / (wr[ku] * t2) + (std::cos(ang) - std::cos(ang_l)) / (wl[ku] * t2)) *
                inv_sf);
            const float im = static_cast<float>(
                ((std::sin(ang) - std::sin(ang_r)) / (wr[ku] * t2) + (std::sin(ang) - std::sin(ang_l)) / (wl[ku] * t2)) *
                inv_sf);
            basis[pos_off + ku] = re;
            basis[pos_off + kZapNumFreqs + ku] = im;
            basis[neg_off + ku] = re;
            basis[neg_off + kZapNumFreqs + ku] = -im;
        }
    }
    return basis;
}

std::vector<float> softmax_vec(const std::vector<float>& b) {
    float mx = -std::numeric_limits<float>::infinity();
    for (float v : b) mx = std::max(mx, v);
    double sum = 0.0;
    std::vector<float> out(b.size());
    for (size_t i = 0; i < b.size(); ++i) {
        out[i] = std::exp(b[i] - mx);
        sum += out[i];
    }
    for (float& v : out) v = static_cast<float>(static_cast<double>(v) / sum);
    return out;
}

struct BiasNormParams {
    float scale = 1.0f;
};

struct RmsNormParams {
    float scale = 1.0f;
    float eps2 = 1e-12f;
};

struct CausalSeqNormParams {
    float scale = 1.0f;
    float offset = 0.0f;
    float ballast_frames = 0.0f;
    float ballast_sum = 0.0f;
};

// Wraps SafetensorsWeights with precomputed relative-position tables, 4-D views for 1-D depthwise convs,
// padded Zipformer chunkwise edge-scale tables, and Zapformer transposed stack projections.
class TinyAsrWeightStore final : public WeightStore {
public:
    TinyAsrWeightStore(std::unique_ptr<SafetensorsWeights> base, const Config& cfg) : base_(std::move(base)) {
        // Language embeddings (for host addition after subsampler).
        lang_embed_ = read_f32("lang_embed.weight");

        if (cfg.arch == Arch::Zipformer) {
            init_zipformer(cfg);
        } else {
            init_zapformer(cfg);
        }
    }

    const TensorView* find(const std::string& name) const override {
        if (const auto it = extra_.find(name); it != extra_.end()) return &it->second;
        return base_->find(name);
    }

    std::vector<std::string> names() const override {
        std::vector<std::string> out = base_->names();
        for (const auto& [k, _] : extra_) out.push_back(k);
        return out;
    }

    const std::vector<float>& lang_embed() const { return lang_embed_; }
    const std::vector<float>& stack_down_w(size_t s) const { return zip_down_w_[s]; }
    const std::vector<float>& stack_combine_w(size_t s) const { return zip_combine_w_[s]; }
    const std::vector<float>& out_down_w() const { return zip_out_down_w_; }

    float bias_norm_scale(const std::string& key) const { return bias_norm_scales_.at(key); }
    const RmsNormParams& rms_norm(const std::string& key) const { return rms_norms_.at(key); }
    const CausalSeqNormParams& causal_seq_norm(const std::string& key) const { return causal_seq_norms_.at(key); }
    float zap_input_scale(size_t s) const { return zap_input_scales_[s]; }
    const std::vector<float>& zap_residual_scales(size_t s) const { return zap_res_scales_[s]; }
    int64_t stack_max_lag(size_t s) const { return stack_max_lags_[s]; }

private:
    std::vector<float> read_f32(const std::string& name) const {
        const TensorView& v = base_->get(name);
        return HostTensor::borrow(v.dtype, v.shape, const_cast<void*>(v.data)).to_f32();
    }

    float read_scalar(const std::string& name) const {
        const std::vector<float> v = read_f32(name);
        XS_CHECK(v.size() == 1, "tiny_asr: expected scalar '", name, "'");
        return v[0];
    }

    void add_owned(const std::string& name, HostTensor tensor) {
        owned_.push_back(std::move(tensor));
        const HostTensor& t = owned_.back();
        TensorView v;
        v.dtype = t.dtype();
        v.shape = t.shape();
        v.data = t.raw();
        extra_.emplace(name, std::move(v));
    }

    void add_reshaped(const std::string& src_name, const std::string& dst_name, Dims shape) {
        const TensorView& src = base_->get(src_name);
        TensorView dst = src;
        dst.shape = std::move(shape);
        XS_CHECK(dst.numel() == src.numel(), "tiny_asr: reshape mismatch for '", src_name, "'");
        extra_.emplace(dst_name, std::move(dst));
    }

    void add_bias_norm(const std::string& prefix, int64_t dim) {
        const std::vector<float> b = read_f32(prefix + ".bias");
        XS_CHECK(static_cast<int64_t>(b.size()) == dim, "tiny_asr: BiasNorm bias mismatch at ", prefix);
        HostTensor neg(DType::F32, {dim});
        for (int64_t i = 0; i < dim; ++i) neg.data<float>()[i] = -b[static_cast<size_t>(i)];
        add_owned(prefix + "._neg_bias", std::move(neg));
        bias_norm_scales_[prefix] = std::exp(read_scalar(prefix + ".log_scale"));
    }

    void add_one_minus(const std::string& src_name, const std::string& dst_name, int64_t dim) {
        const std::vector<float> s = read_f32(src_name);
        XS_CHECK(static_cast<int64_t>(s.size()) == dim, "tiny_asr: bypass scale mismatch at ", src_name);
        HostTensor om(DType::F32, {dim});
        for (int64_t i = 0; i < dim; ++i) om.data<float>()[i] = 1.0f - s[static_cast<size_t>(i)];
        add_owned(dst_name, std::move(om));
    }

    void init_zipformer(const Config& cfg) {
        add_bias_norm("encoder_embed.out_norm", cfg.d0());
        zip_out_down_w_ = softmax_vec(read_f32("encoder.downsample_output.bias"));

        zip_down_w_.resize(static_cast<size_t>(cfg.n_stacks));
        zip_combine_w_.resize(static_cast<size_t>(cfg.n_stacks));
        stack_max_lags_.resize(static_cast<size_t>(cfg.n_stacks));

        for (int64_t s = 0; s < cfg.n_stacks; ++s) {
            const StackConfig& sc = cfg.stacks[static_cast<size_t>(s)];
            const int64_t max_lag = (kMaxTc + sc.downsampling_factor - 1) / sc.downsampling_factor;
            stack_max_lags_[static_cast<size_t>(s)] = max_lag;
            const int64_t m = 2 * max_lag + 1;

            // Precompute rel_pe table [m, pos_dim] for this stack.
            std::vector<float> pe(static_cast<size_t>(m * cfg.pos_dim));
            for (int64_t idx = 0; idx < m; ++idx) {
                zipformer_rel_pe(static_cast<float>(idx - max_lag), cfg.pos_dim,
                                 pe.data() + static_cast<size_t>(idx * cfg.pos_dim));
            }

            if (sc.downsampling_factor > 1) {
                const std::string sp = "encoder.encoders." + std::to_string(s);
                zip_down_w_[static_cast<size_t>(s)] = softmax_vec(read_f32(sp + ".downsample.bias"));
                zip_combine_w_[static_cast<size_t>(s)] = read_f32(sp + ".out_combiner.bypass_scale");
            }

            const std::string base =
                "encoder.encoders." + std::to_string(s) + (sc.downsampling_factor == 1 ? "" : ".encoder");
            const int64_t k = sc.cnn_module_kernel;
            const int64_t half = k / 2 + 1;
            const int64_t hpd = sc.num_heads * sc.pos_head_dim;

            for (int64_t l = 0; l < sc.num_layers; ++l) {
                const std::string p = base + ".layers." + std::to_string(l);

                // Precompute P_k = pe [m, pos_dim] @ linear_pos.weight [hpd, pos_dim]^T -> [m, hpd].
                const std::vector<float> lp = read_f32(p + ".self_attn_weights.linear_pos.weight");
                HostTensor pk(DType::F32, {m, hpd});
                float* pkp = pk.data<float>();
                for (int64_t i = 0; i < m; ++i) {
                    const float* pr = pe.data() + static_cast<size_t>(i * cfg.pos_dim);
                    for (int64_t j = 0; j < hpd; ++j) {
                        const float* wr = lp.data() + static_cast<size_t>(j * cfg.pos_dim);
                        float acc = 0.0f;
                        for (int64_t c = 0; c < cfg.pos_dim; ++c) acc += pr[c] * wr[c];
                        pkp[i * hpd + j] = acc;
                    }
                }
                add_owned(p + ".self_attn_weights._pk", std::move(pk));

                // 4-D views for depthwise 1-D convs + padded edge scales [K + 1, dim].
                for (const char* cm : {".conv_module1", ".conv_module2"}) {
                    const std::string cp = p + cm + ".depthwise_conv";
                    add_reshaped(cp + ".causal_conv.weight", cp + ".causal_conv_4d.weight",
                                 {sc.encoder_dim, 1, 1, half});
                    add_reshaped(cp + ".chunkwise_conv.weight", cp + ".chunkwise_conv_4d.weight",
                                 {sc.encoder_dim, 1, 1, k});

                    const std::vector<float> cs = read_f32(cp + ".chunkwise_conv_scale");
                    // cs is [2, dim, K]; transpose each half to [K + 1, dim] with row K = 0.
                    HostTensor lpad(DType::F32, {k + 1, sc.encoder_dim});
                    HostTensor rpad(DType::F32, {k + 1, sc.encoder_dim});
                    std::fill_n(lpad.data<float>(), lpad.numel(), 0.0f);
                    std::fill_n(rpad.data<float>(), rpad.numel(), 0.0f);
                    for (int64_t c = 0; c < sc.encoder_dim; ++c) {
                        for (int64_t j = 0; j < k; ++j) {
                            lpad.data<float>()[j * sc.encoder_dim + c] = cs[static_cast<size_t>(c * k + j)];
                            rpad.data<float>()[j * sc.encoder_dim + c] =
                                cs[static_cast<size_t>((sc.encoder_dim + c) * k + j)];
                        }
                    }
                    add_owned(cp + "._edge_l", std::move(lpad));
                    add_owned(cp + "._edge_r", std::move(rpad));
                }

                add_bias_norm(p + ".norm", sc.encoder_dim);
                add_one_minus(p + ".bypass_mid.bypass_scale", p + ".bypass_mid._one_minus", sc.encoder_dim);
                add_one_minus(p + ".bypass.bypass_scale", p + ".bypass._one_minus", sc.encoder_dim);
            }
        }
    }

    void init_zapformer(const Config& cfg) {
        const auto load_rms = [&](const std::string& key) {
            RmsNormParams p;
            p.scale = read_scalar(key + ".scale");
            const float eps = read_scalar(key + ".eps");
            p.eps2 = std::max(eps * eps, 1e-12f);
            rms_norms_[key] = p;
        };
        load_rms("encoder.out_norm");

        const int64_t d0 = cfg.d0();
        stack_max_lags_.resize(static_cast<size_t>(cfg.n_stacks));
        zap_input_scales_.resize(static_cast<size_t>(cfg.n_stacks));
        zap_res_scales_.resize(static_cast<size_t>(cfg.n_stacks));

        for (int64_t s = 0; s < cfg.n_stacks; ++s) {
            const StackConfig& sc = cfg.stacks[static_cast<size_t>(s)];
            const int64_t max_lag = (kMaxTc + sc.downsampling_factor - 1) / sc.downsampling_factor;
            stack_max_lags_[static_cast<size_t>(s)] = max_lag;
            const int64_t m = 2 * max_lag + 1;
            const std::vector<float> basis = zapformer_angular_basis(max_lag);
            constexpr int64_t nf2 = 2 * kZapNumFreqs;

            const std::string base = "encoder.encoders." + std::to_string(s);
            const int64_t full_dim = d0 * sc.downsampling_factor;
            // Training checkpoints store proj.weight unscaled; runtime scales by (full_dim^-0.5) / 0.3
            // (see TinyASR train/export_tzf_zapformer.py).
            const float proj_scale = static_cast<float>(std::pow(static_cast<double>(full_dim), -0.5) / 0.3);
            const std::vector<float> pw = read_f32(base + ".proj.weight");  // [dim, full_dim]
            HostTensor pw_scaled(DType::F32, {sc.encoder_dim, full_dim});
            HostTensor pwt(DType::F32, {full_dim, sc.encoder_dim});
            for (int64_t r = 0; r < sc.encoder_dim; ++r) {
                for (int64_t c = 0; c < full_dim; ++c) {
                    const float val = pw[static_cast<size_t>(r * full_dim + c)] * proj_scale;
                    pw_scaled.data<float>()[r * full_dim + c] = val;
                    pwt.data<float>()[c * sc.encoder_dim + r] = val;
                }
            }
            add_owned(base + "._proj", std::move(pw_scaled));
            add_owned(base + "._proj_t", std::move(pwt));

            zap_input_scales_[static_cast<size_t>(s)] = read_scalar(base + ".input_scale");
            zap_res_scales_[static_cast<size_t>(s)] = read_f32(base + ".residual_scales");

            const int64_t hpd = sc.num_heads * sc.pos_head_dim;
            for (int64_t l = 0; l < sc.num_layers; ++l) {
                const std::string p = base + ".layers." + std::to_string(l);
                load_rms(p + ".self_attn.in_norm");

                // Precompute P_k = basis [m, nf2] @ rel_pos.weight [hpd, nf2]^T -> [m, hpd].
                const std::vector<float> rw = read_f32(p + ".self_attn.rel_pos.weight");
                HostTensor pk(DType::F32, {m, hpd});
                float* pkp = pk.data<float>();
                for (int64_t i = 0; i < m; ++i) {
                    const float* br = basis.data() + static_cast<size_t>(i * nf2);
                    for (int64_t j = 0; j < hpd; ++j) {
                        const float* wr = rw.data() + static_cast<size_t>(j * nf2);
                        float acc = 0.0f;
                        for (int64_t c = 0; c < nf2; ++c) acc += br[c] * wr[c];
                        pkp[i * hpd + j] = acc;
                    }
                }
                add_owned(p + ".self_attn._pk", std::move(pk));

                if (sc.cnn_module_kernel > 0) {
                    add_reshaped(p + ".conv_module.depthwise_conv.weight",
                                 p + ".conv_module.depthwise_conv_4d.weight",
                                 {sc.encoder_dim, 1, 1, sc.cnn_module_kernel});
                }

                CausalSeqNormParams np;
                np.scale = read_scalar(p + ".norm.scale");
                np.offset = read_scalar(p + ".norm.offset");
                const float brms = read_scalar(p + ".norm.ballast_rms");
                const float bf = 100.0f * std::abs(read_scalar(p + ".norm.ballast_frames"));
                np.ballast_frames = bf;
                np.ballast_sum = bf * brms * brms;
                causal_seq_norms_[p + ".norm"] = np;
            }
        }
    }

    std::unique_ptr<SafetensorsWeights> base_;
    std::vector<HostTensor> owned_;
    std::unordered_map<std::string, TensorView> extra_;

    std::vector<float> lang_embed_;
    std::vector<std::vector<float>> zip_down_w_;
    std::vector<std::vector<float>> zip_combine_w_;
    std::vector<float> zip_out_down_w_;
    std::unordered_map<std::string, float> bias_norm_scales_;
    std::unordered_map<std::string, RmsNormParams> rms_norms_;
    std::unordered_map<std::string, CausalSeqNormParams> causal_seq_norms_;
    std::vector<float> zap_input_scales_;
    std::vector<std::vector<float>> zap_res_scales_;
    std::vector<int64_t> stack_max_lags_;
};

// --- Graph activation helpers ---

graph::Value scalar_const(graph::Graph& g, float v) {
    HostTensor t(DType::F32, {1});
    t.data<float>()[0] = v;
    return g.constant(std::move(t));
}

graph::Value swoosh_r(graph::Graph& g, graph::Value x) {
    return g.add(g.add(g.softplus(g.add(x, scalar_const(g, -1.0f))), g.scale(x, -0.08f)),
                 scalar_const(g, -0.3132617f));
}

graph::Value swoosh_l(graph::Graph& g, graph::Value x) {
    return g.add(g.add(g.softplus(g.add(x, scalar_const(g, -4.0f))), g.scale(x, -0.08f)), scalar_const(g, -0.035f));
}

graph::Value swash(graph::Graph& g, graph::Value x) {
    return g.add(g.add(g.scale(g.softplus(g.add(g.scale(x, 4.0f), scalar_const(g, -1.0f))), 0.25f),
                       g.scale(x, -0.08f)),
                 scalar_const(g, -0.07831542f));
}

graph::Value linear(graph::Graph& g, const WeightStore& w, graph::Value x, const std::string& prefix) {
    graph::Value y = g.matmul(x, g.weight(w, prefix + ".weight"));
    if (w.find(prefix + ".bias") != nullptr) y = g.add(y, g.weight(w, prefix + ".bias"));
    return y;
}

graph::Value bias_norm(graph::Graph& g, const TinyAsrWeightStore& w, graph::Value x, const std::string& prefix,
                       int64_t rows, int64_t dim) {
    graph::Value diff = g.add(x, g.weight(w, prefix + "._neg_bias"));
    graph::Value ms = g.scale(g.reduce_sum(g.mul(diff, diff), /*axis=*/1), 1.0f / static_cast<float>(dim));
    graph::Value rms = g.reshape(g.signed_sqrt(ms, 1e-12f), {rows, 1});
    return g.div(g.scale(x, w.bias_norm_scale(prefix)), rms);
}

// --- Zipformer graph builders ---

graph::Graph build_zipformer_subsampler(const Config& cfg, const TinyAsrWeightStore& weights, int64_t bucket_m) {
    using namespace graph;
    Graph g;
    const int64_t tc = subsampled_tc(bucket_m);
    const int64_t d0 = cfg.d0();

    Value x = g.input("mel", DType::F32, {1, 1, bucket_m, kMelBins});
    Value mask = g.input("mask", DType::F32, {1, 1, tc, 1});

    Conv2dAttrs c0;
    c0.pad_left = c0.pad_right = 1;
    Conv2dAttrs c1;
    c1.stride_h = c1.stride_w = 2;
    Conv2dAttrs c2;
    c2.stride_h = 1;
    c2.stride_w = 2;
    Conv2dAttrs dw;
    dw.groups = kConv3Ch;
    dw.pad_top = dw.pad_bottom = dw.pad_left = dw.pad_right = 3;
    Conv2dAttrs pw;

    x = swoosh_r(g, g.conv2d(x, g.weight(weights, "encoder_embed.conv.0.weight"),
                             g.weight(weights, "encoder_embed.conv.0.bias"), c0));
    x = swoosh_r(g, g.conv2d(x, g.weight(weights, "encoder_embed.conv.4.weight"),
                             g.weight(weights, "encoder_embed.conv.4.bias"), c1));
    x = swoosh_r(g, g.conv2d(x, g.weight(weights, "encoder_embed.conv.7.weight"),
                             g.weight(weights, "encoder_embed.conv.7.bias"), c2));
    x = g.mul(x, mask);

    Value bypass = x;
    x = g.conv2d(x, g.weight(weights, "encoder_embed.convnext.depthwise_conv.weight"),
                 g.weight(weights, "encoder_embed.convnext.depthwise_conv.bias"), dw);
    x = swoosh_l(g, g.conv2d(x, g.weight(weights, "encoder_embed.convnext.pointwise_conv1.weight"),
                             g.weight(weights, "encoder_embed.convnext.pointwise_conv1.bias"), pw));
    x = g.conv2d(x, g.weight(weights, "encoder_embed.convnext.pointwise_conv2.weight"),
                 g.weight(weights, "encoder_embed.convnext.pointwise_conv2.bias"), pw);
    x = g.add(bypass, x);

    x = g.transpose(x, {0, 2, 1, 3});
    x = g.reshape(x, {tc, kConv3Ch * kFreqWidth});
    x = linear(g, weights, x, "encoder_embed.out");
    x = bias_norm(g, weights, x, "encoder_embed.out_norm", tc, d0);
    g.output("out", x);
    return g;
}

graph::Graph build_zipformer_stack(const Config& cfg, const TinyAsrWeightStore& weights, int64_t s) {
    using namespace graph;
    Graph g;
    const StackConfig& sc = cfg.stacks[static_cast<size_t>(s)];
    const int64_t dim = sc.encoder_dim;
    const int64_t H = sc.num_heads;
    const int64_t qd = sc.query_head_dim;
    const int64_t pd = sc.pos_head_dim;
    const int64_t vd = sc.value_head_dim;
    const int64_t hid = 3 * dim / 4;
    const int64_t K = sc.cnn_module_kernel;
    const int64_t qdim = H * qd;
    const int64_t pdim = H * pd;

    Value x = g.input("x", DType::F32, {kT, dim});
    Value pos_idx = g.input("pos_idx", DType::I32, {kT, kT});
    Value edge_l = g.input("edge_l", DType::I32, {kT});
    Value edge_r = g.input("edge_r", DType::I32, {kT});
    Value one_c = scalar_const(g, 1.0f);

    Conv2dAttrs causal_a;
    causal_a.groups = dim;
    causal_a.pad_left = K / 2;
    causal_a.pad_right = 0;

    Conv2dAttrs chunk_a;
    chunk_a.groups = dim;
    chunk_a.pad_left = K / 2;
    chunk_a.pad_right = K / 2;

    const std::string base =
        "encoder.encoders." + std::to_string(s) + (sc.downsampling_factor == 1 ? "" : ".encoder");

    const auto ffn = [&](Value in, const std::string& stem) {
        return linear(g, weights, swoosh_l(g, linear(g, weights, in, stem + ".in_proj")), stem + ".out_proj");
    };

    const auto self_attn = [&](Value in, const std::vector<Value>& wts, const std::string& stem) {
        Value v = linear(g, weights, in, stem + ".in_proj");  // [kT, H * vd]
        Value vt = g.transpose(g.reshape(v, {kT, H, vd}), {1, 2, 0});  // [H, vd, kT]
        std::vector<Value> heads_out;
        heads_out.reserve(static_cast<size_t>(H));
        for (int64_t h = 0; h < H; ++h) {
            Value vh_t = g.reshape(g.slice(vt, 0, h, h + 1), {vd, kT});
            heads_out.push_back(g.matmul(wts[static_cast<size_t>(h)], vh_t));  // [kT, vd]
        }
        Value o = (H == 1) ? heads_out[0] : g.concat(heads_out, /*axis=*/1);
        return linear(g, weights, o, stem + ".out_proj");
    };

    const auto conv_mod = [&](Value in, const std::string& stem) {
        Value z = linear(g, weights, in, stem + ".in_proj");  // [kT, 2 * dim]
        Value g_in = g.mul(g.slice(z, 1, 0, dim), g.sigmoid(g.slice(z, 1, dim, 2 * dim)));
        Value g4 = g.reshape(g.transpose(g_in, {1, 0}), {1, dim, 1, kT});
        const std::string dp = stem + ".depthwise_conv";
        Value ca = g.conv2d(g4, g.weight(weights, dp + ".causal_conv_4d.weight"),
                            g.weight(weights, dp + ".causal_conv.bias"), causal_a);
        Value ch = g.conv2d(g4, g.weight(weights, dp + ".chunkwise_conv_4d.weight"),
                            g.weight(weights, dp + ".chunkwise_conv.bias"), chunk_a);
        Value ca2 = g.transpose(g.reshape(ca, {dim, kT}), {1, 0});
        Value ch2 = g.transpose(g.reshape(ch, {dim, kT}), {1, 0});
        Value es = g.add(g.add(one_c, g.gather(g.weight(weights, dp + "._edge_l"), edge_l)),
                         g.gather(g.weight(weights, dp + "._edge_r"), edge_r));
        Value yo = swoosh_r(g, g.add(ca2, g.mul(ch2, es)));
        return linear(g, weights, yo, stem + ".out_proj");
    };

    for (int64_t l = 0; l < sc.num_layers; ++l) {
        const std::string p = base + ".layers." + std::to_string(l);
        Graph::Scope scope(g, "z" + std::to_string(s) + "_l" + std::to_string(l));
        Value orig = x;

        // 1. Attention weights [H, kT, kT] (reused by nonlin_attention, self_attn1, self_attn2)
        Value qkp = linear(g, weights, x, p + ".self_attn_weights.in_proj");
        Value q_all = g.transpose(g.reshape(g.slice(qkp, 1, 0, qdim), {kT, H, qd}), {1, 0, 2});
        Value k_all = g.transpose(g.reshape(g.slice(qkp, 1, qdim, 2 * qdim), {kT, H, qd}), {1, 0, 2});
        Value pq = g.reshape(g.slice(qkp, 1, 2 * qdim, 2 * qdim + pdim), {kT, 1, H, pd});
        Value pk = g.reshape(g.gather(g.weight(weights, p + ".self_attn_weights._pk"), pos_idx), {kT, kT, H, pd});
        Value pos_scores = g.transpose(g.reduce_sum(g.mul(pq, pk), /*axis=*/3), {2, 0, 1});  // [H, kT, kT]

        std::vector<Value> wts;
        wts.reserve(static_cast<size_t>(H));
        for (int64_t h = 0; h < H; ++h) {
            Value qh = g.reshape(g.slice(q_all, 0, h, h + 1), {kT, qd});
            Value kh = g.reshape(g.slice(k_all, 0, h, h + 1), {kT, qd});
            Value ps = g.reshape(g.slice(pos_scores, 0, h, h + 1), {kT, kT});
            wts.push_back(g.softmax(g.add(g.matmul(qh, kh), ps)));
        }

        // 2. ff1
        x = g.add(x, ffn(x, p + ".feed_forward1"));

        // 3. nonlin_attention (head 0 of wts)
        {
            Value z = linear(g, weights, x, p + ".nonlin_attention.in_proj");
            Value a = g.slice(z, 1, 0, hid);
            Value b = g.slice(z, 1, hid, 2 * hid);
            Value c = g.slice(z, 1, 2 * hid, 3 * hid);
            Value xs = g.mul(b, g.tanh(a));
            Value o = g.matmul(wts[0], g.transpose(xs, {1, 0}));
            x = g.add(x, linear(g, weights, g.mul(o, c), p + ".nonlin_attention.out_proj"));
        }

        // 4. self_attn1 + conv1 + ff2 + bypass_mid
        x = g.add(x, self_attn(x, wts, p + ".self_attn1"));
        x = g.add(x, conv_mod(x, p + ".conv_module1"));
        x = g.add(x, ffn(x, p + ".feed_forward2"));
        x = g.add(g.mul(orig, g.weight(weights, p + ".bypass_mid._one_minus")),
                  g.mul(x, g.weight(weights, p + ".bypass_mid.bypass_scale")));

        // 5. self_attn2 + conv2 + ff3 + BiasNorm + bypass
        x = g.add(x, self_attn(x, wts, p + ".self_attn2"));
        x = g.add(x, conv_mod(x, p + ".conv_module2"));
        x = g.add(x, ffn(x, p + ".feed_forward3"));
        x = bias_norm(g, weights, x, p + ".norm", kT, dim);
        x = g.add(g.mul(orig, g.weight(weights, p + ".bypass._one_minus")),
                  g.mul(x, g.weight(weights, p + ".bypass.bypass_scale")));
    }

    g.output("out", x);
    return g;
}

// --- Zapformer graph builders ---

graph::Graph build_zapformer_subsampler(const TinyAsrWeightStore& weights, int64_t bucket_m) {
    using namespace graph;
    Graph g;
    const int64_t tc = subsampled_tc(bucket_m);

    Value x = g.input("mel", DType::F32, {1, 1, bucket_m, kMelBins});
    Value mask = g.input("mask", DType::F32, {1, 1, tc, 1});

    Conv2dAttrs c0;
    c0.pad_left = c0.pad_right = 1;
    Conv2dAttrs c1;
    c1.stride_h = c1.stride_w = 2;
    Conv2dAttrs c2;
    c2.stride_h = 1;
    c2.stride_w = 2;
    Conv2dAttrs dw;
    dw.groups = kConv3Ch;
    dw.pad_top = dw.pad_bottom = dw.pad_left = dw.pad_right = 3;
    Conv2dAttrs pw;

    x = swash(g, g.conv2d(x, g.weight(weights, "encoder_embed.conv.0.weight"),
                          g.weight(weights, "encoder_embed.conv.0.bias"), c0));
    x = swash(g, g.conv2d(x, g.weight(weights, "encoder_embed.conv.3.weight"),
                          g.weight(weights, "encoder_embed.conv.3.bias"), c1));
    x = swash(g, g.conv2d(x, g.weight(weights, "encoder_embed.conv.5.weight"),
                          g.weight(weights, "encoder_embed.conv.5.bias"), c2));
    x = g.mul(x, mask);

    Value bypass = x;
    x = g.conv2d(x, g.weight(weights, "encoder_embed.convnext.depthwise_conv.weight"),
                 g.weight(weights, "encoder_embed.convnext.depthwise_conv.bias"), dw);
    x = swash(g, g.conv2d(x, g.weight(weights, "encoder_embed.convnext.pointwise_conv1.weight"),
                          g.weight(weights, "encoder_embed.convnext.pointwise_conv1.bias"), pw));
    x = g.conv2d(x, g.weight(weights, "encoder_embed.convnext.pointwise_conv2.weight"),
                 g.weight(weights, "encoder_embed.convnext.pointwise_conv2.bias"), pw);
    x = g.add(bypass, x);

    x = g.transpose(x, {0, 2, 1, 3});
    x = g.reshape(x, {tc, kConv3Ch * kFreqWidth});
    x = g.scale(linear(g, weights, x, "encoder_embed.out"), 0.15f);
    g.output("out", x);
    return g;
}

graph::Graph build_zapformer_stack(const Config& cfg, const TinyAsrWeightStore& weights, int64_t s) {
    using namespace graph;
    Graph g;
    const StackConfig& sc = cfg.stacks[static_cast<size_t>(s)];
    const int64_t d0 = cfg.d0();
    const int64_t full_dim = d0 * sc.downsampling_factor;
    const int64_t dim = sc.encoder_dim;
    const int64_t H = sc.num_heads;
    const int64_t qd = sc.query_head_dim;
    const int64_t pd = sc.pos_head_dim;
    const int64_t vd = sc.value_head_dim;
    const int64_t qdim = H * qd;
    const int64_t pdim = H * pd;
    const int64_t vdim = H * vd;
    const float k_scale = 1.0f / std::sqrt(static_cast<float>(qd));
    const std::string base = "encoder.encoders." + std::to_string(s);

    Value x_full = g.input("x", DType::F32, {kT, full_dim});
    Value pos_idx = g.input("pos_idx", DType::I32, {kT, kT});
    Value causal_sum = g.input("causal_sum", DType::F32, {kT, kT});
    Value t_plus_1 = g.input("t_plus_1", DType::F32, {kT, 1});

    const auto& rscales = weights.zap_residual_scales(static_cast<size_t>(s));
    Value src = g.matmul(x_full, g.weight(weights, base + "._proj"));
    Value bypass = g.scale(src, rscales[0]);
    src = g.scale(src, weights.zap_input_scale(static_cast<size_t>(s)));

    const auto ffn = [&](Value in, const std::string& stem) {
        return linear(g, weights, g.silu(linear(g, weights, in, stem + ".in_proj")), stem + ".out_proj");
    };

    Conv2dAttrs zap_conv_a;
    if (sc.cnn_module_kernel > 0) {
        zap_conv_a.groups = dim;
        zap_conv_a.pad_left = sc.cnn_module_kernel - 1;
        zap_conv_a.pad_right = 0;
    }

    for (int64_t l = 0; l < sc.num_layers; ++l) {
        const std::string p = base + ".layers." + std::to_string(l);
        Graph::Scope scope(g, "zap" + std::to_string(s) + "_l" + std::to_string(l));
        Value src_orig = src;

        // 1. ff1
        src = g.add(src, ffn(src, p + ".feed_forward1"));

        // 2. ZapAttn(src_orig, src)
        {
            const RmsNormParams& rn = weights.rms_norm(p + ".self_attn.in_norm");
            Value xq = g.scale(g.rms_norm(src_orig, rn.eps2), rn.scale);
            Value qkp = linear(g, weights, xq, p + ".self_attn.qkp_in_proj");

            Value vg = linear(g, weights, src, p + ".self_attn.vg_in_proj");
            Value v_all = g.mul(g.slice(vg, 1, 0, vdim), g.sigmoid(g.slice(vg, 1, vdim, 2 * vdim)));
            Value g_out = g.sigmoid(g.slice(vg, 1, 2 * vdim, 3 * vdim));

            // Causal weighted mean over gated v_all
            Value wm = g.mul(g.div(g.matmul(causal_sum, g.transpose(v_all, {1, 0})), t_plus_1),
                             g.weight(weights, p + ".self_attn.weighted_mean.weights"));

            Value q_all = g.scale(g.transpose(g.reshape(g.slice(qkp, 1, 0, qdim), {kT, H, qd}), {1, 0, 2}), k_scale);
            Value k_all = g.transpose(g.reshape(g.slice(qkp, 1, qdim, 2 * qdim), {kT, H, qd}), {1, 0, 2});
            Value pq = g.reshape(g.slice(qkp, 1, 2 * qdim, 2 * qdim + pdim), {kT, 1, H, pd});
            Value pk = g.reshape(g.gather(g.weight(weights, p + ".self_attn._pk"), pos_idx), {kT, kT, H, pd});
            Value pos_scores = g.transpose(g.reduce_sum(g.mul(pq, pk), /*axis=*/3), {2, 0, 1});
            Value vt = g.transpose(g.reshape(v_all, {kT, H, vd}), {1, 2, 0});

            std::vector<Value> heads_out;
            heads_out.reserve(static_cast<size_t>(H));
            for (int64_t h = 0; h < H; ++h) {
                Value qh = g.reshape(g.slice(q_all, 0, h, h + 1), {kT, qd});
                Value kh = g.reshape(g.slice(k_all, 0, h, h + 1), {kT, qd});
                Value ps = g.reshape(g.slice(pos_scores, 0, h, h + 1), {kT, kT});
                Value vh_t = g.reshape(g.slice(vt, 0, h, h + 1), {vd, kT});
                heads_out.push_back(g.matmul(g.softmax(g.add(g.matmul(qh, kh), ps)), vh_t));
            }
            Value out_v = g.mul(g.add(H == 1 ? heads_out[0] : g.concat(heads_out, /*axis=*/1), wm), g_out);
            src = g.add(src, linear(g, weights, out_v, p + ".self_attn.out_proj"));
        }

        // 3. Optional ZapConv + ff2
        if (sc.cnn_module_kernel > 0) {
            Value xy = linear(g, weights, g.scale(src, 3.0f), p + ".conv_module.in_proj");
            Value xp = g.slice(xy, 1, 0, dim);
            Value yg = g.sigmoid(g.slice(xy, 1, dim, 2 * dim));
            Value xp4 = g.reshape(g.transpose(xp, {1, 0}), {1, dim, 1, kT});
            Value dw = g.transpose(
                g.reshape(g.conv2d(xp4, g.weight(weights, p + ".conv_module.depthwise_conv_4d.weight"), Value{},
                                   zap_conv_a),
                          {dim, kT}),
                {1, 0});
            Value wm = g.mul(g.div(g.matmul(causal_sum, g.transpose(xp, {1, 0})), t_plus_1),
                             g.weight(weights, p + ".conv_module.weighted_mean.weights"));
            Value h = g.silu(g.mul(g.add(dw, wm), yg));
            src = g.add(src, linear(g, weights, h, p + ".conv_module.out_proj"));

            src = g.add(src, ffn(src, p + ".feed_forward2"));
        }

        // 4. Residual blend + CausalSeqNorm + clamp(-5, 5)
        src = g.add(g.scale(src_orig, 0.75f), g.scale(src, 0.25f));
        {
            const CausalSeqNormParams& np = weights.causal_seq_norm(p + ".norm");
            Value ms = g.reshape(g.scale(g.reduce_sum(g.mul(src, src), /*axis=*/1), 1.0f / static_cast<float>(dim)),
                                 {1, kT});
            Value run = g.clamp(g.add(g.matmul(causal_sum, ms), scalar_const(g, np.ballast_sum)), 1e-12f,
                                std::numeric_limits<float>::infinity());
            Value len = g.add(t_plus_1, scalar_const(g, np.ballast_frames));
            Value mult = g.add(g.scale(g.signed_sqrt(g.div(len, run), 1e-12f), np.scale), scalar_const(g, np.offset));
            src = g.clamp(g.mul(src, mult), -5.0f, 5.0f);
        }

        bypass = g.add(bypass, g.scale(src, rscales[static_cast<size_t>(l + 1)]));
    }

    Value delta = g.matmul(bypass, g.weight(weights, base + "._proj_t"));
    g.output("out", g.add(x_full, delta));
    return g;
}

graph::Graph build_enc_proj_graph(const Config& cfg, const TinyAsrWeightStore& weights) {
    using namespace graph;
    Graph g;
    Value x = g.input("x", DType::F32, {kT, cfg.enc_dim()});
    if (cfg.arch == Arch::Zapformer) {
        const RmsNormParams& rn = weights.rms_norm("encoder.out_norm");
        x = g.scale(g.rms_norm(x, rn.eps2), rn.scale);
    }
    x = linear(g, weights, x, "joiner.encoder_proj");
    g.output("out", x);
    return g;
}

// --- Host stack bridge helpers (tiny <50 KB tensors between stacks) ---

HostTensor make_pos_idx(int64_t t, int64_t max_lag) {
    XS_CHECK(t - 1 <= max_lag, "tiny_asr: sequence length ", t, " exceeds stack max_lag ", max_lag);
    HostTensor idx(DType::I32, {t, t});
    int32_t* p = idx.data<int32_t>();
    for (int64_t i = 0; i < t; ++i) {
        for (int64_t j = 0; j < t; ++j) {
            p[i * t + j] = static_cast<int32_t>(max_lag + j - i);
        }
    }
    return idx;
}

void make_edge_indices(int64_t t, int64_t k, HostTensor* edge_l, HostTensor* edge_r) {
    *edge_l = HostTensor(DType::I32, {t});
    *edge_r = HostTensor(DType::I32, {t});
    int32_t* lp = edge_l->data<int32_t>();
    int32_t* rp = edge_r->data<int32_t>();
    for (int64_t i = 0; i < t; ++i) {
        lp[i] = static_cast<int32_t>(i < k ? i : k);
        rp[i] = static_cast<int32_t>(i >= t - k ? (i - (t - k)) : k);
    }
}

void make_causal_inputs(int64_t t, HostTensor* causal_sum, HostTensor* t_plus_1) {
    *causal_sum = HostTensor(DType::F32, {t, t});
    float* cs = causal_sum->data<float>();
    std::fill_n(cs, causal_sum->numel(), 0.0f);
    for (int64_t i = 0; i < t; ++i) {
        std::fill_n(cs + i * t, i + 1, 1.0f);
    }
    *t_plus_1 = HostTensor(DType::F32, {t, 1});
    float* tp = t_plus_1->data<float>();
    for (int64_t i = 0; i < t; ++i) tp[i] = static_cast<float>(i + 1);
}

std::vector<float> simple_downsample(const float* x, int64_t t, int64_t d, const std::vector<float>& w,
                                     int64_t* dt_out) {
    const int64_t ds = static_cast<int64_t>(w.size());
    const int64_t dt = (t + ds - 1) / ds;
    if (dt_out != nullptr) *dt_out = dt;
    std::vector<float> out(static_cast<size_t>(dt * d), 0.0f);
    for (int64_t i = 0; i < dt; ++i) {
        float* dst = out.data() + static_cast<size_t>(i * d);
        for (int64_t k = 0; k < ds; ++k) {
            const int64_t s = std::min(i * ds + k, t - 1);
            const float wk = w[static_cast<size_t>(k)];
            const float* src = x + static_cast<size_t>(s * d);
            for (int64_t c = 0; c < d; ++c) dst[c] += wk * src[c];
        }
    }
    return out;
}

std::vector<float> convert_channels(const float* x, int64_t t, int64_t src_d, int64_t dst_d) {
    std::vector<float> out(static_cast<size_t>(t * dst_d), 0.0f);
    const int64_t m = std::min(src_d, dst_d);
    for (int64_t i = 0; i < t; ++i) {
        std::copy_n(x + static_cast<size_t>(i * src_d), static_cast<size_t>(m),
                    out.data() + static_cast<size_t>(i * dst_d));
    }
    return out;
}

class TinyAsrModel final : public TranscriberModel {
public:
    TinyAsrModel(const std::filesystem::path& dir, Config cfg, std::unique_ptr<TinyAsrWeightStore> weights)
        : cfg_(std::move(cfg)), weights_(std::move(weights)), decoder_(cfg_, *weights_) {
        spec_.id = dir.filename().string();
        if (spec_.id.empty() || spec_.id == ".") spec_.id = "tiny-asr";
        spec_.arch = (cfg_.arch == Arch::Zapformer) ? "tiny_asr_zapformer" : "tiny_asr_zipformer";
        spec_.max_context = 2048;
        spec_.default_sampling.temperature = 0.0f;
        spec_.supports_timestamps = true;
        spec_.needs_hf_tokenizer = false;
        for (const auto& l : cfg_.langs) spec_.supported_languages.push_back(l.code);
    }

    const TranscriberModelSpec& spec() const override { return spec_; }
    const WeightStore& weights() const override { return *weights_; }

    std::vector<graph::Graph> programs() const override {
        std::vector<graph::Graph> progs;
        progs.reserve(kSubBuckets.size() + static_cast<size_t>(cfg_.n_stacks) + 1);
        for (int64_t b : kSubBuckets) {
            progs.push_back(cfg_.arch == Arch::Zipformer ? build_zipformer_subsampler(cfg_, *weights_, b)
                                                         : build_zapformer_subsampler(*weights_, b));
        }
        for (int64_t s = 0; s < cfg_.n_stacks; ++s) {
            progs.push_back(cfg_.arch == Arch::Zipformer ? build_zipformer_stack(cfg_, *weights_, s)
                                                         : build_zapformer_stack(cfg_, *weights_, s));
        }
        progs.push_back(build_enc_proj_graph(cfg_, *weights_));
        return progs;
    }

    TranscriptionResult transcribe(Session& session, const tok::Tokenizer*, const AlignEncoder*,
                                   const TranscriptionRequest& request, const TextCallback& on_text) const override {
        const size_t lang_idx = resolve_language(cfg_, request.language);
        const std::string& lang_code = cfg_.langs[lang_idx].code;

        audio::Audio mono = request.clip;
        if (mono.sample_rate != kSampleRate) {
            mono.samples = audio::resample(mono.samples, mono.sample_rate, kSampleRate);
            mono.sample_rate = kSampleRate;
        }
        const double total_s = static_cast<double>(mono.samples.size()) / static_cast<double>(kSampleRate);

        // Split long audio at quietest 100 ms pauses (<= 20 s per piece, matching tinyasr's full-pass cap).
        const std::vector<std::pair<int64_t, int64_t>> segments = audio::split_at_quiet(mono, kMaxSegmentSeconds);

        TranscriptionResult result;
        result.language = lang_code;
        result.seconds = total_s;
        result.pieces = static_cast<int>(segments.size());

        const bool no_space =
            (cfg_.langs[lang_idx].units == Units::Char || cfg_.langs[lang_idx].units == Units::Khmer);
        const int beam = (request.sampling.temperature > 0.0f) ? 1 : 4;  // default full-context beam=4

        bool cancelled = false;
        std::vector<std::string> seg_texts;
        seg_texts.reserve(segments.size());

        for (size_t si = 0; si < segments.size() && !cancelled; ++si) {
            const auto [seg_lo, seg_hi] = segments[si];
            const size_t seg_len = static_cast<size_t>(seg_hi - seg_lo);
            const double seg_offset_s = static_cast<double>(seg_lo) / static_cast<double>(kSampleRate);
            const double seg_audio_s = static_cast<double>(seg_len) / static_cast<double>(kSampleRate);

            // Pad with 0.8 s trailing silence so the transducer flushes the final word.
            std::vector<float> padded;
            padded.reserve(seg_len + kTailSilenceSamples);
            padded.insert(padded.end(), mono.samples.begin() + seg_lo, mono.samples.begin() + seg_hi);
            padded.resize(seg_len + kTailSilenceSamples, 0.0f);

            const auto enc_t0 = Clock::now();
            int64_t t_mel = 0;
            std::vector<float> feats = extract_fbank(padded, &t_mel);
            if (t_mel < 16) continue;
            const int64_t tc = subsampled_tc(t_mel);
            if (tc <= 0) continue;

            // 1. Subsampler bucket run on device
            size_t bucket_idx = kSubBuckets.size() - 1;
            for (size_t bi = 0; bi < kSubBuckets.size(); ++bi) {
                if (t_mel <= kSubBuckets[bi]) {
                    bucket_idx = bi;
                    break;
                }
            }
            const int64_t bm = kSubBuckets[bucket_idx];
            const int64_t clamped_mel = std::min(t_mel, bm);
            const int64_t clamped_tc = subsampled_tc(clamped_mel);
            const int64_t tc_bucket = subsampled_tc(bm);

            HostTensor mel_in(DType::F32, {1, 1, bm, kMelBins});
            std::fill_n(mel_in.data<float>(), mel_in.numel(), 0.0f);
            std::copy_n(feats.data(), static_cast<size_t>(clamped_mel * kMelBins), mel_in.data<float>());

            HostTensor mask_in(DType::F32, {1, 1, tc_bucket, 1});
            float* mp = mask_in.data<float>();
            for (int64_t i = 0; i < tc_bucket; ++i) mp[i] = (i < clamped_tc) ? 1.0f : 0.0f;

            TensorMap sub_out;
            session.run(bucket_idx, {{"mel", std::move(mel_in)}, {"mask", std::move(mask_in)}}, sub_out);
            const HostTensor& sub_t = sub_out.at("out");
            const int64_t d0 = cfg_.d0();

            // Copy valid rows [0..clamped_tc) and add lang_embed[lang_idx].
            std::vector<float> cur(static_cast<size_t>(clamped_tc * d0));
            std::copy_n(sub_t.data<float>(), cur.size(), cur.data());
            const float* lv = weights_->lang_embed().data() + lang_idx * static_cast<size_t>(d0);
            for (int64_t i = 0; i < clamped_tc; ++i) {
                float* row = cur.data() + static_cast<size_t>(i * d0);
                for (int64_t c = 0; c < d0; ++c) row[c] += lv[c];
            }

            // 2. Encoder stacks + joiner.encoder_proj on device
            HostTensor enc_proj_out = (cfg_.arch == Arch::Zipformer)
                                          ? run_zipformer_encoder(session, std::move(cur), clamped_tc)
                                          : run_zapformer_encoder(session, std::move(cur), clamped_tc);
            const int64_t t_out = enc_proj_out.dim(0);
            result.stats.encode_ms += elapsed_ms(enc_t0);
            result.stats.prompt_tokens += static_cast<int>(t_out);

            // 3. TDT / RNN-T decoding
            const auto dec_t0 = Clock::now();
            const std::vector<EmittedToken> emitted =
                decoder_.decode(enc_proj_out.data<float>(), t_out, lang_idx, beam);
            result.stats.decode_ms += elapsed_ms(dec_t0);
            result.stats.generated_tokens += static_cast<int>(emitted.size());

            DecodedSegment ds = detokenize_segment(cfg_, lang_idx, emitted, seg_offset_s, seg_audio_s);
            if (!ds.text.empty()) {
                if (on_text) {
                    const std::string delta = (!seg_texts.empty() && !no_space) ? (" " + ds.text) : ds.text;
                    if (!on_text(delta)) cancelled = true;
                }
                seg_texts.push_back(std::move(ds.text));
            }
            result.words.insert(result.words.end(), std::make_move_iterator(ds.words.begin()),
                                std::make_move_iterator(ds.words.end()));
        }

        for (size_t i = 0; i < seg_texts.size(); ++i) {
            if (i > 0 && !no_space) result.text += ' ';
            result.text += seg_texts[i];
        }
        if (request.want_segment_timestamps || !result.words.empty()) {
            result.segments = build_segments(result.words, no_space, result.text, result.seconds);
        }
        if (!request.want_word_timestamps) result.words.clear();

        result.finish = cancelled ? FinishReason::Cancelled : FinishReason::Stop;
        return result;
    }

private:
    HostTensor run_zipformer_encoder(Session& session, std::vector<float> cur, int64_t tc) const {
        const size_t stack_base = kSubBuckets.size();
        const size_t proj_prog = stack_base + static_cast<size_t>(cfg_.n_stacks);

        int64_t cd = cfg_.stacks[0].encoder_dim;
        std::vector<std::vector<float>> outs(static_cast<size_t>(cfg_.n_stacks));

        for (int64_t s = 0; s < cfg_.n_stacks; ++s) {
            const StackConfig& sc = cfg_.stacks[static_cast<size_t>(s)];
            if (sc.encoder_dim != cd) {
                cur = convert_channels(cur.data(), tc, cd, sc.encoder_dim);
                cd = sc.encoder_dim;
            }
            const int64_t ds = sc.downsampling_factor;
            int64_t dt = tc;
            std::vector<float> orig;
            std::vector<float> stack_in;
            if (ds == 1) {
                stack_in = cur;
            } else {
                orig = cur;
                stack_in = simple_downsample(cur.data(), tc, cd, weights_->stack_down_w(static_cast<size_t>(s)), &dt);
            }

            HostTensor x_in = HostTensor::from_vector(DType::F32, {dt, cd}, std::move(stack_in));
            HostTensor pos_idx = make_pos_idx(dt, weights_->stack_max_lag(static_cast<size_t>(s)));
            HostTensor edge_l, edge_r;
            make_edge_indices(dt, sc.cnn_module_kernel, &edge_l, &edge_r);

            TensorMap st_out;
            session.run(stack_base + static_cast<size_t>(s),
                        {{"x", std::move(x_in)},
                         {"pos_idx", std::move(pos_idx)},
                         {"edge_l", std::move(edge_l)},
                         {"edge_r", std::move(edge_r)}},
                        st_out);
            const HostTensor& y = st_out.at("out");
            const float* yp = y.data<float>();

            if (ds == 1) {
                cur.assign(yp, yp + y.numel());
            } else {
                const auto& comb = weights_->stack_combine_w(static_cast<size_t>(s));
                cur.resize(static_cast<size_t>(tc * cd));
                for (int64_t i = 0; i < tc; ++i) {
                    const float* yr = yp + static_cast<size_t>((i / ds) * cd);
                    const float* orow = orig.data() + static_cast<size_t>(i * cd);
                    float* dst = cur.data() + static_cast<size_t>(i * cd);
                    for (int64_t c = 0; c < cd; ++c) dst[c] = orow[c] + (yr[c] - orow[c]) * comb[static_cast<size_t>(c)];
                }
            }
            outs[static_cast<size_t>(s)] = cur;
        }

        // Full-dim output combination: last stack, then extra channels of earlier, wider stacks.
        const size_t last = static_cast<size_t>(cfg_.n_stacks - 1);
        struct Piece {
            size_t s;
            int64_t a;
            int64_t b;
        };
        std::vector<Piece> pieces;
        pieces.push_back(Piece{last, 0, cfg_.stacks[last].encoder_dim});
        int64_t od = cfg_.stacks[last].encoder_dim;
        for (int64_t i = static_cast<int64_t>(last) - 1; i >= 0; --i) {
            const int64_t d = cfg_.stacks[static_cast<size_t>(i)].encoder_dim;
            if (d > od) {
                pieces.push_back(Piece{static_cast<size_t>(i), od, d});
                od = d;
            }
        }
        std::vector<float> full(static_cast<size_t>(tc * od));
        for (int64_t i = 0; i < tc; ++i) {
            int64_t o = 0;
            for (const Piece& pc : pieces) {
                const int64_t sd = cfg_.stacks[pc.s].encoder_dim;
                const int64_t len = pc.b - pc.a;
                std::copy_n(outs[pc.s].data() + static_cast<size_t>(i * sd + pc.a), static_cast<size_t>(len),
                            full.data() + static_cast<size_t>(i * od + o));
                o += len;
            }
        }

        int64_t t_out = 0;
        std::vector<float> enc_down = simple_downsample(full.data(), tc, od, weights_->out_down_w(), &t_out);
        HostTensor enc_in = HostTensor::from_vector(DType::F32, {t_out, od}, std::move(enc_down));
        TensorMap proj_out;
        session.run(proj_prog, {{"x", std::move(enc_in)}}, proj_out);
        return std::move(proj_out.at("out"));
    }

    HostTensor run_zapformer_encoder(Session& session, std::vector<float> e, int64_t tc) const {
        const size_t stack_base = kSubBuckets.size();
        const size_t proj_prog = stack_base + static_cast<size_t>(cfg_.n_stacks);
        const int64_t d0 = cfg_.d0();
        const int64_t ds_max = cfg_.max_ds();

        // Pad to multiple of ds_max by repeating the last frame.
        const int64_t t_pad = ((tc + ds_max - 1) / ds_max) * ds_max;
        if (t_pad > tc) {
            e.resize(static_cast<size_t>(t_pad * d0));
            const float* last = e.data() + static_cast<size_t>((tc - 1) * d0);
            for (int64_t i = tc; i < t_pad; ++i) {
                std::copy_n(last, static_cast<size_t>(d0), e.data() + static_cast<size_t>(i * d0));
            }
        }

        for (int64_t s = 0; s < cfg_.n_stacks; ++s) {
            const StackConfig& sc = cfg_.stacks[static_cast<size_t>(s)];
            const int64_t t = t_pad / sc.downsampling_factor;
            const int64_t full_dim = d0 * sc.downsampling_factor;

            // Zero-copy downsample: e (t_pad x d0) is already row-major (t x (ds * d0)).
            HostTensor x_in = HostTensor::from_vector(DType::F32, {t, full_dim}, std::move(e));
            HostTensor pos_idx = make_pos_idx(t, weights_->stack_max_lag(static_cast<size_t>(s)));
            HostTensor causal_sum, t_plus_1;
            make_causal_inputs(t, &causal_sum, &t_plus_1);

            TensorMap st_out;
            session.run(stack_base + static_cast<size_t>(s),
                        {{"x", std::move(x_in)},
                         {"pos_idx", std::move(pos_idx)},
                         {"causal_sum", std::move(causal_sum)},
                         {"t_plus_1", std::move(t_plus_1)}},
                        st_out);
            const HostTensor& y = st_out.at("out");
            e.assign(y.data<float>(), y.data<float>() + y.numel());
        }

        const int64_t out_ds = cfg_.output_downsampling_factor;
        const int64_t t_out = (tc + out_ds - 1) / out_ds;
        const int64_t enc_dim = cfg_.enc_dim();
        e.resize(static_cast<size_t>(t_out * enc_dim));

        HostTensor enc_in = HostTensor::from_vector(DType::F32, {t_out, enc_dim}, std::move(e));
        TensorMap proj_out;
        session.run(proj_prog, {{"x", std::move(enc_in)}}, proj_out);
        return std::move(proj_out.at("out"));
    }

    Config cfg_;
    TranscriberModelSpec spec_;
    std::unique_ptr<TinyAsrWeightStore> weights_;
    TransducerDecoder decoder_;
};

}  // namespace

std::unique_ptr<TranscriberModel> load(const std::filesystem::path& dir, const nlohmann::json& config_json) {
    const std::filesystem::path tokens_path = dir / "tokens.json";
    XS_CHECK(std::filesystem::exists(tokens_path), "tiny_asr: missing tokens.json in '", dir.string(), "'");
    const nlohmann::json tokens_json = cfg::read_json(tokens_path);
    Config cfg = parse_config(config_json, tokens_json);

    std::filesystem::path weights_path = dir / "model.safetensors";
    if (!std::filesystem::exists(weights_path)) weights_path = dir / "model.dequantized.safetensors";
    std::unique_ptr<SafetensorsWeights> base = std::filesystem::exists(weights_path)
                                                   ? SafetensorsWeights::open_file(weights_path)
                                                   : SafetensorsWeights::open_dir(dir);
    auto weights = std::make_unique<TinyAsrWeightStore>(std::move(base), cfg);

    std::string langs_str;
    for (size_t i = 0; i < cfg.langs.size(); ++i) {
        if (i > 0) langs_str += ",";
        langs_str += cfg.langs[i].code;
    }
    log::info("tiny_asr: ", cfg.arch == Arch::Zapformer ? "Zapformer" : "Zipformer", " (", cfg.n_stacks,
              " stacks, vocab=", cfg.vocab_size, ", langs=", langs_str, ", ",
              weights_path.filename().string(), ")");
    return std::make_unique<TinyAsrModel>(dir, std::move(cfg), std::move(weights));
}

}  // namespace xs::tiny_asr
