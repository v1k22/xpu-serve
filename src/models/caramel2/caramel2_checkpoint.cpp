#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "io/safetensors.h"
#include "models/caramel2/caramel2.h"
#include "util/error.h"
#include "util/half.h"
#include "util/log.h"

namespace xs::caramel2 {

namespace {

namespace fs = std::filesystem;

class CaramelWeights final : public WeightStore {
public:
    const TensorView* find(const std::string& name) const override {
        const auto it = views_.find(name);
        return it == views_.end() ? nullptr : &it->second;
    }
    std::vector<std::string> names() const override {
        std::vector<std::string> out;
        out.reserve(views_.size());
        for (const auto& [name, _] : views_) out.push_back(name);
        return out;
    }

    void show(const std::string& name, const TensorView& v) { views_[name] = v; }
    void own(const std::string& name, HostTensor t) {
        owned_[name] = std::move(t);
        views_[name] = owned_[name].view();
    }

    std::unique_ptr<SafetensorsFile> model_file;
    std::unique_ptr<SafetensorsFile> vocoder_file;

private:
    std::map<std::string, TensorView> views_;
    std::map<std::string, HostTensor> owned_;
};

const TensorView& get_tensor(const SafetensorsFile& f, const std::string& name) {
    const auto it = f.tensors().find(name);
    if (it == f.tensors().end()) fail(f.path().string(), ": missing tensor '", name, "'");
    return it->second;
}

std::vector<float> read_f32(const TensorView& v, const std::string& what) {
    const size_t n = static_cast<size_t>(v.numel());
    std::vector<float> out(n);
    if (v.dtype == DType::F32) {
        std::copy_n(static_cast<const float*>(v.data), n, out.data());
    } else if (v.dtype == DType::BF16) {
        convert_bf16_to_f32(static_cast<const uint16_t*>(v.data), out.data(), n);
    } else if (v.dtype == DType::F16) {
        convert_f16_to_f32(static_cast<const uint16_t*>(v.data), out.data(), n);
    } else {
        fail("caramel2: unsupported float dtype ", dtype_name(v.dtype), " for ", what);
    }
    return out;
}

// Convert MLX Conv1d weight [O, K, I] -> NCHW Conv2d weight [O, I, 1, K].
HostTensor mlx_conv1d_to_nchw(const TensorView& v, const std::string& what) {
    XS_CHECK(v.shape.size() == 3, "caramel2: ", what, " must be 3-D [O, K, I], got ", dims_to_string(v.shape));
    const int64_t o = v.shape[0], k = v.shape[1], in = v.shape[2];
    const std::vector<float> src = read_f32(v, what);
    HostTensor dst(DType::F32, {o, in, 1, k});
    float* dp = dst.data<float>();
    for (int64_t co = 0; co < o; ++co) {
        for (int64_t ci = 0; ci < in; ++ci) {
            for (int64_t j = 0; j < k; ++j) {
                dp[(co * in + ci) * k + j] = src[(co * k + j) * in + ci];
            }
        }
    }
    return dst;
}

// Convert MLX ConvTranspose1d weight [O, 2*s, I] (stride s, causal trim=s) into polyphase NCHW Conv2d weight
// [O * s, I, 1, 2]: tap 1 reads x[t] (kernel tap p), tap 0 reads x[t - 1] (kernel tap p + s).
HostTensor mlx_conv_transpose_to_polyphase(const TensorView& v, int64_t stride, const std::string& what) {
    XS_CHECK(v.shape.size() == 3 && v.shape[1] == 2 * stride, "caramel2: ", what, " shape ", dims_to_string(v.shape),
             " does not match stride ", stride);
    const int64_t o = v.shape[0], kk = v.shape[1], in = v.shape[2];
    const std::vector<float> src = read_f32(v, what);
    HostTensor dst(DType::F32, {o * stride, in, 1, 2});
    float* dp = dst.data<float>();
    for (int64_t co = 0; co < o; ++co) {
        for (int64_t p = 0; p < stride; ++p) {
            for (int64_t ci = 0; ci < in; ++ci) {
                float* tap = dp + ((co * stride + p) * in + ci) * 2;
                tap[1] = src[(co * kk + p) * in + ci];
                tap[0] = src[(co * kk + p + stride) * in + ci];
            }
        }
    }
    return dst;
}

// Transpose precomputed voice KV cache from [L, 1, H, T, D] -> [T, L * H, D] F32.
HostTensor transpose_voice_kv(const TensorView& v, int64_t expect_layers, int64_t expect_kv_heads,
                              int64_t expect_head_dim, const std::string& what) {
    XS_CHECK(v.shape.size() == 5 && v.shape[0] == expect_layers && v.shape[1] == 1 && v.shape[2] == expect_kv_heads &&
                 v.shape[4] == expect_head_dim,
             "caramel2: voice tensor ", what, " has shape ", dims_to_string(v.shape), ", expected [", expect_layers,
             ", 1, ", expect_kv_heads, ", T, ", expect_head_dim, "]");
    const int64_t L = v.shape[0], H = v.shape[2], T = v.shape[3], D = v.shape[4];
    const std::vector<float> src = read_f32(v, what);
    HostTensor dst(DType::F32, {T, L * H, D});
    float* dp = dst.data<float>();
    for (int64_t l = 0; l < L; ++l) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t t = 0; t < T; ++t) {
                const float* srow = src.data() + ((l * H + h) * T + t) * D;
                float* drow = dp + (t * (L * H) + (l * H + h)) * D;
                std::copy_n(srow, D, drow);
            }
        }
    }
    return dst;
}

}  // namespace

CheckpointData load_checkpoint(const fs::path& dir, const Config& cfg) {
    auto store = std::make_unique<CaramelWeights>();

    // 1. Acoustic model weights (model.safetensors, BF16 zero-copy mmap)
    const fs::path model_path = dir / "model.safetensors";
    XS_CHECK(fs::exists(model_path), "caramel2: missing ", model_path.string());
    store->model_file = std::make_unique<SafetensorsFile>(model_path);
    for (const auto& [name, view] : store->model_file->tensors()) {
        store->show(name, view);
    }

    // 2. Causal DAC vocoder weights (vocoder.safetensors, F32 MLX -> NCHW + polyphase + Snake beta)
    const fs::path voc_path = dir / "vocoder.safetensors";
    XS_CHECK(fs::exists(voc_path), "caramel2: missing ", voc_path.string());
    store->vocoder_file = std::make_unique<SafetensorsFile>(voc_path);
    const SafetensorsFile& vf = *store->vocoder_file;

    const auto add_snake = [&](const std::string& dst_name, const std::string& src_name) {
        const std::vector<float> a = read_f32(get_tensor(vf, src_name), src_name);
        const auto c = static_cast<int64_t>(a.size());
        HostTensor alpha(DType::F32, {c}), beta(DType::F32, {c});
        for (int64_t i = 0; i < c; ++i) {
            alpha.data<float>()[i] = a[static_cast<size_t>(i)];
            beta.data<float>()[i] = 1.0f / (a[static_cast<size_t>(i)] + 1e-9f);
        }
        store->own("voc." + dst_name + ".alpha", std::move(alpha));
        store->own("voc." + dst_name + ".beta", std::move(beta));
    };

    const auto add_1d_f32 = [&](const std::string& dst_name, const std::string& src_name, Dims shape) {
        const std::vector<float> vals = read_f32(get_tensor(vf, src_name), src_name);
        XS_CHECK(static_cast<int64_t>(vals.size()) == numel(shape), "caramel2: ", src_name, " size mismatch");
        store->own("voc." + dst_name, HostTensor::from_vector(DType::F32, std::move(shape), vals));
    };

    store->own("voc.in0.w", mlx_conv1d_to_nchw(get_tensor(vf, "in0.w"), "in0.w"));
    add_1d_f32("in0.b", "in0.b", {get_tensor(vf, "in0.b").numel()});
    store->own("voc.in1.w", mlx_conv1d_to_nchw(get_tensor(vf, "in1.w"), "in1.w"));
    add_1d_f32("in1.b", "in1.b", {get_tensor(vf, "in1.b").numel()});

    for (size_t bi = 0; bi < cfg.vocoder_rates.size(); ++bi) {
        const std::string bp = "b" + std::to_string(bi);
        const int64_t stride = cfg.vocoder_rates[bi];
        const int64_t c_in = get_tensor(vf, bp + ".sr_scale").numel();
        const int64_t c_out = get_tensor(vf, bp + ".up_b").numel();

        add_1d_f32(bp + ".sr_scale", bp + ".sr_scale", {1, c_in, 1, 1});
        add_1d_f32(bp + ".sr_bias", bp + ".sr_bias", {1, c_in, 1, 1});
        add_snake(bp + ".up_a", bp + ".up_a");
        store->own("voc." + bp + ".up_w",
                   mlx_conv_transpose_to_polyphase(get_tensor(vf, bp + ".up_w"), stride, bp + ".up_w"));
        add_1d_f32(bp + ".up_b", bp + ".up_b", {1, c_out, 1, 1});

        for (int ri = 0; ri < 3; ++ri) {
            const std::string rp = bp + ".r" + std::to_string(ri);
            add_snake(rp + ".a0", rp + ".a0");
            store->own("voc." + rp + ".w1", mlx_conv1d_to_nchw(get_tensor(vf, rp + ".w1"), rp + ".w1"));
            add_1d_f32(rp + ".b1", rp + ".b1", {c_out});
            add_snake(rp + ".a2", rp + ".a2");
            store->own("voc." + rp + ".w3", mlx_conv1d_to_nchw(get_tensor(vf, rp + ".w3"), rp + ".w3"));
            add_1d_f32(rp + ".b3", rp + ".b3", {c_out});
        }
    }

    add_snake("out.a", "out.a");
    store->own("voc.out.w", mlx_conv1d_to_nchw(get_tensor(vf, "out.w"), "out.w"));
    add_1d_f32("out.b", "out.b", {get_tensor(vf, "out.b").numel()});

    // 3. Built-in voice KV prefixes (voices.safetensors)
    const fs::path voices_path = dir / "voices.safetensors";
    XS_CHECK(fs::exists(voices_path), "caramel2: missing ", voices_path.string());
    const SafetensorsFile voices_file(voices_path);
    std::set<std::string> found_voices;
    for (const auto& [k, _] : voices_file.tensors()) {
        const size_t dot = k.rfind('.');
        if (dot != std::string::npos && k.substr(dot) == ".bk") {
            found_voices.insert(k.substr(0, dot));
        }
    }
    XS_CHECK(!found_voices.empty(), "caramel2: no voices found in ", voices_path.string());

    CheckpointData data;
    data.voice_names.push_back("default");
    for (const std::string& vname : found_voices) {
        VoicePrefix vp;
        vp.name = vname;
        const TensorView& bk_v = get_tensor(voices_file, vname + ".bk");
        vp.ref_len = bk_v.shape[3];
        vp.bk = transpose_voice_kv(bk_v, cfg.backbone.num_layers, cfg.backbone.num_kv_heads, cfg.backbone.head_dim,
                                   vname + ".bk");
        vp.bv = transpose_voice_kv(get_tensor(voices_file, vname + ".bv"), cfg.backbone.num_layers,
                                   cfg.backbone.num_kv_heads, cfg.backbone.head_dim, vname + ".bv");
        vp.rk = transpose_voice_kv(get_tensor(voices_file, vname + ".rk"), cfg.backbone.residual_layers,
                                   cfg.backbone.num_kv_heads, cfg.backbone.head_dim, vname + ".rk");
        vp.rv = transpose_voice_kv(get_tensor(voices_file, vname + ".rv"), cfg.backbone.residual_layers,
                                   cfg.backbone.num_kv_heads, cfg.backbone.head_dim, vname + ".rv");
        if (voices_file.tensors().count(vname + ".vec")) {
            vp.vec = read_f32(get_tensor(voices_file, vname + ".vec"), vname + ".vec");
        }
        data.voices.emplace(vname, std::move(vp));
        data.voice_names.push_back(vname);
    }
    data.default_voice =
        data.voices.count("caramel-2-female") ? "caramel-2-female" : data.voices.begin()->first;
    data.weights = std::move(store);

    log::info("caramel2: loaded ", data.weights->names().size(), " weights and ", data.voices.size(),
              " voices (default: ", data.default_voice, ")");
    return data;
}

}  // namespace xs::caramel2
