// Qwen-Image 2.1's VAE decoder in stages (qwen_image::decoder_stages, run_decoder): a small decoder of random weights
// gives the same image with its up blocks run whole and in windows of rows of every size it takes, on cpu-ref, at
// image sizes whose rows are and are not a whole number of windows. Planted: a halo one row short.

#include <doctest/doctest.h>

#include <random>

#include "backend/backend_test_util.h"
#include "backend/cpu_ref/cpu_backend.h"
#include "imagegen/runner.h"
#include "models/qwen_image/qwen_image.h"
#include "util/error.h"

namespace {

using xs::qwen_image::VaeConfig;

VaeConfig tiny_vae() {
    VaeConfig c;
    c.z_dim = 4;
    c.base_dim = 4;
    c.dim_mult = {1, 2, 2};
    c.res_blocks = 1;
    c.temporal_upsample = {false, true};
    c.out_channels = 3;
    c.scale = 4;
    c.latents_mean = {0.1f, -0.2f, 0.0f, 0.3f};
    c.latents_std = {1.5f, 0.8f, 1.0f, 2.0f};
    return c;
}

// Every weight the decoder reads, random.
xs::test::MemoryWeights tiny_weights(const VaeConfig& c) {
    xs::test::MemoryWeights w;
    std::mt19937 rng(5);
    const auto add = [&](const std::string& name, xs::Dims shape, float scale, float offset = 0.0f) {
        std::uniform_real_distribution<float> u(-scale, scale);
        std::vector<float> v(static_cast<size_t>(xs::numel(shape)));
        for (float& x : v)
            x = offset + u(rng);
        w.add(name, xs::HostTensor::from_vector(xs::DType::F32, shape, v));
    };
    const auto conv = [&](const std::string& p, int64_t in, int64_t out, int64_t k) {
        add(p + ".weight", {out, in, k, k}, 1.0f / static_cast<float>(in * k));
        add(p + ".bias", {out}, 0.1f);
    };
    const auto residual = [&](const std::string& p, int64_t in, int64_t out) {
        if (in != out) conv(p + "conv_shortcut", in, out, 1);
        add(p + "norm1.gamma", {in, 1, 1}, 0.2f, 1.0f);
        conv(p + "conv1", in, out, 3);
        add(p + "norm2.gamma", {out, 1, 1}, 0.2f, 1.0f);
        conv(p + "conv2", out, out, 3);
    };
    conv("post_quant_conv", c.z_dim, c.z_dim, 1);
    const int64_t mid = c.up_in(0);
    conv("decoder.conv_in", c.z_dim, mid, 3);
    residual("decoder.mid_block.resnets.0.", mid, mid);
    add("decoder.mid_block.attentions.0.norm.gamma", {mid, 1, 1}, 0.2f, 1.0f);
    conv("decoder.mid_block.attentions.0.to_qkv", mid, 3 * mid, 1);
    conv("decoder.mid_block.attentions.0.proj", mid, mid, 1);
    residual("decoder.mid_block.resnets.1.", mid, mid);
    for (size_t i = 0; i < c.levels(); ++i) {
        const std::string p = "decoder.up_blocks." + std::to_string(i) + ".";
        for (int64_t j = 0; j <= c.res_blocks; ++j)
            residual(p + "resnets." + std::to_string(j) + ".", j == 0 ? c.up_in(i) : c.up_out(i), c.up_out(i));
        if (i + 1 < c.levels()) conv(p + "upsampler.resample.1", c.up_out(i), c.up_out(i), 3);
    }
    add("decoder.norm_out.gamma", {c.up_out(c.levels() - 1), 1, 1}, 0.2f, 1.0f);
    conv("decoder.conv_out", c.up_out(c.levels() - 1), c.out_channels, 3);
    return w;
}

xs::HostTensor decode(const std::vector<xs::DecoderStage>& stages, const xs::WeightStore& w,
                      const xs::HostTensor& latents) {
    std::vector<const xs::graph::Graph*> programs;
    for (const auto& s : stages)
        programs.push_back(&s.program);
    xs::SessionOptions o;
    o.precision = xs::DType::F32;
    const auto session = xs::make_cpu_ref_backend()->compile(programs, w, o);
    return xs::run_decoder(*session, stages, latents);
}

}  // namespace

TEST_CASE("qwen-image decoder: its up blocks in windows of rows give the whole decoder's image") {
    const VaeConfig c = tiny_vae();
    const auto w = tiny_weights(c);
    for (const auto& [width, height] : {std::pair<int64_t, int64_t>{24, 152}, {16, 200}}) {
        CAPTURE(width);
        CAPTURE(height);
        std::mt19937 rng(7);
        std::normal_distribution<float> n(0.0f, 1.0f);
        xs::HostTensor latents(xs::DType::F32, {(height / 4) * (width / 4), c.z_dim});
        for (float& v : latents.span<float>())
            v = n(rng);
        const auto whole_stages = xs::qwen_image::decoder_stages(c, w, width, height, 0);
        REQUIRE(whole_stages.size() == 1);  // one program
        const xs::HostTensor whole = decode(whole_stages, w, latents);
        REQUIRE(whole.shape() == (xs::Dims{3, height, width}));
        const std::vector<float> ref(whole.data<float>(), whole.data<float>() + whole.numel());

        int64_t banded_stages = 0, merged_stages = 0;
        for (const int64_t band : {int64_t{1}, int64_t{4000}, int64_t{12000}, int64_t{30000}}) {
            CAPTURE(band);
            auto stages = xs::qwen_image::decoder_stages(c, w, width, height, band);
            std::string plan;
            merged_stages += stages.size() > 1 && stages[0].scale > 1 ? 1 : 0;  // the head with blocks after it
            for (const auto& s : stages) {
                banded_stages += s.window < s.rows ? 1 : 0;
                plan += xs::str_cat(" ", s.rows, "/", s.window, "x", s.scale);
            }
            MESSAGE(width, "x", height, " in ", band, ":", plan);
            const xs::HostTensor image = decode(stages, w, latents);
            REQUIRE(image.shape() == whole.shape());
            CHECK(std::equal(ref.begin(), ref.end(), image.data<float>()));

            // planted: windows that trust one row too many past a cut
            bool cut = false;
            for (auto& s : stages) {
                if (s.window < s.rows) {
                    s.halo -= 1;
                    cut = true;
                }
            }
            if (cut) {
                const xs::HostTensor wrong = decode(stages, w, latents);
                CHECK_FALSE(std::equal(ref.begin(), ref.end(), wrong.data<float>()));
            }
        }
        CHECK(banded_stages >= 3);
        CHECK(merged_stages >= 1);
    }
}
