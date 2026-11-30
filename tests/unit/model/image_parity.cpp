// Parity of a text-to-image pipeline against diffusers (tests/parity/image/qwen_image_reference.py): the prompt's
// tokens and text encoder rows, the denoiser's velocity at the first step from the reference's rows and noise, the
// decoder's image from the reference's final latents, and end to end through the runtime from the reference's noise:
// the latents, the decoder's image and the RGBA bytes. Opt-in: XS_TEST_IMAGE_DIR (a pipeline, e.g. the tiny one
// `qwen_image_reference.py --make-tiny` writes) and XS_IMAGE_FIXTURES.
//
//   XS_PARITY_BACKEND   cpu-ref (default) | sycl
//   XS_PARITY_DEVICE    backend device, e.g. GPU.0
//   XS_PARITY_PRECISION f32 (default) | f16
//   XS_PARITY_TEXT_DEVICE the text encoder's device (default: XS_PARITY_DEVICE): a second GPU for a release whose
//                         text encoder and denoiser do not fit one together

#include <doctest/doctest.h>

#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>

#include "imagegen/runner.h"
#include "parity_util.h"

namespace {

using xs::test::compare;
using xs::test::Compare;
using xs::test::env_or;
using xs::test::read_f32;

std::filesystem::path image_dir() {
    return env_or("XS_TEST_IMAGE_DIR", "");
}
std::filesystem::path fixtures() {
    return env_or("XS_IMAGE_FIXTURES", "");
}
bool enabled() {
    return !image_dir().empty() && std::filesystem::exists(fixtures() / "manifest.json");
}

nlohmann::json manifest() {
    std::ifstream in(fixtures() / "manifest.json");
    return nlohmann::json::parse(in);
}

xs::HostTensor tensor(const nlohmann::json& c, const char* file, xs::Dims shape) {
    const std::vector<float> v = read_f32(fixtures() / c["files"][file].get<std::string>());
    return xs::HostTensor::from_vector(xs::DType::F32, std::move(shape), v);
}

std::span<const float> values(const xs::HostTensor& t) {
    return t.span<float>();
}

bool f32() {
    return env_or("XS_PARITY_PRECISION", "f32") == "f32";
}

xs::SessionOptions options() {
    xs::SessionOptions o = xs::test::parity_options();
    o.sequences = 2;
    return o;
}

}  // namespace

TEST_CASE("image pipeline: the denoiser's first velocity and the decoder's image from the reference's values" *
          doctest::skip(!enabled())) {
    const auto m = manifest();
    const auto model = xs::load_image_model(image_dir());
    auto backend = xs::make_backend(env_or("XS_PARITY_BACKEND", "cpu-ref"));
    const std::vector<xs::graph::Graph> programs = model->denoiser();
    std::vector<const xs::graph::Graph*> list;
    for (const auto& g : programs)
        list.push_back(&g);
    auto dit = backend->compile(list, model->weights(xs::ImageComponent::Denoiser), options());
    const double min_cos = f32() ? 0.99999 : 0.999;
    for (const auto& c : m["cases"]) {
        const std::string name = c["name"];
        CAPTURE(name);
        const int64_t w = c["width"], h = c["height"], tokens = c["tokens"], channels = c["channels"];
        const int64_t rows = c["text_rows"];
        const std::vector<float> tv = read_f32(fixtures() / c["files"]["text"].get<std::string>());
        const xs::HostTensor text =
            xs::HostTensor::from_vector(xs::DType::F32, {rows, static_cast<int64_t>(tv.size()) / rows}, tv);
        const xs::HostTensor noise = tensor(c, "noise", {tokens, channels});
        xs::TensorMap in, out;
        model->prefix_inputs(text, in);
        dit->use(0);
        dit->reset();
        dit->run(xs::ImageModel::kPrefixProgram, in, out);
        in.clear();
        out.clear();
        const std::vector<float> sigmas = c["sigmas"].get<std::vector<float>>();
        model->step_inputs(w, h, rows, sigmas[0], noise, in);
        dit->run(xs::ImageModel::kStepProgram, in, out);
        const xs::HostTensor ref = tensor(c, "velocity0", {tokens, channels});
        const Compare v = compare(values(out.at("velocity")), values(ref));
        MESSAGE(name, ": velocity at sigma ", sigmas[0], " cosine ", v.cosine, ", max |diff| ", v.max_abs);
        CHECK(v.cosine >= min_cos);

        // the decoder whole, and with its up blocks in the smallest windows it takes
        std::vector<float> whole;
        for (const int64_t band : {int64_t{0}, int64_t{1}}) {
            const std::vector<xs::DecoderStage> stages = model->decoder(w, h, band);
            std::vector<const xs::graph::Graph*> stage_list;
            for (const auto& s : stages)
                stage_list.push_back(&s.program);
            auto dec =
                backend->compile(stage_list, model->weights(xs::ImageComponent::Decoder), xs::test::parity_options());
            const xs::HostTensor image = xs::run_decoder(*dec, stages, tensor(c, "latents", {tokens, channels}));
            const xs::HostTensor decoded = tensor(c, "decoded", {model->spec().channels, h, w});
            const Compare d = compare(values(image), values(decoded));
            MESSAGE(name, band == 0 ? ": decoder" : ": decoder in windows", " cosine ", d.cosine, ", max |diff| ",
                    d.max_abs);
            CHECK(d.cosine >= min_cos);
            if (band == 0) {
                const auto got = values(image);
                whole.assign(got.begin(), got.end());
            } else {
                const Compare b = compare(values(image), whole);
                MESSAGE(name, ": windows against whole: max |diff| ", b.max_abs);
                if (f32() && env_or("XS_PARITY_BACKEND", "cpu-ref") == "cpu-ref") CHECK(b.max_abs == 0.0);
            }
        }
    }
}

TEST_CASE("image pipeline matches diffusers end to end from the reference's noise" * doctest::skip(!enabled())) {
    const auto m = manifest();
    xs::ImageRunnerOptions o;
    o.backend = env_or("XS_PARITY_BACKEND", "cpu-ref");
    o.session = xs::test::parity_options();
    o.text_encoder_device = env_or("XS_PARITY_TEXT_DEVICE", "");
    auto runner = xs::ImageRunner::create(image_dir(), o);
    const double min_cos = f32() ? 0.9999 : 0.995;
    for (const auto& c : m["cases"]) {
        const std::string name = c["name"];
        CAPTURE(name);
        const int64_t w = c["width"], h = c["height"], tokens = c["tokens"], channels = c["channels"];
        std::vector<int32_t> ids;
        const xs::HostTensor rows = runner->encode(c["prompt"].get<std::string>(), &ids);
        CHECK(ids == c["input_ids"].get<std::vector<int32_t>>());
        const xs::HostTensor text = tensor(c, "text", rows.shape());
        const Compare t = compare(values(rows), values(text));
        MESSAGE(name, ": text rows cosine ", t.cosine, ", max |diff| ", t.max_abs);
        CHECK(t.cosine >= (f32() ? 0.99999 : 0.999));

        const xs::HostTensor noise = tensor(c, "noise", {tokens, channels});
        xs::ImageRequest r;
        r.prompt = c["prompt"];
        r.width = w;
        r.height = h;
        r.steps = c["steps"];
        r.noise = &noise;
        if (c.contains("negative_prompt")) {
            r.negative_prompt = c["negative_prompt"];
            r.guidance = c["true_cfg_scale"];
        }
        const xs::ImageResult res = runner->generate(r);
        const Compare lat = compare(values(res.latents), values(tensor(c, "latents", {tokens, channels})));
        const Compare dec = compare(values(res.decoded), values(tensor(c, "decoded", {res.channels, h, w})));
        const std::vector<char> rgba = xs::test::read_bytes(fixtures() / c["files"]["rgba"].get<std::string>());
        REQUIRE(rgba.size() == res.pixels.size());
        int worst = 0;
        double mean = 0;
        for (size_t i = 0; i < rgba.size(); ++i) {
            const int d = std::abs(static_cast<int>(static_cast<uint8_t>(rgba[i])) - static_cast<int>(res.pixels[i]));
            worst = std::max(worst, d);
            mean += d;
        }
        mean /= static_cast<double>(rgba.size());
        MESSAGE(name, ": latents cosine ", lat.cosine, ", max |diff| ", lat.max_abs, "; image cosine ", dec.cosine,
                "; RGBA bytes mean |diff| ", mean, ", max ", worst, "; ", res.timing.total_ms, " ms");
        CHECK(lat.cosine >= min_cos);
        CHECK(dec.cosine >= min_cos);
        CHECK(mean <= (f32() ? 0.05 : 2.0));
    }
}
