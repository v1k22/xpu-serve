#include "imagegen/runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>

#include "tokenizer/tokenizer.h"
#include "util/error.h"
#include "util/log.h"

namespace xs {
namespace {

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// latents += dt * velocity, in float32 as the scheduler's step computes it.
void euler(HostTensor& latents, const HostTensor& velocity, float dt) {
    XS_CHECK(velocity.shape() == latents.shape(), "image: a velocity of ", dims_to_string(velocity.shape()),
             " for latents of ", dims_to_string(latents.shape()));
    float* x = latents.data<float>();
    const float* v = velocity.data<float>();
    for (int64_t i = 0; i < latents.numel(); ++i)
        x[i] += dt * v[i];
}

// v_neg + scale (v - v_neg), the pipeline's true CFG.
void guide(HostTensor& velocity, const HostTensor& negative, float scale) {
    float* v = velocity.data<float>();
    const float* n = negative.data<float>();
    for (int64_t i = 0; i < velocity.numel(); ++i)
        v[i] = n[i] + scale * (v[i] - n[i]);
}

}  // namespace

ImageRequest resolve_image_request(const ImageModelSpec& spec, ImageRequest r) {
    if (r.width == 0 && r.height == 0) {
        r.width = spec.default_width;
        r.height = spec.default_height;
    }
    XS_CHECK(r.width > 0 && r.height > 0, "the image size ", r.width, "x", r.height, " is not positive");
    XS_CHECK(r.width % spec.size_multiple == 0 && r.height % spec.size_multiple == 0, "the image size ", r.width, "x",
             r.height, " is not a multiple of ", spec.size_multiple, " on each side");
    XS_CHECK(r.width * r.height <= spec.max_pixels, "the image size ", r.width, "x", r.height, " is past the ",
             spec.max_pixels, " pixels this model makes");
    if (r.steps == 0) r.steps = spec.default_steps;
    XS_CHECK(r.steps >= 1 && r.steps <= spec.max_steps, "the steps must be 1 to ", spec.max_steps, ", got ", r.steps);
    if (r.guidance == 0) r.guidance = spec.default_guidance;
    XS_CHECK(r.guidance >= 1.0f && std::isfinite(r.guidance), "the guidance scale must be at least 1, got ",
             r.guidance);
    XS_CHECK(r.negative_prompt.empty() || r.guidance > 1.0f,
             "a negative prompt is read only with a guidance scale "
             "above 1 (true CFG)");
    return r;
}

HostTensor seeded_noise(const Dims& shape, uint64_t seed) {
    std::mt19937_64 rng(seed);
    const auto uniform = [&rng]() {  // (0, 1]: 53 random bits
        return (static_cast<double>(rng() >> 11) + 1.0) * (1.0 / 9007199254740992.0);
    };
    HostTensor t(DType::F32, shape);
    float* p = t.data<float>();
    const int64_t n = t.numel();
    for (int64_t i = 0; i < n; i += 2) {
        const double r = std::sqrt(-2.0 * std::log(uniform()));
        const double a = 6.283185307179586476925286766559 * uniform();
        p[i] = static_cast<float>(r * std::cos(a));
        if (i + 1 < n) p[i + 1] = static_cast<float>(r * std::sin(a));
    }
    return t;
}

std::unique_ptr<ImageRunner> ImageRunner::create(const std::filesystem::path& dir, const ImageRunnerOptions& options) {
    std::unique_ptr<ImageRunner> r(new ImageRunner());
    r->options_ = options;
    r->model_ = load_image_model(dir);
    const ImageModelSpec& s = r->model_->spec();
    r->tokenizer_ = tok::Tokenizer::load(dir / s.tokenizer_dir);
    r->backend_ = make_backend(options.backend);

    SessionOptions text = options.session;
    if (!options.text_encoder_device.empty()) text.device = options.text_encoder_device;
    text.max_context = s.max_prompt_tokens;
    text.sequences = 1;
    auto start = std::chrono::steady_clock::now();
    const graph::Graph encoder = r->model_->text_encoder();
    r->text_ = r->backend_->compile(encoder, r->model_->weights(ImageComponent::TextEncoder), text);
    log::info("image: text encoder compiled in ", static_cast<int64_t>(ms_since(start)), " ms",
              text.device.empty() ? "" : " on ", text.device);

    // The denoiser's KV slots hold one prompt's rows a sequence: the prompt's, and for guidance the negative's.
    SessionOptions dit = options.session;
    dit.max_context = s.max_prompt_tokens;
    dit.sequences = 2;
    start = std::chrono::steady_clock::now();
    const std::vector<graph::Graph> programs = r->model_->denoiser();
    std::vector<const graph::Graph*> list;
    for (const graph::Graph& g : programs)
        list.push_back(&g);
    r->denoiser_ = r->backend_->compile(list, r->model_->weights(ImageComponent::Denoiser), dit);
    log::info("image: denoiser compiled in ", static_cast<int64_t>(ms_since(start)), " ms");
    return r;
}

ImageRunner::~ImageRunner() = default;

HostTensor ImageRunner::encode(std::string_view prompt, std::vector<int32_t>* ids) {
    const PromptTokens p = model_->prompt_tokens(*tokenizer_, prompt);
    if (ids != nullptr) *ids = p.ids;
    TensorMap inputs, outputs;
    model_->text_encoder_inputs(p.ids, inputs);
    text_->reset();
    text_->run(inputs, outputs);
    text_->reset();
    const HostTensor& hidden = outputs.at("hidden");
    return rows_of(hidden, p.skip, hidden.dim(0) - p.skip);
}

Session& ImageRunner::decoder(int64_t width, int64_t height, double* compile_ms) {
    const std::pair<int64_t, int64_t> size{width, height};
    for (auto it = decoders_.begin(); it != decoders_.end(); ++it) {
        if (it->first == size) {
            decoders_.splice(decoders_.begin(), decoders_, it);
            return *decoders_.front().second;
        }
    }
    while (!decoders_.empty() && decoders_.size() >= std::max<size_t>(options_.decoders, 1))
        decoders_.pop_back();
    const auto start = std::chrono::steady_clock::now();
    const graph::Graph g = model_->decoder(width, height);
    SessionOptions o = options_.session;
    o.sequences = 1;
    decoders_.emplace_front(size, backend_->compile(g, model_->weights(ImageComponent::Decoder), o));
    *compile_ms = ms_since(start);
    log::info("image: decoder for ", width, "x", height, " compiled in ", static_cast<int64_t>(*compile_ms), " ms");
    return *decoders_.front().second;
}

ImageResult ImageRunner::generate(const ImageRequest& request) {
    const auto start = std::chrono::steady_clock::now();
    const ImageRequest r = resolve_image_request(spec(), request);
    const bool guided = r.guidance > 1.0f;
    ImageResult out;
    out.width = r.width;
    out.height = r.height;
    out.channels = spec().channels;
    out.timing.steps = r.steps;

    const HostTensor rows = encode(r.prompt, &out.prompt_ids);
    HostTensor negative_rows;
    if (guided) negative_rows = encode(r.negative_prompt);
    out.timing.encode_ms = ms_since(start);

    auto phase = std::chrono::steady_clock::now();
    const auto prefix = [&](int64_t sequence, const HostTensor& prompt_rows) {
        TensorMap inputs, outputs;
        model_->prefix_inputs(prompt_rows, inputs);
        denoiser_->use(sequence);
        denoiser_->reset();
        const std::string only[] = {"hidden"};
        denoiser_->run(ImageModel::kPrefixProgram, inputs, outputs, only);
    };
    prefix(0, rows);
    if (guided) prefix(1, negative_rows);
    out.timing.prefix_ms = ms_since(phase);

    phase = std::chrono::steady_clock::now();
    const Dims shape = model_->latent_shape(r.width, r.height);
    HostTensor latents = r.noise != nullptr ? r.noise->clone() : seeded_noise(shape, r.seed);
    XS_CHECK(latents.dtype() == DType::F32 && latents.shape() == shape, "image: the noise must be f32 ",
             dims_to_string(shape), ", got ", dims_to_string(latents.shape()));
    const std::vector<float> sigmas = model_->sigmas(r.width, r.height, r.steps);
    const auto velocity = [&](int64_t sequence, int64_t prompt_rows, float sigma) {
        TensorMap inputs, outputs;
        model_->step_inputs(r.width, r.height, prompt_rows, sigma, latents, inputs);
        denoiser_->use(sequence);
        denoiser_->run(ImageModel::kStepProgram, inputs, outputs);
        return outputs.at("velocity");
    };
    for (size_t i = 0; i + 1 < sigmas.size(); ++i) {
        HostTensor v = velocity(0, rows.dim(0), sigmas[i]);
        if (guided) guide(v, velocity(1, negative_rows.dim(0), sigmas[i]), r.guidance);
        euler(latents, v, sigmas[i + 1] - sigmas[i]);
    }
    denoiser_->use(0);
    out.timing.denoise_ms = ms_since(phase);

    phase = std::chrono::steady_clock::now();
    double compile_ms = 0;
    Session& dec = decoder(r.width, r.height, &compile_ms);
    {
        TensorMap inputs, outputs;
        inputs["latents"] = latents;
        dec.run(inputs, outputs);
        out.decoded = outputs.at("image");
    }
    // VaeImageProcessor.postprocess: x / 2 + 0.5 clamped to [0, 1], times 255, rounded half to even (numpy).
    const int64_t c = out.channels, hw = r.width * r.height;
    XS_CHECK(out.decoded.shape() == (Dims{c, r.height, r.width}), "image: the decoder gave ",
             dims_to_string(out.decoded.shape()));
    out.pixels.resize(static_cast<size_t>(hw * c));
    const float* d = out.decoded.data<float>();
    for (int64_t ch = 0; ch < c; ++ch) {
        for (int64_t p = 0; p < hw; ++p) {
            const float v = std::clamp(d[ch * hw + p] * 0.5f + 0.5f, 0.0f, 1.0f);
            out.pixels[static_cast<size_t>(p * c + ch)] = static_cast<uint8_t>(std::nearbyint(v * 255.0f));
        }
    }
    out.latents = std::move(latents);
    out.timing.decode_ms = ms_since(phase);
    out.timing.total_ms = ms_since(start);
    return out;
}

double ImageRunner::warm_up(int64_t width, int64_t height, int steps) {
    const auto start = std::chrono::steady_clock::now();
    ImageRequest r;
    r.prompt = "warm up";
    r.width = width;
    r.height = height;
    r.steps = steps;
    generate(r);
    return ms_since(start);
}

}  // namespace xs
