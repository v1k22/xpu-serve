#include <cstring>

#include "models/config_util.h"
#include "models/qwen_image/qwen_image.h"
#include "tokenizer/tokenizer.h"
#include "util/error.h"
#include "util/log.h"

namespace xs::qwen_image {
namespace {

namespace fs = std::filesystem;

// The release's largest image (2528 x 1696, its 3:2 size).
constexpr int64_t kMaxPixels = 2528 * 1696;
constexpr int64_t kMaxPromptTokens = 2048;
constexpr int kMaxSteps = 200;

class QwenImage final : public ImageModel {
public:
    QwenImage(const fs::path& dir, Config cfg)
        : cfg_(std::move(cfg)),
          text_weights_(SafetensorsWeights::open_dir(dir / "text_encoder")),
          dit_weights_(SafetensorsWeights::open_dir(dir / "transformer")),
          vae_weights_(SafetensorsWeights::open_dir(dir / "vae")),
          text_(cfg_.text, *text_weights_, "model.language_model.", "lm_head.weight") {
        spec_.id = cfg::model_id(dir);
        spec_.arch = "qwen_image_21";
        spec_.default_width = spec_.default_height = 1024;
        spec_.size_multiple = 2 * cfg_.vae.scale;  // the latent grid's sides are even (prepare_latents)
        // 4 latents a side at least: a flow step of 16 tokens or more, which the backend plans as a long step (f16
        // values between its matrix-engine kernels, Graph::min_tokens)
        spec_.min_side = 4 * cfg_.vae.scale;
        spec_.max_pixels = kMaxPixels;
        spec_.default_steps =
            cfg_.scheduler.sample_sigmas.empty() ? 40 : static_cast<int>(cfg_.scheduler.sample_sigmas.size());
        spec_.max_steps = cfg_.scheduler.sample_sigmas.empty() ? kMaxSteps : spec_.default_steps;
        spec_.default_guidance = 1.0f;  // the pipeline's true_cfg_scale: no guidance unless asked for
        spec_.channels = cfg_.vae.out_channels;
        spec_.latent_channels = cfg_.dit.in_channels;
        spec_.max_prompt_tokens = kMaxPromptTokens;
        spec_.tokenizer_dir = "processor";
    }

    const ImageModelSpec& spec() const override { return spec_; }

    const WeightStore& weights(ImageComponent c) const override {
        switch (c) {
            case ImageComponent::TextEncoder:
                return *text_weights_;
            case ImageComponent::Denoiser:
                return *dit_weights_;
            case ImageComponent::Decoder:
                return *vae_weights_;
        }
        fail("qwen_image: no such component");
    }

    // The decoder's last layer before its final norm, every row (hidden_states[-1] as the pipeline reads it).
    graph::Graph text_encoder() const override {
        graph::Graph g;
        const qwen3::Decoder::Inputs in = text_.inputs(g);
        g.output("hidden", text_.layers(g, text_.embed(g, in.ids), in.pos));
        g.validate();
        return g;
    }

    PromptTokens prompt_tokens(const tok::Tokenizer& tokenizer, std::string_view prompt) const override {
        PromptTokens p;
        p.ids = tokenizer.encode(prompt_template(prompt));
        p.skip = static_cast<int64_t>(tokenizer.encode(system_turn()).size());
        XS_CHECK(static_cast<int64_t>(p.ids.size()) > p.skip,
                 "qwen_image: the template's system turn does not "
                 "tokenize as the start of the prompt");
        if (static_cast<int64_t>(p.ids.size()) > spec_.max_prompt_tokens) {
            fail("the prompt is ", p.ids.size(), " tokens in the model's template; at most ", spec_.max_prompt_tokens,
                 " are read");
        }
        return p;
    }

    void text_encoder_inputs(std::span<const int32_t> ids, TensorMap& inputs) const override {
        text_.token_inputs(ids, 0, inputs);
    }

    // The step program always runs an image's tokens, at least min_side's square of latents.
    std::vector<graph::Graph> denoiser() const override {
        std::vector<graph::Graph> programs = denoiser_programs(cfg_.dit, *dit_weights_);
        const int64_t side = spec_.min_side / cfg_.vae.scale;
        programs[kStepProgram].set_min_tokens(side * side);
        return programs;
    }

    void prefix_inputs(const HostTensor& rows, TensorMap& inputs) const override {
        qwen_image::prefix_inputs(cfg_.dit, rows, inputs);
    }

    void step_inputs(int64_t width, int64_t height, int64_t prompt_rows, float sigma, const HostTensor& latents,
                     TensorMap& inputs) const override {
        qwen_image::step_inputs(cfg_.dit, cfg_.vae, width, height, prompt_rows, sigma, latents, inputs);
    }

    std::vector<float> sigmas(int64_t width, int64_t height, int steps) const override {
        return flow_sigmas(cfg_.scheduler, latent_shape(width, height)[0], steps);
    }

    Dims latent_shape(int64_t width, int64_t height) const override {
        XS_CHECK(width % spec_.size_multiple == 0 && height % spec_.size_multiple == 0, "qwen_image: ", width, "x",
                 height, " is not a multiple of ", spec_.size_multiple);
        return {(height / cfg_.vae.scale) * (width / cfg_.vae.scale), cfg_.dit.in_channels};
    }

    std::vector<DecoderStage> decoder(int64_t width, int64_t height, int64_t band_elements) const override {
        return decoder_stages(cfg_.vae, *vae_weights_, width, height, band_elements);
    }

private:
    Config cfg_;
    std::unique_ptr<SafetensorsWeights> text_weights_, dit_weights_, vae_weights_;
    qwen3::Decoder text_;
    ImageModelSpec spec_;
};

}  // namespace

std::unique_ptr<ImageModel> load(const fs::path& dir) {
    Config cfg = parse_config(dir);
    XS_CHECK(fs::exists(dir / "processor" / "tokenizer.json") || fs::exists(dir / "processor" / "vocab.json"),
             "qwen_image: ", (dir / "processor").string(), " holds no tokenizer");
    auto model = std::make_unique<QwenImage>(dir, std::move(cfg));
    const ImageModelSpec& s = model->spec();
    log::info("image model ", s.id, " (", s.arch, "): ", s.channels == 4 ? "RGBA" : "RGB", ", ", s.default_width, "x",
              s.default_height, " and ", s.default_steps, " steps by default");
    return model;
}

}  // namespace xs::qwen_image
