#pragma once

// A text-to-image model: a diffusion pipeline in diffusers' layout (model_index.json beside a folder per component).
// The model code builds each component's programs: the text encoder's (a decoder over the prompt's tokens), the
// denoiser's (a prefix program that keys the prompt's rows into KV slots once, and a step program that runs the
// image's latent tokens through every layer over those keys and their own: one flow step a run) and the decoder's
// (latent tokens to pixels: stages of programs per image size, the later ones over windows of rows so its memory
// stays bounded at any size). The image runtime (src/imagegen/) tokenizes, runs the flow schedule's steps on the host
// (guidance included) and turns the decoder's output into an image.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "graph/graph.h"
#include "io/safetensors.h"
#include "tensor/tensor.h"

namespace xs {
namespace tok {
class Tokenizer;
}

// The parts of a pipeline, each with weights of its own (its folder).
enum class ImageComponent : uint8_t { TextEncoder, Denoiser, Decoder };
const char* image_component_name(ImageComponent c);

struct ImageModelSpec {
    std::string id;    // display name, the checkpoint directory name by default
    std::string arch;  // e.g. "qwen_image_21"
    int64_t default_width = 0;
    int64_t default_height = 0;
    int64_t size_multiple = 0;  // an image's width and height are multiples of this
    int64_t min_side = 0;       // ... and at least this
    int64_t max_pixels = 0;     // the largest image (width x height) the model is asked for
    int default_steps = 0;
    int max_steps = 0;
    float default_guidance = 0;  // the guidance scale a request with a negative prompt gets when it names none
    int64_t channels = 0;        // of the image: 3 (RGB) or 4 (RGBA)
    int64_t latent_channels = 0;
    int64_t max_prompt_tokens = 0;  // of one prompt as the text encoder reads it
    std::string tokenizer_dir;      // the tokenizer's folder, relative to the model's
};

// One stage of a decoder (ImageModel::decoder). The first stage's input is "latents" [tokens, latent_channels] (the
// denoiser's); a stage hands its output [1, C, rows, columns] to the next on the device, through a buffer (graph.h)
// the next one reads `window` rows of from row "at" ([1] i32), and writes the rows of its own output it keeps there
// at "place" ([3] i32: the first of its rows to keep, how many, the buffer's row they go to; output "written"). The
// last stage's output is "image" [channels, window's rows, width], values in [-1, 1]. A stage whose `window` is
// fewer than its input's `rows` runs over windows of them: a window's output rows that come from input rows at least
// `halo` rows from both of its edges inside the input are the whole stage's (an edge of the input is no cut), so the
// runtime takes each output row from a window where that holds (run_decoder).
struct DecoderStage {
    graph::Graph program;
    int64_t rows = 0;    // of the stage's input
    int64_t window = 0;  // input rows a run reads: `rows` for a stage run whole
    int64_t halo = 0;
    int64_t scale = 1;            // output rows per input row
    int64_t buffer_elements = 0;  // of the buffer its output goes to (0: the last stage's, the image)
};

// A prompt as the text encoder reads it.
struct PromptTokens {
    std::vector<int32_t> ids;
    int64_t skip = 0;  // leading rows of the encoder's output the denoiser does not read (a template's system turn)
};

class ImageModel {
public:
    virtual ~ImageModel() = default;
    virtual const ImageModelSpec& spec() const = 0;
    virtual const WeightStore& weights(ImageComponent component) const = 0;

    // The text encoder: one program over a prompt's tokens [kT] (KV slots; run once from an empty state), output
    // "hidden" [T, D].
    virtual graph::Graph text_encoder() const = 0;
    virtual PromptTokens prompt_tokens(const tok::Tokenizer& tokenizer, std::string_view prompt) const = 0;
    virtual void text_encoder_inputs(std::span<const int32_t> ids, TensorMap& inputs) const = 0;

    // The denoiser's programs: kPrefixProgram keys a prompt's rows [kT, D] (the text encoder's, past `skip`) into
    // KV slots; kStepProgram reads them and runs a flow step over an image's latent tokens [kT, latent_channels],
    // output "velocity" [T, latent_channels].
    static constexpr size_t kPrefixProgram = 0;
    static constexpr size_t kStepProgram = 1;
    virtual std::vector<graph::Graph> denoiser() const = 0;
    virtual void prefix_inputs(const HostTensor& rows, TensorMap& inputs) const = 0;
    // A step at flow time `sigma` over `latents` [tokens, latent_channels] of a width x height image, after a prompt
    // of `prompt_rows` rows.
    virtual void step_inputs(int64_t width, int64_t height, int64_t prompt_rows, float sigma, const HostTensor& latents,
                             TensorMap& inputs) const = 0;
    // The flow schedule for `steps` steps at this size: steps + 1 values, the last 0 (latents += (s[i + 1] - s[i]) *
    // velocity).
    virtual std::vector<float> sigmas(int64_t width, int64_t height, int steps) const = 0;
    // [tokens, latent_channels] of an image of this size.
    virtual Dims latent_shape(int64_t width, int64_t height) const = 0;

    // The decoder for one image size as stages (DecoderStage); a stage run in windows reads as many rows as keep its
    // widest value within `band_elements` elements, 0 runs each stage whole.
    virtual std::vector<DecoderStage> decoder(int64_t width, int64_t height, int64_t band_elements) const = 0;
};

// Reads <dir>/model_index.json and dispatches on the pipeline class. Throws xs::Error naming unsupported pipelines,
// components and features.
std::unique_ptr<ImageModel> load_image_model(const std::filesystem::path& dir);
std::vector<std::string> supported_image_pipelines();
// True when <dir> holds a diffusion pipeline (model_index.json).
bool is_image_pipeline(const std::filesystem::path& dir);

}  // namespace xs
