#pragma once

// Qwen-Image 2.1 (diffusers QwenImage21Pipeline; transformer_qwenimage21.py, autoencoder_kl_qwenimage21.py,
// pipeline_qwenimage21.py, scheduling_flow_match_euler_discrete.py). Text to image:
//
// - Text encoder: Qwen3-VL's text decoder (Qwen3VLForConditionalGeneration, stock Qwen3-VL-8B-Instruct in the
//   release) over the prompt in the pipeline's chat template, read at its last layer before the final norm; the rows of
//   the template's system turn are dropped.
// - Denoiser: a single-stream DiT. The prompt's rows go through txt_in, the latent tokens through img_in, into one
//   sequence: text causal, the image block bidirectional and seeing every text row (block-causal attention). One shared
//   modulation (scale and gate per sublayer, no shift) from the flow time conditions every block; text rows take
//   t = 0's, so their keys and values are the same every step: the prefix program keys them once, and every flow step
//   runs only the image's tokens over them (the pipeline's prefix KV cache). RoPE on three axes (frame, height, width)
//   over pairs of adjacent channels; text rows advance all three, the image's frame is the text's length and its grid
//   is centred on zero.
// - Decoder: the VAE's decoder (Wan 2.2's design, every causal 3-D convolution an image's 2-D one): 64 latent channels,
//   16x up, residual blocks with RMS norms over channels, a single-head attention at the lowest resolution, pixel-
//   shuffle shortcuts around each upsampling block; RGBA out.
//
// Not read: image conditioning (editing; the vision tower is loaded only as weights the text encoder ignores), the
// VAE's encoder, LoRA adapters.

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "models/image_model.h"
#include "models/qwen3/qwen3.h"

namespace xs::qwen_image {

struct DitConfig {
    int64_t in_channels = 0;  // latent channels in and out (patch_size 1)
    int64_t layers = 0;
    int64_t heads = 0;
    int64_t head_dim = 0;
    int64_t context_dim = 0;  // the text encoder's rows
    int64_t mlp_ratio = 0;
    std::array<int64_t, 3> axes_dims{};  // rotary channels on the frame, height and width axes
    double eps = 1e-6;
    int64_t hidden() const { return heads * head_dim; }
};

struct VaeConfig {
    int64_t z_dim = 0;
    int64_t base_dim = 0;                 // the decoder's (decoder_base_dim)
    std::vector<int64_t> dim_mult;        // per level
    int64_t res_blocks = 0;               // num_res_blocks: each up block holds one more
    std::vector<bool> temporal_upsample;  // per up block that upsamples: its shortcut's frame factor is 2
    int64_t out_channels = 0;
    int64_t scale = 0;  // spatial: 2^(levels - 1)
    std::vector<float> latents_mean;
    std::vector<float> latents_std;
    size_t levels() const { return dim_mult.size(); }
    // Up block i's channels in and out (the decoder's dims: base x [dim_mult[-1]] + dim_mult reversed).
    int64_t up_in(size_t i) const { return base_dim * dim_mult[i == 0 ? levels() - 1 : levels() - i]; }
    int64_t up_out(size_t i) const { return base_dim * dim_mult[levels() - 1 - i]; }
};

// FlowMatchEulerDiscreteScheduler's settings the pipeline reads.
struct SchedulerConfig {
    bool dynamic_shifting = false;
    bool exponential = true;  // time_shift_type: exponential, else linear
    double shift = 1.0;       // without dynamic shifting
    double base_shift = 0.5, max_shift = 1.15;
    int64_t base_seq_len = 256, max_seq_len = 4096;
    double shift_terminal = 0;  // 0: none
    int64_t train_timesteps = 1000;
    std::vector<float> sample_sigmas;  // the pipeline's fixed schedule (model_index.json), empty for none
};

struct Config {
    qwen3::Config text;
    DitConfig dit;
    VaeConfig vae;
    SchedulerConfig scheduler;
};

// Every config of the pipeline at `dir` (model_index.json, text_encoder/, transformer/, vae/ and scheduler/ config
// files); refuses what the model code does not implement by name.
Config parse_config(const std::filesystem::path& dir);

// The flow schedule for `steps` steps over `image_tokens` latent tokens (the pipeline's sigmas through the
// scheduler's set_timesteps, in float32 as numpy computes them): steps + 1 values, the last 0.
std::vector<float> flow_sigmas(const SchedulerConfig& s, int64_t image_tokens, int steps);

// The pipeline's text template around a prompt, and its system turn (the rows the encoder's output loses).
std::string prompt_template(std::string_view prompt);
std::string system_turn();

std::unique_ptr<ImageModel> load(const std::filesystem::path& dir);

// The graph builders (qwen_image_dit.cpp, qwen_image_vae.cpp) over a component's weights.
std::vector<graph::Graph> denoiser_programs(const DitConfig& c, const WeightStore& w);
// The decoder's stages for one image size (ImageModel::decoder): the up blocks in windows of rows whose widest value
// holds at most `band_elements` elements, 0 for each whole.
std::vector<DecoderStage> decoder_stages(const VaeConfig& c, const WeightStore& w, int64_t width, int64_t height,
                                         int64_t band_elements);
// The denoiser programs' host inputs.
void prefix_inputs(const DitConfig& c, const HostTensor& rows, TensorMap& inputs);
void step_inputs(const DitConfig& c, const VaeConfig& vae, int64_t width, int64_t height, int64_t prompt_rows,
                 float sigma, const HostTensor& latents, TensorMap& inputs);

}  // namespace xs::qwen_image
