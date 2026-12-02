#pragma once

// A GGUF file of an image pipeline's DiT (gguf_import::is_image_denoiser_file: unsloth's Qwen-Image-2.1-GGUF files) is
// no model alone: it carries no config, and the pipeline's text encoder, VAE, processor and scheduler are published
// elsewhere. As llama.cpp's -hf takes a model's vision tower from its repository, they are found:
// - the pipeline: ModelSpec::base (a directory, or org/name), else, for -hf, the base_model the DiT repository's model
//   card names. Its files but the weights GGUF files stand in for (the DiT's; the text encoder's when a file of it is
//   found), its configs first.
// - the text encoder's file: ModelSpec::text_encoder (a GGUF file, or org/name[:QUANT]), else a GGUF file of the
//   release the pipeline's text encoder is (gguf_import::image_text_encoder_release), at the DiT file's quantization or
//   else Q8_0: for -hf from the release's `-GGUF` repository under the DiT repository's owner, else under the
//   release's; for a file on disk from beside it. Without one, the pipeline's own text encoder, its weights downloaded.
// docs/decisions/0042.

#include <filesystem>
#include <string>

#include "hub/hf_hub.h"
#include "hub/model_source.h"

namespace xs::hub {

struct PipelineFiles {
    std::filesystem::path base;  // the pipeline's directory
    std::filesystem::path
        text_encoder;      // the text encoder's GGUF file (a split one's first part); empty: the pipeline's
    std::string sources;   // the repositories they came from, at their commits
    bool on_disk = false;  // the user named a directory or file: the pack is filed by its files
};

// `dit`: the DiT's file. `repo`: its repository's listing (-hf), else null; `folder`: for a file on disk, the GGUF
// files beside it (as a listing of its folder), else null.
PipelineFiles pipeline_files(const ModelSpec& spec, const std::filesystem::path& dit, const RepoListing* repo,
                             const RepoListing* folder, const SourceOptions& options);

}  // namespace xs::hub
