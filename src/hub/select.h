#pragma once

// Which files of a Hugging Face repository xpu-serve needs: a checkpoint's safetensors and the files beside them, or
// one GGUF file of a repository of them.

#include <string>
#include <string_view>
#include <vector>

#include "hub/hf_hub.h"

namespace xs::hub {

// "org/name", "org/name:QUANT" (a GGUF file of the repository, by its quantization: Q4_K_M, UD-Q4_K_XL, BF16, ...),
// either with "@revision" after the name (a branch, tag or commit; main by default).
struct HubSpec {
    std::string repo;
    std::string revision = "main";
    std::string quant;
    std::string name() const;  // as given, without the revision: what /v1/models calls the model
};
HubSpec parse_hub_spec(std::string_view text);

// A model, or a drafter for one (a GGUF repository's drafter files are its `mtp-*.gguf` and `dspark-*.gguf`).
enum class FileRole { Model, Drafter };

struct Selection {
    std::vector<std::string> paths;  // to download
    std::string gguf;                // the GGUF file among them (a split one's first part); empty for a checkpoint
    std::string subpath;             // optional subfolder within the snapshot holding the selected checkpoint
};

// A checkpoint: every file but other formats' weights (PyTorch, ONNX, OpenVINO, TensorFlow, GGUF; Fish Audio's
// codec.pth, which the model reads, is kept), pictures and media, and subfolders that hold weights of their own (other
// variants of the model). A GGUF repository (one with no safetensors, or a spec with a quantization): the one file of
// the quantization asked for, Q4_K_M by default (Q8_0 when there is no Q4_K_M, as llama.cpp picks; a drafter: Q8_0),
// never a vision projector (`mmproj`) or an importance matrix; of a file split into parts, every part (`gguf` is the
// first). Refused by name: no safetensors, no file of the quantization (the error lists the ones there
// are), several, a part missing.
Selection select_files(const RepoListing& listing, const HubSpec& spec, FileRole role);

// For a GGUF file of a model whose drafter is published apart (llama.cpp's draft model: an MTP head, `mtp-*.gguf`,
// or a DSpark drafter, `dspark-*.gguf`): the drafter's file named after the model's file, else the only one, else
// its Q8_0; empty when the repository has none.
std::string select_mtp_head(const RepoListing& listing, const std::string& model_file);

// A GGUF repository's vision tower (llama.cpp's projector, `mmproj-*.gguf`): its bf16 file, else its f16, else its
// f32, else the first; empty when the repository has none.
std::string select_projector(const RepoListing& listing);

// The quantization tag a GGUF file's name ends in ("qwen-image-2.1-Q8_0.gguf": Q8_0; "...-UD-Q4_K_XL.gguf":
// UD-Q4_K_XL); empty when its last word is none (a tag starts Q, IQ, TQ, F16, F32, BF16 or MXFP).
std::string quant_tag(const std::string& gguf_file);

// The model file of `quant` among a listing's GGUF files (never a vision tower, an importance matrix or a drafter),
// else its Q8_0, else its one model: an image pipeline's text encoder at its DiT file's quantization. Empty when there
// is none.
Selection select_by_quant(const RepoListing& listing, const std::string& quant);

}  // namespace xs::hub
