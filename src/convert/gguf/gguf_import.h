#pragma once

// `xpu-serve convert <file.gguf> <out-dir>`: a GGUF file (llama.cpp's format) in, an xpu-serve pack out, which the
// engine serves like any model directory.
//
// The pack: config.json (from the file's metadata, as the model code's config parser reads it), tokenizer.json and
// tokenizer_config.json (the file's vocabulary and merges; the normalizer and pre-tokenizer from a table keyed by
// tokenizer.ggml.pre), chat_template.jinja, generation_config.json when the file holds sampling defaults, one
// model.safetensors, and xpu_pack.json. A tensor in a block format (Q4_K, IQ2_XS, ...) is copied byte for byte as a U8
// tensor [rows, row bytes] and named in the manifest with its format and logical shape; a float tensor is written as
// stored, or as F32 when the import undoes a transform llama.cpp's converter applied to it. Tensors are streamed from
// the memory map: a file of any size never sits in memory.
//
// The architecture (general.architecture) decides names, config and transforms (convert/gguf/architecture.h); one
// it does not know is refused by name. A drafter's pack (a Gemma 4 assistant, for --drafter) is config.json, the
// weights and the manifest: the target's pack has the tokenizer and chat template. A decision model's pack (Laya,
// Julia-1) is laid out as its original checkpoint, configuration files and tokenizer folder included, without a chat
// template: the model writes its prompts itself.
//
// A model file without its MTP head can be imported with a second file that holds the head (`--mtp`, llama.cpp's
// draft model of it): the pack is the one a file that held the head gives. Only the head is read from the second
// file; tokenizer, chat template and sampling defaults are the model file's. Likewise a table the model reads on the
// host can come from a file of its own (`--ple`, llama.cpp's option: Qwen4's n-gram table at another precision), in
// place of the model file's table, which is then left out.

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace xs::gguf_import {

// Each file may be a model split into parts, named by its first part (io/gguf.h): the pack is the one the whole file
// gives.
struct ImportOptions {
    std::filesystem::path source;         // the .gguf file
    std::filesystem::path output;         // created; must not exist or be empty
    std::filesystem::path mtp;            // a .gguf file of the source's MTP head, or empty
    std::filesystem::path mmproj;         // a .gguf file of the source's vision tower (llama.cpp's mmproj), or empty
    std::filesystem::path ple;            // a GGUF file of the source's n-gram table (llama.cpp's --ple), or empty
    std::string converter = "xpu-serve";  // recorded in the manifest
};

// The tensors of one storage format the import reads from the files (every tensor but an MTP file's copies of the
// model's).
struct FormatShare {
    std::string format;  // "Q4_K", "F32", ...
    int64_t tensors = 0;
    int64_t weights = 0;  // values
    uint64_t bytes = 0;   // as stored
};

struct ImportReport {
    std::string architecture;          // general.architecture
    std::string model_name;            // general.name, when the file has one
    std::vector<FormatShare> formats;  // most weights first
    int64_t tensors = 0;               // of the files, as `formats` counts them
    int64_t weights = 0;
    uint64_t output_bytes = 0;  // every file of the pack
};

ImportReport import_gguf(const ImportOptions& options);

// A text-to-image pipeline from GGUF files (convert/gguf/qwen_image.cpp): its denoiser from a DiT's file (one without
// metadata, as unsloth's Qwen-Image-2.1-GGUF files are), its text encoder from a text decoder's file or the base
// pipeline's, everything else from the base pipeline (diffusers' layout: its files linked when they share a file
// system, else copied). The pack is a pipeline of the same layout, the GGUF components packs of their own.
struct ImageImportOptions {
    std::filesystem::path source;        // the DiT's .gguf
    std::filesystem::path base;          // the pipeline the rest comes from
    std::filesystem::path text_encoder;  // a .gguf of the text encoder (Qwen3-VL's: qwen3vl), or empty: the base's
    std::filesystem::path output;        // created; must not exist or be empty
    std::string converter = "xpu-serve";
};
ImportReport import_image_gguf(const ImageImportOptions& options);

// The release a pipeline's text encoder is, its weights unchanged, so that GGUF files of that release stand in for it:
// "Qwen/Qwen3-VL-8B-Instruct" for a Qwen-Image 2.1 pipeline (QwenImage21Pipeline, whose text_encoder folder holds
// that model's tensors as released); empty for a pipeline whose text encoder is known to be none (`base`: the
// pipeline's directory, its model_index.json read). import_image_gguf checks any such file against the pipeline's
// text_config.
std::string image_text_encoder_release(const std::filesystem::path& base);

}  // namespace xs::gguf_import
