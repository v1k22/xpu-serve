#pragma once

// A command's model, whatever names it, as the directory the command reads. A model directory is itself. A GGUF file
// (a split model by its first part) is imported into a pack in xpu-serve's cache, once, and again when one of its
// files changes, with the files of its own its import reads: its MTP head or drafter, its vision tower, as the user
// names them or else as they are found beside it, and a table in place of its own when the user names one (--ple). A
// repository of the Hugging Face Hub (`-hf org/name[:QUANT]`) is downloaded into the Hugging Face cache: a checkpoint
// is its snapshot (with a file its repository does not publish, missing_companion_files, beside it), a GGUF file of it
// is imported as above with the companions the repository publishes; a GGUF file of an image pipeline's DiT with the
// pipeline and its text encoder's file, found as pipeline_source.h says. docs/decisions/0021, 0030, 0031, 0042.

#include <filesystem>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "hub/hf_hub.h"
#include "hub/select.h"

namespace xs::hub {

struct SourceOptions {
    HubOptions hub;
    std::filesystem::path cache;  // xpu-serve's: imported packs, checkpoints with companion files
    std::string converter = "xpu-serve";  // recorded in an imported pack's manifest
    // HubOptions::from_env, and XS_CACHE_DIR, else $XDG_CACHE_HOME/xpu-serve, else ~/.cache/xpu-serve.
    static SourceOptions from_env();
};

// What a command is given as its model.
struct ModelSpec {
    std::string path;  // a model directory, or a GGUF file
    std::string hf;    // in place of `path`: org/name[@revision][:QUANT]
    // A GGUF model's MTP head (or drafter) and vision tower from files the user names (--mtp, --mmproj), in place of
    // the ones found beside it or published with it.
    std::filesystem::path mtp;
    std::filesystem::path mmproj;
    // A GGUF model's table read on the host from a file the user names (--ple, llama.cpp's: Qwen4's n-gram table at
    // another precision), in place of the model file's own.
    std::filesystem::path ple;
    // A GGUF file of an image pipeline's DiT: its pipeline (a directory, or org/name) and its text encoder's file (a
    // GGUF file, or org/name[:QUANT]) the user names (--base, --text-encoder), in place of the ones found.
    std::string base;
    std::string text_encoder;
};

// What a spec names, on disk (for -hf, downloaded): a checkpoint's directory and the files it needs from other
// repositories, or a GGUF file and its companions. A checkpoint's weights come last, so one whose companion cannot be
// had (a gated repository without a token) is refused before they are downloaded.
struct SourceFiles {
    std::filesystem::path snapshot;  // a checkpoint's directory: the model directory, or the repository's snapshot
    std::vector<std::pair<std::string, std::filesystem::path>> companions;  // path beside the checkpoint, file
    std::filesystem::path gguf;      // empty for a checkpoint
    std::filesystem::path mtp;       // a GGUF file's MTP head or drafter, when it has none in it
    std::filesystem::path mmproj;    // a GGUF file's vision tower, for a model whose importer reads one
    std::filesystem::path ple;       // a GGUF file's n-gram table from a file the user named
    std::filesystem::path base;      // a DiT's file: its pipeline's directory
    std::filesystem::path text_encoder;  // a DiT's file: its text encoder's GGUF file; empty: the pipeline's own
    std::string pipeline_sources;  // -hf: the repositories of `base` and `text_encoder`, at their commits
    std::string name;  // what /v1/models calls it: org/name[:QUANT], or a GGUF file's model name; empty for a directory
    // Every file a repository's at `commit` (-hf, none named by the user): what an import of them is filed under.
    std::string folder;  // the repository's cache folder name, `models--org--name`
    std::string commit;
};
SourceFiles source_files(const ModelSpec& spec, FileRole role, const SourceOptions& options);

struct ModelSource {
    std::filesystem::path dir;  // what serve, run, bench and convert read
    std::string name;           // SourceFiles::name
    std::string folder;         // SourceFiles::folder and commit: a repository's checkpoint at a commit (-hf)
    std::string commit;
};
// The directory a command reads for `files`: a checkpoint's own (or a folder of links to it and its companions), or a
// GGUF file's pack.
ModelSource model_dir(const SourceFiles& files, const SourceOptions& options);
// model_dir(source_files(...)).
ModelSource resolve_model(const ModelSpec& spec, FileRole role, const SourceOptions& options);
// `dir` made once by `make` (into a partial directory renamed into place), under a lock other processes wait on; made
// again when `current` says it is not.
void build_once(const std::filesystem::path& dir, const std::function<bool()>& current,
                const std::function<void(const std::filesystem::path&)>& make);
// A repository's pack, `cache/packs/<folder>/<commit[:12]>/<leaf>`, or, when that is not made (`made`, a file the
// finished pack holds, is missing), one another commit's snapshot made from the same files: each of `files` (paths
// relative to `snapshot`, this commit's) is the same file in the other commit's snapshot beside it, by canonical path
// and size (the Hugging Face cache keeps one copy of a file a commit did not change). A commit that changes only the
// repository's README is served from the pack the commit before it made, not made again.
std::filesystem::path commit_pack(const std::filesystem::path& cache, const std::string& folder,
                                  const std::string& commit, const std::filesystem::path& snapshot,
                                  const std::string& leaf, const std::vector<std::filesystem::path>& files,
                                  const std::string& made);
// A snapshot's files a pack is made from: every file but its documents (README, LICENSE, *.md, pictures).
std::vector<std::filesystem::path> pack_inputs(const std::filesystem::path& snapshot);

}  // namespace xs::hub
