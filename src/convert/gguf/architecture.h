#pragma once

// What a GGUF architecture's importer provides (one file per architecture, or per pair that shares a reader:
// qwen35.cpp, gemma4.cpp, clef.cpp, modern_bert.cpp, inkling2.cpp for inkling2 and inkling2_loop): from the file's
// metadata the config.json the model code reads (and any other JSON file of the pack), and for every tensor of the
// file the pack tensors it becomes, under the names the model code reads. The import driver (gguf_import.cpp) writes
// them: a tensor in a block format byte for byte, a float tensor as stored or through a value-by-value transform. A
// quantized tensor is never decoded, re-encoded or reordered; it can only be cut into runs of whole rows. A float
// tensor the converter transposed or flipped is put back in the checkpoint's order (FloatReorder).
//
// A model's MTP head can come in a file of its own (`convert --mtp`): the plan then draws its tensors from two files,
// and is the plan of a model file that held the head. So can a table the model reads on the host (`convert --ple`:
// Qwen4's n-gram table at another precision), in place of the model file's own.

#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "io/gguf.h"
#include "tensor/tensor.h"

namespace xs::gguf_import {

// A float transform, value by value, that undoes one llama.cpp's converter applied. Only a float tensor (F32, F16,
// BF16) can take one; the result is written as F32.
struct FloatMap {
    std::string_view what;  // for errors, e.g. "A_log = log(-ssm_a)"
    float (*apply)(float);
};

// A float tensor whose values the converter moved (a transpose, a flip of an axis): `apply` gives the values in the
// pack tensor's order from the stored ones (row-major, of shape `stored`). Only a float tensor taken whole can take
// one; the result is written as F32.
struct FloatReorder {
    std::string_view what;  // for errors, e.g. "a transpose"
    std::vector<float> (*apply)(const std::vector<float>& values, const Dims& stored);
};
// One tensor of the pack.
struct PackTensor {
    std::string name;  // the name the model code reads
    Dims shape;        // its shape there, row-major; the last dim is the source's columns (unless reordered)
    const gguf::TensorInfo* source = nullptr;
    int64_t first_row = 0;          // the source rows it takes: numel(shape) / shape.back() of them from this one
    const FloatMap* map = nullptr;  // null: the values as stored
    const FloatReorder* reorder = nullptr;  // not null: the whole source, its values in another order
};

struct ImportPlan {
    // What the pack is. A language model: config.json, the weights, the tokenizer, the chat template, the stop tokens
    // (config.json's eos_token_id) and sampling defaults. A drafter beside a target model: it is served with the
    // target's tokenizer, chat template and stop tokens, so its pack holds config.json and the weights only. A decision
    // model that writes its own prompts: config.json, `files`, the weights and the tokenizer in `tokenizer_dir`.
    // A speech model (Fish Audio S2 Pro): config.json, the weights and the tokenizer; the model writes its prompts.
    enum class Kind { Language, Drafter, Decision, Speech };
    Kind kind = Kind::Language;
    nlohmann::ordered_json config;  // config.json, without eos_token_id (the import adds the tokenizer's)
    // The pack's other JSON files, by their path in it (a decision model's head: joint_head_config.json; Laya's
    // encoder/config.json).
    std::map<std::string, nlohmann::ordered_json> files;
    // Named chat templates of the file (tokenizer.chat_template.<name>) the model has no use for, with the reason; left
    // out of the pack like any named template, but not warned about.
    std::map<std::string, std::string, std::less<>> unused_templates;
    std::string tokenizer_dir;  // the pack's folder of tokenizer.json and tokenizer_config.json; empty: its root
    // With `derived` and `copies`, every row of every tensor of the files exactly once.
    std::vector<PackTensor> tensors;
    // Tensors the converter computed from the config (not the checkpoint's), which the architecture checked against
    // the config it writes: not imported, since the model code computes them from config.json.
    std::vector<const gguf::TensorInfo*> derived;
    // Tensors of an MTP head's file that repeat one of the model's (llama.cpp's draft model carries its own embedding,
    // output head and final norm), which the architecture checked against the model's shapes: not imported, since
    // the head reads the model's.
    std::vector<const gguf::TensorInfo*> copies;
    // Tensors of a companion file the model does not read, with the reason (Gemma 4's audio tower in the mmproj file
    // that also holds its vision tower): not imported, each named in the log.
    std::vector<const gguf::TensorInfo*> left_out;
    std::string left_out_why;
    // Tensors the architecture makes from the file's metadata, written as they are (Qwen4's n-gram hash constants,
    // which the release keeps as int64 buffers and the converter as metadata).
    std::vector<std::pair<std::string, HostTensor>> made;
};

class Architecture {
public:
    virtual ~Architecture() = default;
    virtual std::string_view name() const = 0;  // general.architecture
    // Refuses by name what it does not implement: metadata keys of its namespace it does not know, tensors it has no
    // name for, shapes that disagree with the metadata.
    virtual ImportPlan plan(const gguf::File& file) const = 0;
    // The plan of `file`, a model without its MTP head, with the head taken from `mtp`, a file of its own: the plan
    // of a file that held both. Refuses by name a model file that has a head, and an MTP file of another architecture,
    // of another model (metadata that disagrees with the file's) or with tensors beyond the head and the copies.
    // The default refuses it by name, for an architecture that has no such files.
    virtual ImportPlan plan_with_mtp(const gguf::File& file, const gguf::File& mtp) const;
    // Adds to `plan`, the plan of `file`, the model's vision tower from `projector`, llama.cpp's file of it (mmproj):
    // its tensors under the checkpoint's names and what config.json says of it. Refuses by name a file that is not
    // this model's tower. The default refuses it by name, for an architecture whose tower is not read.
    virtual void add_projector(ImportPlan& plan, const gguf::File& file, const gguf::File& projector) const;
    // Puts in `plan`, the plan of `file`, the table that `table` holds (a file of that one tensor: llama.cpp's --ple,
    // Qwen4's n-gram table at another precision) in place of the file's own, which goes to ImportPlan::left_out.
    // Refuses by name a file that is not this model's table. The default refuses it by name, for an architecture
    // without such a table.
    virtual void replace_table(ImportPlan& plan, const gguf::File& file, const gguf::File& table) const;
    // Whether the model of `file` drafts with a file of its own, which plan_with_mtp reads: what a repository (-hf) or
    // a model file's folder is searched for. The default: no.
    virtual bool drafter_apart(const gguf::File&) const { return false; }
    // Whether the model's vision tower comes in a file of its own, which add_projector reads. The default: no.
    virtual bool reads_projector() const { return false; }
    // Whether the model is incomplete without that file (a speech model's code predictor and codec): the import then
    // refuses a model file alone. The default: no.
    virtual bool needs_projector() const { return false; }
    // The checkpoint's name for `tensor`, a tensor name of this architecture's files, when the file stores that
    // weight whole and in the checkpoint's order (what an adapter of the file changes). Nothing otherwise; the
    // default: nothing, for an architecture whose adapters are not read.
    virtual std::optional<std::string> adapter_target(std::string_view tensor) const;
};

const Architecture& qwen35();
const Architecture& qwen35moe();
const Architecture& gemma4();
const Architecture& gemma4_assistant();
const Architecture& inkling2();
const Architecture& inkling2_loop();
const Architecture& muse_glimmer();
const Architecture& dflash_gguf();
const Architecture& clef();
const Architecture& modern_bert();
const Architecture& fish_s2();  // "qwen3": Fish Audio S2 Pro's backbone, with its code predictor and codec
const Architecture& qwen4exp();  // Qwen4 (qwen4_moe)

// The importer of general.architecture `name`; a named error listing the supported ones otherwise.
const Architecture& find_architecture(std::string_view name);
// The same, or null for an architecture no importer reads.
const Architecture* architecture_named(std::string_view name);

// A metadata value of type f32 as the shortest decimal that reads back as the same float (what a config.json written
// by Python holds: 1e-06, not 9.99999997e-07); an f64 or an integer as it is.
double config_number(const gguf::Value& v);

// The values of rows [first, first + rows) of a float tensor (F32, F16, BF16), as f32.
std::vector<float> float_rows(const gguf::TensorInfo& t, int64_t first, int64_t rows);

// The import driver's pieces (gguf_import.cpp), for an import that writes several packs (an image pipeline's
// components): what no importer reads but would change a file's meaning, refused (`type`: the file's general.type
// when it says one); every row of every tensor of the files imported once; a plan written into `out` (created): its
// tensors in one model.safetensors, config.json, its other files, and xpu_pack.json with `source` and `converter`.
void check_file(const gguf::File& f, std::string_view type = "model");
void check_plan_coverage(const std::vector<const gguf::File*>& files, const ImportPlan& plan);
void write_pack(const std::filesystem::path& out, ImportPlan& plan, const nlohmann::ordered_json& source,
                const std::string& converter);
// A file of Qwen-Image 2.1's DiT (no metadata, the denoiser's tensors under "model.diffusion_model."), which only
// import_image_gguf reads.
bool is_image_denoiser_file(const gguf::File& file);
// A file import_image_gguf reads as the text encoder: a Qwen3-VL text decoder's (qwen3vl).
bool is_image_text_encoder_file(const gguf::File& file);

}  // namespace xs::gguf_import
