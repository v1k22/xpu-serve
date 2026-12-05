// Which files of a Hugging Face repository the hub client downloads (hub/select.h), on listings shaped as real
// repositories are: a sentence-transformers checkpoint with other runtimes' weights beside it, a decision model with
// variants in subfolders, unsloth's GGUF repositories with dynamic quantizations, split files (every part, the first
// named), vision projectors and MTP drafter files.
#include <doctest/doctest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "hub/select.h"
#include "util/error.h"

using namespace xs;
using namespace xs::hub;

namespace {

RepoListing listing(const std::string& repo, const std::vector<std::string>& paths) {
    RepoListing l;
    l.repo = repo;
    l.commit = std::string(40, 'a');
    for (const std::string& p : paths)
        l.files.push_back(RepoFile{p, 100, "b", ""});
    return l;
}

bool has(const Selection& s, const std::string& path) {
    return std::find(s.paths.begin(), s.paths.end(), path) != s.paths.end();
}

const std::vector<std::string> kQwen38Gguf = {
    ".gitattributes", "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf",
    "MTP/mtp-Qwen3.8-27B-Q4_0.gguf", "Qwen3.8-27B-Q4_0.gguf", "Qwen3.8-27B-Q8_0.gguf", "Qwen3.8-27B-UD-IQ2_XXS.gguf",
    "Qwen3.8-27B-UD-Q4_K_M.gguf", "Qwen3.8-27B-UD-Q4_K_XL.gguf", "README.md", "config.json", "imatrix_unsloth.gguf",
    "mmproj-BF16.gguf", "mmproj-F16.gguf"};

const std::vector<std::string> kGemmaGguf = {
    "MTP/README.md", "MTP/mtp-gemma-4-E2B-it-BF16.gguf", "MTP/mtp-gemma-4-E2B-it-Q8_0.gguf", "README.md",
    "gemma-4-E2B-it-BF16.gguf", "gemma-4-E2B-it-Q4_K_M.gguf", "gemma-4-E2B-it-UD-Q4_K_XL.gguf",
    "gemma-4-E2B-it-UD-Q4_K_M.gguf", "mmproj-F16.gguf", "mtp-gemma-4-E2B-it.gguf"};

}  // namespace

TEST_SUITE("hub select") {
    TEST_CASE("Fish Audio S2 Pro: its safetensors, tokenizer and codec.pth, not its picture") {
        const RepoListing l = listing("fishaudio/s2-pro",
                                      {".gitattributes", "LICENSE.md", "README.md", "chat_template.jinja", "codec.pth",
                                       "config.json", "model-00001-of-00002.safetensors",
                                       "model-00002-of-00002.safetensors", "model.safetensors.index.json",
                                       "overview.png", "special_tokens_map.json", "tokenizer.json",
                                       "tokenizer_config.json", "extra/model.pth"});
        const Selection s = select_files(l, parse_hub_spec("fishaudio/s2-pro"), FileRole::Model);
        CHECK(s.gguf.empty());
        CHECK(has(s, "codec.pth"));
        CHECK(has(s, "model-00002-of-00002.safetensors"));
        CHECK(has(s, "tokenizer.json"));
        CHECK_FALSE(has(s, "overview.png"));
        CHECK_FALSE(has(s, "extra/model.pth"));
    }

    TEST_CASE("a diffusers pipeline: every component's folder, no pictures") {
        const RepoListing l = listing(
            "Qwen/Qwen-Image-2.1",
            {".gitattributes", "LICENSE", "README.md", "assets/qr.png", "model_index.json",
             "processor/chat_template.jinja", "processor/tokenizer.json", "processor/tokenizer_config.json",
             "scheduler/scheduler_config.json", "text_encoder/config.json",
             "text_encoder/model-00001-of-00004.safetensors", "text_encoder/model-00004-of-00004.safetensors",
             "text_encoder/model.safetensors.index.json", "transformer/config.json",
             "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
             "transformer/diffusion_pytorch_model.safetensors.index.json", "vae/config.json",
             "vae/diffusion_pytorch_model.safetensors"});
        const Selection s = select_files(l, parse_hub_spec("Qwen/Qwen-Image-2.1"), FileRole::Model);
        CHECK(s.gguf.empty());
        for (const char* p : {"model_index.json", "processor/tokenizer.json", "scheduler/scheduler_config.json",
                              "text_encoder/model-00004-of-00004.safetensors", "transformer/config.json",
                              "vae/diffusion_pytorch_model.safetensors"}) {
            CAPTURE(p);
            CHECK(has(s, p));
        }
        CHECK_FALSE(has(s, "assets/qr.png"));
        CHECK_FALSE(has(s, ".gitattributes"));
    }

    TEST_CASE("specs: org/name, :QUANT, @revision; anything else refused by name") {
        HubSpec s = parse_hub_spec("Qwen/Qwen3.5-4B");
        CHECK(s.repo == "Qwen/Qwen3.5-4B");
        CHECK(s.revision == "main");
        CHECK(s.quant.empty());
        CHECK(s.name() == "Qwen/Qwen3.5-4B");
        s = parse_hub_spec("unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL");
        CHECK(s.quant == "UD-Q4_K_XL");
        CHECK(s.name() == "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL");
        s = parse_hub_spec("org/name@v1.2:Q8_0");
        CHECK(s.repo == "org/name");
        CHECK(s.revision == "v1.2");
        CHECK(s.quant == "Q8_0");
        CHECK(s.name() == "org/name:Q8_0");
        for (const char* bad : {"Qwen3.5-4B", "/name", "org/", "a/b/c", "org/name:", "org/name@"}) {
            CAPTURE(bad);
            CHECK_THROWS_AS(parse_hub_spec(bad), Error);
        }
    }

    TEST_CASE("a checkpoint: safetensors and what goes with them; other runtimes' weights, pictures, git files left") {
        const Selection s = select_files(
            listing("sentence-transformers/all-MiniLM-L6-v2",
                    {".gitattributes", "1_Pooling/config.json", "README.md", "config.json", "model.safetensors",
                     "modules.json", "onnx/model.onnx", "onnx/model_O1.onnx", "openvino/openvino_model.bin",
                     "openvino/openvino_model.xml", "pytorch_model.bin", "rust_model.ot", "tf_model.h5",
                     "sentence_bert_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
                     "train_script.py"}),
            parse_hub_spec("sentence-transformers/all-MiniLM-L6-v2"), FileRole::Model);
        CHECK(s.gguf.empty());
        const std::vector<std::string> want = {"1_Pooling/config.json", "README.md", "config.json", "model.safetensors",
                                               "modules.json", "sentence_bert_config.json", "tokenizer.json",
                                               "tokenizer_config.json", "vocab.txt", "train_script.py"};
        CHECK(s.paths.size() == want.size());
        for (const std::string& p : want) {
            CAPTURE(p);
            CHECK(has(s, p));
        }
    }

    TEST_CASE("subfolders with weights of their own are other variants: left out; folders of configs kept") {
        const Selection s = select_files(
            listing("convaiinnovations/laya",
                    {"assets/logo.png", "config.json", "encoder/config.json", "eval/results.json", "model.safetensors",
                     "multilingual/encoder/config.json", "multilingual/model.safetensors",
                     "multilingual/tokenizer/tokenizer.json", "rl_agent_config.json", "rl_agent_api.py",
                     "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
                     "typed-decisions/encoder/config.json", "typed-decisions/model.safetensors"}),
            parse_hub_spec("convaiinnovations/laya"), FileRole::Model);
        for (const char* p : {"config.json", "encoder/config.json", "model.safetensors", "rl_agent_config.json",
                              "rl_agent_api.py", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"}) {
            CAPTURE(p);
            CHECK(has(s, p));
        }
        for (const char* p : {"assets/logo.png", "eval/results.json", "multilingual/model.safetensors",
                              "multilingual/tokenizer/tokenizer.json", "typed-decisions/model.safetensors"}) {
            CAPTURE(p);
            CHECK_FALSE(has(s, p));
        }
        // Weights only in a subfolder are the model's.
        const Selection sub = select_files(listing("o/m", {"config.json", "weights/model.safetensors"}),
                                           parse_hub_spec("o/m"), FileRole::Model);
        CHECK(has(sub, "weights/model.safetensors"));
    }

    TEST_CASE("a repository with neither safetensors nor GGUF files, or a quantization of a checkpoint, refused") {
        CHECK_THROWS_WITH_AS(select_files(listing("o/m", {"config.json", "pytorch_model.bin"}), parse_hub_spec("o/m"),
                                          FileRole::Model),
                             doctest::Contains("no safetensors weights and no GGUF file"), Error);
        CHECK_THROWS_WITH_AS(select_files(listing("o/m", {"config.json", "model.safetensors"}),
                                          parse_hub_spec("o/m:Q4_K_M"), FileRole::Model),
                             doctest::Contains("has no GGUF file"), Error);
    }

    TEST_CASE("GGUF: the file of the quantization asked for, the plain one before unsloth's dynamic, Q4_K_M by default") {
        const RepoListing qwen = listing("unsloth/Qwen3.8-27B-GGUF", kQwen38Gguf);
        CHECK(select_files(qwen, parse_hub_spec("unsloth/Qwen3.8-27B-GGUF:Q4_0"), FileRole::Model).paths ==
              std::vector<std::string>{"Qwen3.8-27B-Q4_0.gguf"});
        CHECK(select_files(qwen, parse_hub_spec("unsloth/Qwen3.8-27B-GGUF:q8_0"), FileRole::Model).gguf ==
              "Qwen3.8-27B-Q8_0.gguf");
        CHECK(select_files(qwen, parse_hub_spec("unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL"), FileRole::Model).gguf ==
              "Qwen3.8-27B-UD-Q4_K_XL.gguf");
        // No plain Q4_K_M here: the dynamic one is the file of that name.
        CHECK(select_files(qwen, parse_hub_spec("unsloth/Qwen3.8-27B-GGUF"), FileRole::Model).gguf ==
              "Qwen3.8-27B-UD-Q4_K_M.gguf");
        const RepoListing gemma = listing("unsloth/gemma-4-E2B-it-GGUF", kGemmaGguf);
        CHECK(select_files(gemma, parse_hub_spec("unsloth/gemma-4-E2B-it-GGUF:Q4_K_M"), FileRole::Model).gguf ==
              "gemma-4-E2B-it-Q4_K_M.gguf");
        CHECK(select_files(gemma, parse_hub_spec("unsloth/gemma-4-E2B-it-GGUF:UD-Q4_K_M"), FileRole::Model).gguf ==
              "gemma-4-E2B-it-UD-Q4_K_M.gguf");
        CHECK(select_files(gemma, parse_hub_spec("unsloth/gemma-4-E2B-it-GGUF"), FileRole::Model).gguf ==
              "gemma-4-E2B-it-Q4_K_M.gguf");
        // No Q4_K_M: the Q8_0, as llama.cpp picks (ggml-org/s2-pro-GGUF: BF16, Q8_0 and the mmproj).
        CHECK(select_files(listing("ggml-org/s2-pro-GGUF", {"mmproj-s2-pro-BF16.gguf", "s2-pro-BF16.gguf",
                                                             "s2-pro-Q8_0.gguf"}),
                           parse_hub_spec("ggml-org/s2-pro-GGUF"), FileRole::Model)
                  .gguf == "s2-pro-Q8_0.gguf");
        // One GGUF file: no quantization needed. A repository of GGUF files only needs no ':'.
        CHECK(select_files(listing("ggml-org/Laya-GGUF", {"Laya-BF16.gguf", "README.md"}),
                           parse_hub_spec("ggml-org/Laya-GGUF"), FileRole::Model)
                  .gguf == "Laya-BF16.gguf");
    }

    TEST_CASE("a GGUF file split into parts: every part, the first named as the file; one lacking refused") {
        const RepoListing qwen = listing("unsloth/Qwen3.8-27B-GGUF", kQwen38Gguf);
        const Selection bf16 = select_files(qwen, parse_hub_spec("unsloth/Qwen3.8-27B-GGUF:BF16"), FileRole::Model);
        CHECK(bf16.paths == std::vector<std::string>{"BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf",
                                                     "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf"});
        CHECK(bf16.gguf == "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf");
        // Listed out of order, three parts; a repository of one split model needs no quantization.
        const RepoListing three = listing("o/m-GGUF", {"m-Q8_0-00003-of-00003.gguf", "m-Q8_0-00001-of-00003.gguf",
                                                       "README.md", "m-Q8_0-00002-of-00003.gguf"});
        const Selection s = select_files(three, parse_hub_spec("o/m-GGUF"), FileRole::Model);
        CHECK(s.paths == std::vector<std::string>{"m-Q8_0-00001-of-00003.gguf", "m-Q8_0-00002-of-00003.gguf",
                                                  "m-Q8_0-00003-of-00003.gguf"});
        CHECK(s.gguf == "m-Q8_0-00001-of-00003.gguf");
        CHECK_THROWS_WITH_AS(
            select_files(listing("o/m-GGUF", {"m-Q8_0-00001-of-00003.gguf", "m-Q8_0-00003-of-00003.gguf"}),
                         parse_hub_spec("o/m-GGUF:Q8_0"), FileRole::Model),
            doctest::Contains("the Q8_0 file is split into 3 parts and the repository lacks part 2"), Error);
        CHECK_THROWS_WITH_AS(
            select_files(listing("o/m-GGUF", {"m-Q8_0-00001-of-00002.gguf", "m-Q8_0-00002-of-00003.gguf"}),
                         parse_hub_spec("o/m-GGUF:Q8_0"), FileRole::Model),
            doctest::Contains("is not one file or the parts of one"), Error);
        CHECK_THROWS_WITH_AS(select_files(listing("o/m-GGUF", {"m-Q8_0.gguf", "m-Q8_0-00001-of-00002.gguf",
                                                               "m-Q8_0-00002-of-00002.gguf"}),
                                          parse_hub_spec("o/m-GGUF:Q8_0"), FileRole::Model),
                             doctest::Contains("is not one file or the parts of one"), Error);
    }

    TEST_CASE("GGUF refusals name what the repository has: no such file, no default") {
        const RepoListing qwen = listing("unsloth/Qwen3.8-27B-GGUF", kQwen38Gguf);
        CHECK_THROWS_WITH_AS(select_files(qwen, parse_hub_spec("unsloth/Qwen3.8-27B-GGUF:Q5_K_M"), FileRole::Model),
                             doctest::Contains("Qwen3.8-27B-Q4_0.gguf"), Error);
        CHECK_THROWS_WITH_AS(select_files(listing("ggml-org/Laya-GGUF", {"Laya-BF16.gguf", "Laya-F16.gguf"}),
                                          parse_hub_spec("ggml-org/Laya-GGUF"), FileRole::Model),
                             doctest::Contains("name one by its quantization"), Error);
        // Projectors and importance matrices are never the model.
        CHECK_THROWS_WITH_AS(select_files(qwen, parse_hub_spec("unsloth/Qwen3.8-27B-GGUF:F16"), FileRole::Model),
                             doctest::Contains("no GGUF file of quantization F16"), Error);
    }

    TEST_CASE("a drafter from a GGUF repository: its mtp-*.gguf, Q8_0 by default") {
        const RepoListing gemma = listing("unsloth/gemma-4-E2B-it-GGUF", kGemmaGguf);
        CHECK(select_files(gemma, parse_hub_spec("unsloth/gemma-4-E2B-it-GGUF"), FileRole::Drafter).gguf ==
              "MTP/mtp-gemma-4-E2B-it-Q8_0.gguf");
        CHECK(select_files(gemma, parse_hub_spec("unsloth/gemma-4-E2B-it-GGUF:BF16"), FileRole::Drafter).gguf ==
              "MTP/mtp-gemma-4-E2B-it-BF16.gguf");
        CHECK_THROWS_WITH_AS(
            select_files(listing("o/m-GGUF", {"m-Q4_0.gguf"}), parse_hub_spec("o/m-GGUF"), FileRole::Drafter),
            doctest::Contains("no drafter"), Error);
    }

    // unsloth/Inkling-2-Mini-GGUF: the model's files, their copies in another layout under a name that is not
    // .gguf, the DSpark drafter's two files and the vision projectors.
    TEST_CASE("a DSpark drafter's files (dspark-*.gguf) are drafters: never the model, fetched for a model file") {
        const RepoListing inkling = listing(
            "unsloth/Inkling-2-Mini-GGUF",
            {".gitattributes", "Inkling-2-Mini-UD-IQ1_S.gguf", "Inkling-2-Mini-UD-Q4_K_M.gguf",
             "Inkling-2-Mini-UD-Q4_K_XL.gguf", "Inkling-2-Mini-UD-Q8_K_XL.gguf", "Mainline_Support/HOW_TO_RUN.md",
             "Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file", "Mainline_Support/README.md", "README.md",
             "assets/size_vs_kld.png", "dspark-Inkling-2-Mini-Q8_0.gguf", "dspark/README.md",
             "dspark/dspark-Inkling-2-Mini-BF16.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf"});
        const auto pick = [&](const char* spec, FileRole role) {
            return select_files(inkling, parse_hub_spec(spec), role).gguf;
        };
        CHECK(pick("unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL", FileRole::Model) == "Inkling-2-Mini-UD-Q4_K_XL.gguf");
        CHECK(pick("unsloth/Inkling-2-Mini-GGUF", FileRole::Model) == "Inkling-2-Mini-UD-Q4_K_M.gguf");
        // the only Q8_0 and BF16 files are the drafter's
        CHECK_THROWS_AS(pick("unsloth/Inkling-2-Mini-GGUF:Q8_0", FileRole::Model), Error);
        CHECK_THROWS_AS(pick("unsloth/Inkling-2-Mini-GGUF:BF16", FileRole::Model), Error);
        CHECK(pick("unsloth/Inkling-2-Mini-GGUF", FileRole::Drafter) == "dspark-Inkling-2-Mini-Q8_0.gguf");
        CHECK(pick("unsloth/Inkling-2-Mini-GGUF:BF16", FileRole::Drafter) == "dspark/dspark-Inkling-2-Mini-BF16.gguf");
        CHECK(select_mtp_head(inkling, "Inkling-2-Mini-UD-Q4_K_XL.gguf") == "dspark-Inkling-2-Mini-Q8_0.gguf");
        CHECK(select_mtp_head(inkling, "Inkling-2-Mini-UD-IQ1_S.gguf") == "dspark-Inkling-2-Mini-Q8_0.gguf");
        // its vision tower: the bf16 projector of the three; none in a repository without one
        CHECK(select_projector(inkling) == "mmproj-BF16.gguf");
        CHECK(select_projector(listing("org/m-GGUF", {"README.md", "m-Q4_K_M.gguf", "mmproj-m-f16.gguf"})) ==
              "mmproj-m-f16.gguf");
        CHECK(select_projector(listing("org/m-GGUF", {"README.md", "m-Q4_K_M.gguf"})).empty());

        // A repository of mainline llama.cpp's files beside a LoRA adapter (AtomicChat's): a quantization names its
        // file, never the adapter's; the projector is the bf16 one; no quantization names none of several.
        const RepoListing atomic = listing(
            "AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
            {".gitattributes", "Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf", "Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf",
             "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf", "Inkling-2-Mini-Uncensored-LoRA.gguf", "LICENSE", "README.md",
             "mmproj-Inkling-2-Mini-Uncensored-BF16.gguf", "mmproj-Inkling-2-Mini-Uncensored-F16.gguf"});
        const auto atomic_pick = [&](const char* spec) {
            return select_files(atomic, parse_hub_spec(spec), FileRole::Model).gguf;
        };
        CHECK(atomic_pick("AtomicChat/Inkling-2-Mini-Uncensored-GGUF:IQ2_M") ==
              "Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf");
        CHECK(atomic_pick("AtomicChat/Inkling-2-Mini-Uncensored-GGUF:IQ3_S") ==
              "Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf");
        CHECK(atomic_pick("AtomicChat/Inkling-2-Mini-Uncensored-GGUF:Q4_K") ==
              "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf");
        CHECK_THROWS_WITH_AS(atomic_pick("AtomicChat/Inkling-2-Mini-Uncensored-GGUF"),
                             doctest::Contains("name one by its quantization"), Error);
        CHECK(select_projector(atomic) == "mmproj-Inkling-2-Mini-Uncensored-BF16.gguf");
        CHECK(select_mtp_head(atomic, "Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf").empty());
    }

    // unsloth/Qwen4-35B-A3B-GGUF (a part of its listing): every quant split in two, the second part the n-gram table
    // alone; the table at other precisions as engram/*.gguf_file; an MTP head and projectors.
    TEST_CASE("Qwen4's GGUF repository: both parts of a quant and the bf16 projector, its tables and drafters not "
              "taken") {
        std::vector<std::string> files = {".gitattributes", "LICENSE", "README.md", "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
                                          "engram/Qwen4-35B-A3B-engram-BF16.gguf_file",
                                          "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", "engram/README.md",
                                          "engram/set_split.py", "imatrix_unsloth.gguf_file", "mmproj-BF16.gguf",
                                          "mmproj-F16.gguf", "mmproj-F32.gguf"};
        for (const char* quant : {"BF16", "Q8_0", "UD-IQ4_XS", "UD-Q4_K_M", "UD-Q4_K_XL", "UD-Q8_K_XL"}) {
            const int parts = std::string(quant) == "BF16" ? 3 : 2;
            for (int no = 1; no <= parts; ++no) {
                files.push_back(std::string(quant) + "/Qwen4-35B-A3B-" + quant + "-0000" + std::to_string(no) +
                                "-of-0000" + std::to_string(parts) + ".gguf");
            }
        }
        const RepoListing qwen4 = listing("unsloth/Qwen4-35B-A3B-GGUF", files);
        const auto pick = [&](const char* spec) {
            return select_files(qwen4, parse_hub_spec(spec), FileRole::Model).paths;
        };
        CHECK(pick("unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS") ==
              std::vector<std::string>{"UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                                       "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"});
        CHECK(pick("unsloth/Qwen4-35B-A3B-GGUF:Q8_0") ==
              std::vector<std::string>{"Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
                                       "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"});
        CHECK(pick("unsloth/Qwen4-35B-A3B-GGUF:BF16").size() == 3);
        // No plain Q4_K_M: the dynamic one, as for Qwen3.8.
        CHECK(select_files(qwen4, parse_hub_spec("unsloth/Qwen4-35B-A3B-GGUF"), FileRole::Model).gguf ==
              "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
        // A table file (engram/, not .gguf) is never a model; neither is the MTP head.
        CHECK_THROWS_WITH_AS(pick("unsloth/Qwen4-35B-A3B-GGUF:IQ4_NL"),
                             doctest::Contains("has no GGUF file of quantization IQ4_NL"), Error);
        CHECK(select_files(qwen4, parse_hub_spec("unsloth/Qwen4-35B-A3B-GGUF"), FileRole::Drafter).gguf ==
              "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf");
        // The vision tower: the bf16 projector of the three.
        CHECK(select_projector(qwen4) == "mmproj-BF16.gguf");
    }

    TEST_CASE("the MTP head of a model file published apart: named after it, else the only one, else none") {
        const RepoListing qwen = listing("unsloth/Qwen3.8-27B-GGUF", kQwen38Gguf);
        CHECK(select_mtp_head(qwen, "Qwen3.8-27B-Q4_0.gguf") == "MTP/mtp-Qwen3.8-27B-Q4_0.gguf");
        CHECK(select_mtp_head(qwen, "Qwen3.8-27B-UD-IQ2_XXS.gguf") == "MTP/mtp-Qwen3.8-27B-Q4_0.gguf");
        CHECK(select_mtp_head(listing("o/m", {"m-Q4_0.gguf"}), "m-Q4_0.gguf").empty());
        const RepoListing two = listing("o/m", {"m-Q4_0.gguf", "MTP/mtp-m-Q4_0.gguf", "MTP/mtp-m-Q8_0.gguf"});
        CHECK(select_mtp_head(two, "m-Q4_0.gguf") == "MTP/mtp-m-Q4_0.gguf");
        CHECK(select_mtp_head(two, "m-IQ2_XS.gguf") == "MTP/mtp-m-Q8_0.gguf");
    }
}
