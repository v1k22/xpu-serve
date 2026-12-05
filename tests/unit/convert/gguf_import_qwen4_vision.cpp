// GGUF import of Qwen4's vision tower from llama.cpp's projector file (mmproj: general.architecture clip, projector
// type qwen3vl_merger, the Qwen3.5 family's file) beside the tiny qwen4exp GGUF in two parts (tiny_qwen4_gguf.h):
// config.json as the release lays it out (vision_config of qwen4_moe_vision and the image token beside the text
// config), the release's image processor file, every tower tensor under the release's name with the file's bytes;
// the pack loads with its tower and reads an image prompt past the sparse budget; without the projector it loads
// without one; refusals by name.
#include <doctest/doctest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "convert/gguf/gguf_import.h"
#include "convert/import_test_util.h"
#include "convert/tiny_qwen35_projector.h"
#include "convert/tiny_qwen4_gguf.h"
#include "engine/media.h"
#include "image/image.h"
#include "io/gguf.h"
#include "io/safetensors.h"
#include "models/model.h"
#include "util/error.h"

using namespace xs;
namespace fs = std::filesystem;
using xs::test::GgufWriter;
using xs::test::has;
using xs::test::TempDir;

namespace {

nlohmann::json read_json(const fs::path& path) {
    std::ifstream in(path);
    return nlohmann::json::parse(in);
}

// The tiny Qwen4 in two parts under `dir`, its multimodal sections fitting its 4 rotated frequencies (the vision
// tower reads positions on three axes), and a projector for it as `change` leaves it, imported into `dir`/pack: the
// error it gives, or "" when it imports.
template <typename Change>
std::string import(const fs::path& dir, bool with_projector, Change change) {
    GgufWriter w = xs::test::build_tiny_qwen4_gguf(dir / "src", 7);
    w.drop_value("qwen4exp.rope.dimension_sections").i32s("qwen4exp.rope.dimension_sections", {2, 1, 1, 0});
    GgufWriter p = xs::test::tiny_qwen35_projector(xs::test::TinyQwen4{}.hidden);
    change(w, p);
    gguf_import::ImportOptions o;
    o.source = xs::test::write_tiny_qwen4_parts(w, (dir / "tiny").string());
    if (with_projector) {
        p.write(dir / "mmproj.gguf");
        o.mmproj = dir / "mmproj.gguf";
    }
    o.output = dir / "pack";
    try {
        gguf_import::import_gguf(o);
    } catch (const Error& e) {
        return e.what();
    }
    return "";
}

image::Image gradient(int64_t width, int64_t height) {
    image::Image img;
    img.width = width;
    img.height = height;
    img.rgb.resize(static_cast<size_t>(width * height * 3));
    for (size_t i = 0; i < img.rgb.size(); ++i)
        img.rgb[i] = static_cast<uint8_t>((i * 37 + i / 7) % 251);
    return img;
}

}  // namespace

TEST_SUITE("gguf import qwen4") {
    TEST_CASE("qwen4exp --mmproj: the tower under the release's names, vision_config beside the text config") {
        const TempDir work("xs_gguf_qwen4_vision_1");
        REQUIRE(import(work.path, true, [](GgufWriter&, GgufWriter&) {}) == "");
        const fs::path pack = work.path / "pack";

        const nlohmann::json config = read_json(pack / "config.json");
        CHECK(config.at("model_type") == "qwen4_moe");
        CHECK(config.at("architectures") == nlohmann::json::array({"Qwen4MoeForConditionalGeneration"}));
        CHECK(config.at("text_config").at("model_type") == "qwen4_moe_text");
        CHECK(config.at("image_token_id") == xs::test::tiny_qwen4_image_token());
        const nlohmann::json& v = config.at("vision_config");
        CHECK(v.at("model_type") == "qwen4_moe_vision");
        CHECK(v.at("depth") == xs::test::kLayers);
        CHECK(v.at("hidden_size") == xs::test::kTower);
        CHECK(v.at("out_hidden_size") == xs::test::TinyQwen4{}.hidden);
        CHECK(v.at("temporal_patch_size") == 2);
        CHECK(v.at("deepstack_visual_indexes").empty());
        const nlohmann::json pre = read_json(pack / "preprocessor_config.json");
        CHECK(pre.at("processor_class") == "Qwen4VLProcessor");
        CHECK(pre.at("size").at("shortest_edge") == 65536);
        CHECK(pre.at("size").at("longest_edge") == 16777216);
        CHECK(pre.at("image_mean") == nlohmann::json::array({0.5, 0.5, 0.5}));

        const auto weights = SafetensorsWeights::open_dir(pack);
        const gguf::File file(work.path / "mmproj.gguf");
        for (const auto& [from, to] : std::vector<std::pair<std::string, std::string>>{
                 {"v.patch_embd.weight.1", "model.visual.patch_embed.proj.frames.1.weight"},
                 {"v.position_embd.weight", "model.visual.pos_embed.weight"},
                 {"v.blk.1.attn_qkv.weight", "model.visual.blocks.1.attn.qkv.weight"},
                 {"mm.0.weight", "model.visual.merger.linear_fc1.weight"}}) {
            CAPTURE(to);
            REQUIRE(weights->contains(to));
            const TensorView t = weights->get(to);
            const gguf::TensorInfo* info = file.find_tensor(from);
            REQUIRE(info != nullptr);
            CHECK(std::memcmp(t.data, info->view(t.shape).data, t.nbytes()) == 0);
        }

        // The pack loads with its tower, and an image prompt past the sparse budget (16 tokens) runs on cpu-ref.
        const auto model = load_model(pack);
        const VisionEncoder* tower = model->vision();
        REQUIRE(tower != nullptr);
        CHECK(tower->placeholder_token() == xs::test::tiny_qwen4_image_token());
        const auto backend = make_backend("cpu-ref");
        SessionOptions so = xs::test::f32_session();
        so.max_context = 4096;
        const auto encoder = backend->compile(tower->programs(), model->weights(), so);
        const MediaInput m = tower->prepare(gradient(256, 256));  // the least pixels: 8 x 8 tokens, not resized
        CHECK(m.num_tokens == 64);
        std::vector<float> rows;
        for (const EncoderRun& run : m.runs) {
            TensorMap out;
            encoder->run(run.program, run.inputs, out);
            const HostTensor& e = out.at("embeddings");
            rows.insert(rows.end(), e.data<float>(), e.data<float>() + run.rows * e.dim(1));
        }
        std::vector<int32_t> prompt{3, 17, 42};
        const size_t first = prompt.size();
        prompt.insert(prompt.end(), static_cast<size_t>(m.num_tokens), tower->soft_token());
        prompt.insert(prompt.end(), {99, 5, 250, 7});
        std::vector<int32_t> item(prompt.size(), -1);
        std::vector<int64_t> row(prompt.size(), 0);
        std::vector<const float*> row_of(prompt.size(), nullptr);
        for (int64_t r = 0; r < m.num_tokens; ++r) {
            item[first + static_cast<size_t>(r)] = 0;
            row[first + static_cast<size_t>(r)] = r;
            row_of[first + static_cast<size_t>(r)] = rows.data() + r * xs::test::TinyQwen4{}.hidden;
        }
        const PromptPositions positions = rotary_positions(item, row, std::vector<MediaInput>{m});
        const auto session = backend->compile(model->graph(), model->weights(), so);
        TensorMap inputs, outputs;
        model->prepare_positioned_inputs(prompt, 0, positions.positions, row_of, inputs);
        CHECK(inputs.count("row_positions") == 1);  // the group keys' positions on three axes
        session->run(inputs, outputs);
        const HostTensor& logits = outputs.at("logits");
        bool finite = logits.numel() > 0;
        for (int64_t i = 0; i < logits.numel(); ++i)
            finite = finite && std::isfinite(logits.data<float>()[i]);
        CHECK(finite);

        // --image-max-pixels lowers the processor's bound: 512 x 512 resized within 131,072 pixels, to 352 x 352.
        const auto bounded = load_model(pack, LoadOptions{.image_max_pixels = 131072});
        CHECK(bounded->vision()->prepare(gradient(512, 512)).num_tokens == 11 * 11);
        CHECK(tower->prepare(gradient(512, 512)).num_tokens == 16 * 16);
    }

    TEST_CASE("qwen4exp without --mmproj: no vision_config, a model without a tower") {
        const TempDir work("xs_gguf_qwen4_vision_2");
        REQUIRE(import(work.path, false, [](GgufWriter&, GgufWriter&) {}) == "");
        const nlohmann::json config = read_json(work.path / "pack" / "config.json");
        CHECK(!config.contains("vision_config"));
        CHECK(!fs::exists(work.path / "pack" / "preprocessor_config.json"));
        CHECK(load_model(work.path / "pack")->vision() == nullptr);
    }

    TEST_CASE("qwen4exp --mmproj: refusals name what is wrong") {
        const TempDir work("xs_gguf_qwen4_vision_3");
        CHECK(has(import(work.path, true,
                         [](GgufWriter&, GgufWriter& p) {
                             p.drop_value("clip.vision.projection_dim").u32("clip.vision.projection_dim", 96);
                         }),
                  "another model's"));
        CHECK(has(import(work.path, true,
                         [](GgufWriter&, GgufWriter& p) {
                             p.drop_value("clip.projector_type").string("clip.projector_type", "gemma4v");
                         }),
                  "is not a Qwen3-VL vision tower"));
        // The n-gram hashing's image token must be the tower's.
        CHECK(has(import(work.path, true,
                         [](GgufWriter& w, GgufWriter&) {
                             w.drop_value("qwen4exp.ple.image_token_id").u32("qwen4exp.ple.image_token_id", 100);
                         }),
                  "ple.image_token_id 100 is not <|image_pad|>"));
    }
}
