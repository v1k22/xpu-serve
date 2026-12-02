// A Qwen-Image 2.1 pipeline from GGUF files (gguf_import::import_image_gguf): a tiny DiT written as unsloth's files are
// (no metadata, ComfyUI's names, gate and up fused, txt_in and img_in in BF16, matrices in Q8_0) and a tiny Qwen3-VL
// text decoder's file (qwen3vl, Q8_0), beside a base pipeline's configs. The pack's denoiser gives the velocity of
// the twin checkpoint its blocks decode to, its text encoder the twin's rows, on cpu-ref; the rest of the pipeline
// comes from the base; refusals by name. Planted: gate and up taken in each other's place.

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <random>

#include <nlohmann/json.hpp>

#include "backend/backend.h"
#include "backend/cpu_ref/cpu_backend.h"
#include "convert/gguf/gguf_import.h"
#include "convert/tiny_qwen_image_gguf.h"
#include "io/gguf_test_util.h"
#include "io/safetensors.h"
#include "io/safetensors_writer.h"
#include "models/image_model.h"
#include "models/qwen_image/qwen_image.h"
#include "util/error.h"
#include "util/half.h"

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;
using xs::test::GgufWriter;
using namespace xs::test::qwen_image_gguf;

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_twin(const fs::path& dir, const std::map<std::string, Tensor>& tensors, const Json& config,
                const std::string& file) {
    std::vector<xs::OutUnit> units;
    for (const auto& [name, t] : tensors) {
        xs::OutUnit u;
        u.tensors = {xs::OutTensor{name, xs::DType::F32, t.shape}};
        const std::vector<float>* v = &t.values;
        u.write = [v](std::ostream& out) {
            out.write(reinterpret_cast<const char*>(v->data()), static_cast<std::streamsize>(v->size() * 4));
        };
        units.push_back(std::move(u));
    }
    fs::create_directories(dir);
    xs::write_safetensors(dir / file, units);
    write_json(dir / "config.json", config);
}

// The prefix and one flow step of a pipeline's denoiser over fixed rows and latents, on cpu-ref.
xs::HostTensor velocity(const xs::ImageModel& model) {
    const auto backend = xs::make_cpu_ref_backend();
    const std::vector<xs::graph::Graph> programs = model.denoiser();
    std::vector<const xs::graph::Graph*> list;
    for (const auto& g : programs)
        list.push_back(&g);
    xs::SessionOptions o;
    o.precision = xs::DType::F32;
    const auto session = backend->compile(list, model.weights(xs::ImageComponent::Denoiser), o);
    std::mt19937 rng(9);
    std::normal_distribution<float> n(0.0f, 1.0f);
    xs::HostTensor rows(xs::DType::F32, {7, kCtx}), latents(xs::DType::F32, {4 * 6, kCh});
    for (float& v : rows.span<float>())
        v = n(rng);
    for (float& v : latents.span<float>())
        v = n(rng);
    xs::TensorMap in, out;
    model.prefix_inputs(rows, in);
    session->run(xs::ImageModel::kPrefixProgram, in, out);
    in.clear();
    out.clear();
    model.step_inputs(96, 64, 7, 0.7f, latents, in);
    session->run(xs::ImageModel::kStepProgram, in, out);
    return out.at("velocity");
}

xs::HostTensor text_rows(const xs::ImageModel& model) {
    const auto backend = xs::make_cpu_ref_backend();
    xs::SessionOptions o;
    o.precision = xs::DType::F32;
    const auto session = backend->compile(model.text_encoder(), model.weights(xs::ImageComponent::TextEncoder), o);
    xs::TensorMap in, out;
    model.text_encoder_inputs(std::vector<int32_t>{3, 17, 42, 5, 88, 1}, in);
    session->run(in, out);
    return out.at("hidden");
}

double max_diff(const xs::HostTensor& a, const xs::HostTensor& b) {
    REQUIRE(a.shape() == b.shape());
    double m = 0;
    for (int64_t i = 0; i < a.numel(); ++i) {
        m = std::max(m, static_cast<double>(std::fabs(a.data<float>()[i] - b.data<float>()[i])));
    }
    return m;
}

struct Dirs {
    fs::path root = fs::temp_directory_path() / "xs_gguf_qwen_image";
    fs::path base = root / "base", dit = root / "dit.gguf", te = root / "te.gguf";
    Dirs() {
        fs::remove_all(root);
        write_base(base);
    }
};

xs::gguf_import::ImportReport import(const Dirs& d, const fs::path& out, bool text = true) {
    xs::gguf_import::ImageImportOptions o;
    o.source = d.dit;
    o.base = d.base;
    o.text_encoder = text ? d.te : fs::path();
    o.output = out;
    return xs::gguf_import::import_image_gguf(o);
}

}  // namespace

TEST_CASE(
    "gguf import of an image pipeline: the DiT's and the text decoder's files as their twins, the rest the base's") {
    const Dirs d;
    Pair dit(21), te(22);
    dit_file(dit).write(d.dit);
    text_file(te).write(d.te);
    const fs::path pack = d.root / "pack";
    const auto report = import(d, pack);
    CHECK(report.architecture == "qwen-image");
    CHECK(fs::exists(pack / "transformer" / "xpu_pack.json"));
    CHECK(fs::exists(pack / "text_encoder" / "xpu_pack.json"));
    for (const char* f : {"model_index.json", "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
                          "processor/tokenizer.json", "scheduler/scheduler_config.json"}) {
        CAPTURE(f);
        CHECK(fs::exists(pack / f));
    }

    // the twin: the base pipeline with the decoded weights
    const fs::path twin = d.root / "twin";
    fs::copy(d.base, twin, fs::copy_options::recursive);
    fs::remove(twin / "text_encoder" / "model.safetensors");
    write_twin(twin / "transformer", dit.twin(), Json::parse(std::ifstream(d.base / "transformer" / "config.json")),
               "diffusion_pytorch_model.safetensors");
    write_twin(twin / "text_encoder", te.twin(), Json::parse(std::ifstream(d.base / "text_encoder" / "config.json")),
               "model.safetensors");
    const auto packed = xs::load_image_model(pack);
    const auto ref = xs::load_image_model(twin);
    const xs::HostTensor v = velocity(*packed);
    CHECK(max_diff(v, velocity(*ref)) < 1e-5);
    CHECK(max_diff(text_rows(*packed), text_rows(*ref)) < 1e-5);

    // planted: a twin with gate and up in each other's place
    const fs::path swapped = d.root / "swapped";
    fs::copy(twin, swapped, fs::copy_options::recursive);
    Pair dit2(21);
    dit_file(dit2, true);
    fs::remove_all(swapped / "transformer");
    write_twin(swapped / "transformer", dit2.twin(), Json::parse(std::ifstream(d.base / "transformer" / "config.json")),
               "diffusion_pytorch_model.safetensors");
    CHECK(max_diff(v, velocity(*xs::load_image_model(swapped))) > 1e-3);

    // without a text decoder's file the base's text encoder comes along
    const fs::path base_te = d.root / "base_te";
    import(d, base_te, false);
    CHECK(read_file(base_te / "text_encoder" / "model.safetensors") ==
          read_file(d.base / "text_encoder" / "model.safetensors"));
}

TEST_CASE("gguf import of an image pipeline: refusals by name") {
    const Dirs d;
    {  // a DiT's file imported alone, as a language model's would be
        Pair p(1);
        dit_file(p).write(d.dit);
        xs::gguf_import::ImportOptions o;
        o.source = d.dit;
        o.output = d.root / "alone";
        CHECK_THROWS_WITH_AS(xs::gguf_import::import_gguf(o), doctest::Contains("--base"), xs::Error);
    }
    Pair te(22);
    text_file(te).write(d.te);
    const auto refused = [&](const GgufWriter& w, const std::string& words, bool text = true) {
        CAPTURE(words);
        w.write(d.dit);
        const fs::path out = d.root / "out";
        fs::remove_all(out);
        CHECK_THROWS_WITH_AS(import(d, out, text), doctest::Contains(words), xs::Error);
    };
    {
        Pair p(1);
        GgufWriter w = dit_file(p);
        w.string("general.architecture", "flux");
        refused(w, "not a file of Qwen-Image 2.1's DiT");
    }
    {
        Pair p(1);
        refused(dit_file(p).drop_tensor("model.diffusion_model.proj_out.weight"), "proj_out.weight");
    }
    {
        Pair p(1);
        GgufWriter w = dit_file(p);
        w.drop_tensor("model.diffusion_model.transformer_blocks.1.img_mlp.out.weight");
        p.add(w, "model.diffusion_model.transformer_blocks.1.img_mlp.out.weight", "x", {kD, kFfn + 32},
              xs::test::kGgmlQ8_0);
        refused(w, "img_mlp.out.weight");
    }
    {
        Pair p(1);
        GgufWriter w = dit_file(p);
        p.add(w, "model.diffusion_model.extra.weight", "y", {kD}, xs::test::kGgmlF32);
        refused(w, "extra.weight");
    }
    Pair p(1);
    const GgufWriter good = dit_file(p);
    Pair t(2);
    text_file(t).drop_value("qwen3vl.block_count").u32("qwen3vl.block_count", 3).write(d.te);
    refused(good, "block_count");
    Pair t2(2);
    text_file(t2).drop_value("general.architecture").string("general.architecture", "qwen3").write(d.te);
    refused(good, "qwen3vl");
    Pair t3(2);
    text_file(t3).u32("qwen3vl.rope.scaling.factor", 2).write(d.te);
    refused(good, "rope.scaling.factor");
}
