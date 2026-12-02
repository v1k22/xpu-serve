// A GGUF file of an image pipeline's DiT as a model (hub/pipeline_source.h), against a Hub in the test process: -hf of
// the DiT's repository gives the pack convert writes from the three sources (the DiT's file, the pipeline its model
// card names, the text encoder's file at the DiT's quantization from the release's GGUF repository under the DiT
// repository's owner), with only what the import reads downloaded (no DiT or text encoder weights of the pipeline, no
// other quantization, no vision tower) and nothing again the second time; the text encoder's repository under the
// release's own owner, else the pipeline's own text encoder; named sources in place of the found ones; a file on disk
// with --base and the text encoder's file beside it, imported again when one changes; refusals by name.
#include <doctest/doctest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>

#include "convert/gguf/gguf_import.h"
#include "convert/tiny_qwen_image_gguf.h"
#include "fake_hub.h"
#include "hub/model_source.h"
#include "hub/select.h"
#include "io/gguf_test_util.h"
#include "util/error.h"

using namespace xs;
using namespace xs::hub;
namespace fs = std::filesystem;
using xs::test::FakeHub;
using xs::test::HubTempDir;
using xs::test::pattern_bytes;
using xs::test::read_file;
namespace qi = xs::test::qwen_image_gguf;

namespace {

constexpr const char* kCard =
    "---\nbase_model: org/Tiny-Image\nbase_model_relation: quantized\ntags:\n- gguf\n---\n# Tiny\n";

// The files a test publishes, written once under `root`.
struct Files {
    fs::path root, base, dit, te_q8, te_q4, mmproj;
    explicit Files(const fs::path& r)
        : root(r),
          base(r / "base"),
          dit(r / "tiny-image-Q8_0.gguf"),
          te_q8(r / "Qwen3-VL-8B-Instruct-Q8_0.gguf"),
          te_q4(r / "Qwen3-VL-8B-Instruct-Q4_K_M.gguf"),
          mmproj(r / "mmproj-F16.gguf") {
        qi::write_base(base);
        qi::Pair d(21), t8(22), t4(23);
        qi::dit_file(d).write(dit);
        qi::text_file(t8).write(te_q8);
        qi::text_file(t4).write(te_q4);
        test::GgufWriter().string("general.architecture", "clip").write(mmproj);
    }
};

// The pipeline's repository: its files as write_base made them, the DiT's weights (which nothing should download),
// a picture.
void add_pipeline(FakeHub& hub, const std::string& repo, const Files& f) {
    for (const auto& e : fs::recursive_directory_iterator(f.base)) {
        if (!e.is_regular_file()) continue;
        const std::string path = e.path().lexically_relative(f.base).generic_string();
        hub.add(repo, path, read_file(e.path()), e.path().extension() == ".safetensors");
    }
    hub.add(repo, "transformer/diffusion_pytorch_model.safetensors", pattern_bytes(9000, 7));
    hub.add(repo, "transformer/diffusion_pytorch_model.safetensors.index.json", "{}", false);
    hub.add(repo, "assets/qr.png", pattern_bytes(300, 8));
    hub.add(repo, "README.md", "# Tiny-Image", false);
}

void add_text_encoder(FakeHub& hub, const std::string& repo, const Files& f) {
    hub.add(repo, "Qwen3-VL-8B-Instruct-Q8_0.gguf", read_file(f.te_q8));
    hub.add(repo, "Qwen3-VL-8B-Instruct-Q4_K_M.gguf", read_file(f.te_q4));
    hub.add(repo, "mmproj-F16.gguf", read_file(f.mmproj));
}

fs::path snapshot(const SourceOptions& o, const std::string& repo) {
    std::string folder = "models--" + repo;
    folder.replace(folder.find('/'), 1, "--");
    return o.hub.cache / folder / "snapshots" / FakeHub::kCommit;
}

// The pack convert writes from files on disk.
fs::path local_pack(const Files& f, const fs::path& te, const fs::path& out) {
    gguf_import::ImageImportOptions io;
    io.source = f.dit;
    io.base = f.base;
    io.text_encoder = te;
    io.output = out;
    gguf_import::import_image_gguf(io);
    return out;
}

}  // namespace

TEST_SUITE("hub image pipeline") {
    TEST_CASE("-hf of a DiT's file: the pipeline its model card names, the text encoder's file at its quantization") {
        FakeHub hub;
        HubTempDir dir("xs_hub_dit");
        const Files f(dir.path / "files");
        add_pipeline(hub, "org/Tiny-Image", f);
        add_text_encoder(hub, "org/Qwen3-VL-8B-Instruct-GGUF", f);
        hub.add("org/Tiny-Image-GGUF", "tiny-image-Q8_0.gguf", read_file(f.dit));
        hub.add("org/Tiny-Image-GGUF", "tiny-image-Q6_K.gguf", read_file(f.dit));
        hub.add("org/Tiny-Image-GGUF", "README.md", kCard, false);
        hub.add("org/Tiny-Image-GGUF", "assets/cafe.png", pattern_bytes(200, 9));
        SourceOptions o;
        o.hub = hub.options(dir.path / "hf");
        o.cache = dir.path / "xs";

        const ModelSource m = resolve_model({.hf = "org/Tiny-Image-GGUF:Q8_0"}, FileRole::Model, o);
        CHECK(m.name == "org/Tiny-Image-GGUF:Q8_0");
        CHECK(m.dir.filename() == "tiny-image-Q8_0+Qwen3-VL-8B-Instruct-Q8_0");
        CHECK(m.dir.parent_path().parent_path().filename() == "models--org--Tiny-Image-GGUF");
        const fs::path local = local_pack(f, f.te_q8, dir.path / "local");
        for (const char* file :
             {"transformer/model.safetensors", "transformer/config.json", "text_encoder/model.safetensors",
              "text_encoder/config.json", "model_index.json", "vae/diffusion_pytorch_model.safetensors",
              "scheduler/scheduler_config.json", "processor/tokenizer.json"}) {
            CAPTURE(file);
            REQUIRE(fs::is_regular_file(m.dir / file));  // a hard link to a snapshot's relative link would dangle
            CHECK(read_file(m.dir / file) == read_file(local / file));
        }
        CHECK(read_file(m.dir / ".source") == std::string("base org/Tiny-Image@") + FakeHub::kCommit +
                                                  "\ntext-encoder org/Qwen3-VL-8B-Instruct-GGUF@" + FakeHub::kCommit +
                                                  " Qwen3-VL-8B-Instruct-Q8_0.gguf\n");
        // Only what the import reads: no weights the GGUF files stand in for, no other quantization, no pictures.
        const fs::path base = snapshot(o, "org/Tiny-Image"), te = snapshot(o, "org/Qwen3-VL-8B-Instruct-GGUF");
        CHECK(fs::exists(base / "vae" / "diffusion_pytorch_model.safetensors"));
        for (const fs::path& p : {base / "transformer" / "diffusion_pytorch_model.safetensors",
                                  base / "transformer" / "diffusion_pytorch_model.safetensors.index.json",
                                  base / "text_encoder" / "model.safetensors", base / "assets" / "qr.png",
                                  te / "Qwen3-VL-8B-Instruct-Q4_K_M.gguf", te / "mmproj-F16.gguf",
                                  snapshot(o, "org/Tiny-Image-GGUF") / "tiny-image-Q6_K.gguf",
                                  snapshot(o, "org/Tiny-Image-GGUF") / "assets" / "cafe.png"}) {
            CAPTURE(p);
            CHECK_FALSE(fs::exists(p));
        }
        // The second time: nothing downloaded or imported again.
        const auto written = fs::last_write_time(m.dir / "transformer" / "model.safetensors");
        const int requests = hub.file_requests;
        CHECK(resolve_model({.hf = "org/Tiny-Image-GGUF:Q8_0"}, FileRole::Model, o).dir == m.dir);
        CHECK(hub.file_requests == requests);
        CHECK(fs::last_write_time(m.dir / "transformer" / "model.safetensors") == written);
        // Offline, from the cache alone.
        SourceOptions off = o;
        off.hub.offline = true;
        CHECK(resolve_model({.hf = "org/Tiny-Image-GGUF:Q8_0"}, FileRole::Model, off).dir == m.dir);

        // convert reads the same sources.
        const SourceFiles s = source_files({.hf = "org/Tiny-Image-GGUF:Q8_0"}, FileRole::Model, o);
        CHECK(s.base == base);
        CHECK(s.text_encoder == te / "Qwen3-VL-8B-Instruct-Q8_0.gguf");
        CHECK(s.commit == FakeHub::kCommit);

        // A quantization the text encoder's repository lacks: its Q8_0.
        const ModelSource q6 = resolve_model({.hf = "org/Tiny-Image-GGUF:Q6_K"}, FileRole::Model, o);
        CHECK(q6.dir.filename() == "tiny-image-Q6_K+Qwen3-VL-8B-Instruct-Q8_0");

        // A text encoder the user names: another quantization of the repository, or a file on disk.
        const ModelSource q4 =
            resolve_model({.hf = "org/Tiny-Image-GGUF:Q8_0", .text_encoder = "org/Qwen3-VL-8B-Instruct-GGUF:Q4_K_M"},
                          FileRole::Model, o);
        CHECK(q4.dir.filename() == "tiny-image-Q8_0+Qwen3-VL-8B-Instruct-Q4_K_M");
        CHECK(read_file(q4.dir / "text_encoder" / "model.safetensors") ==
              read_file(local_pack(f, f.te_q4, dir.path / "local_q4") / "text_encoder" / "model.safetensors"));
        const SourceFiles named =
            source_files({.hf = "org/Tiny-Image-GGUF:Q8_0", .text_encoder = f.te_q4.string()}, FileRole::Model, o);
        CHECK(named.text_encoder == f.te_q4);
        CHECK(named.commit.empty());  // filed by its files
        CHECK(model_dir(named, o).dir.parent_path().parent_path().filename() == "local");
    }

    TEST_CASE("the text encoder's repository under the release's owner, else the pipeline's own; a named pipeline") {
        FakeHub hub;
        HubTempDir dir("xs_hub_dit_owner");
        const Files f(dir.path / "files");
        add_pipeline(hub, "org/Tiny-Image", f);
        add_text_encoder(hub, "Qwen/Qwen3-VL-8B-Instruct-GGUF", f);  // the release's owner's (QwenImage21Pipeline's)
        hub.add("other/Tiny-Image-GGUF", "tiny-image-Q4_K_M.gguf", read_file(f.dit));
        hub.add("other/Tiny-Image-GGUF", "README.md", kCard, false);
        hub.add("solo/Tiny-Image-GGUF", "tiny-image-Q8_0.gguf", read_file(f.dit));  // no model card
        SourceOptions o;
        o.hub = hub.options(dir.path / "hf");
        o.cache = dir.path / "xs";
        // -hf without a quantization: the repository's Q4_K_M, and the text encoder's
        const ModelSource m = resolve_model({.hf = "other/Tiny-Image-GGUF"}, FileRole::Model, o);
        CHECK(m.dir.filename() == "tiny-image-Q4_K_M+Qwen3-VL-8B-Instruct-Q4_K_M");

        CHECK_THROWS_WITH_AS(resolve_model({.hf = "solo/Tiny-Image-GGUF:Q8_0"}, FileRole::Model, o),
                             doctest::Contains("solo/Tiny-Image-GGUF's model card names no base_model"), Error);
        // The pipeline named: no GGUF repository of the text encoder under solo, but under the release's owner.
        const ModelSource named =
            resolve_model({.hf = "solo/Tiny-Image-GGUF:Q8_0", .base = "org/Tiny-Image"}, FileRole::Model, o);
        CHECK(named.dir.filename() == "tiny-image-Q8_0+Qwen3-VL-8B-Instruct-Q8_0");

        // Nowhere a GGUF file of the text encoder: the pipeline's own, its weights downloaded.
        FakeHub bare;
        add_pipeline(bare, "org/Tiny-Image", f);
        bare.add("org/Tiny-Image-GGUF", "tiny-image-Q8_0.gguf", read_file(f.dit));
        bare.add("org/Tiny-Image-GGUF", "README.md", kCard, false);
        SourceOptions ob = o;
        ob.hub = bare.options(dir.path / "hf_bare");
        ob.cache = dir.path / "xs_bare";
        const ModelSource own = resolve_model({.hf = "org/Tiny-Image-GGUF:Q8_0"}, FileRole::Model, ob);
        CHECK(own.dir.filename() == "tiny-image-Q8_0");
        CHECK(read_file(own.dir / "text_encoder" / "model.safetensors") ==
              read_file(f.base / "text_encoder" / "model.safetensors"));
        CHECK_FALSE(fs::exists(snapshot(ob, "org/Tiny-Image") / "transformer" / "diffusion_pytorch_model.safetensors"));
    }

    TEST_CASE("a DiT's file on disk with --base: the text encoder's file beside it, imported again when one changes") {
        HubTempDir dir("xs_hub_dit_local");
        const Files f(dir.path / "files");
        SourceOptions o;
        o.hub.offline = true;
        o.hub.cache = dir.path / "hf";
        o.cache = dir.path / "xs";
        const ModelSpec spec{.path = f.dit.string(), .base = f.base.string()};
        const ModelSource m = resolve_model(spec, FileRole::Model, o);
        CHECK(m.dir.filename() == "tiny-image-Q8_0+Qwen3-VL-8B-Instruct-Q8_0");
        CHECK(m.dir.parent_path().parent_path().filename() == "local");
        CHECK(read_file(m.dir / "text_encoder" / "model.safetensors") ==
              read_file(local_pack(f, f.te_q8, dir.path / "local") / "text_encoder" / "model.safetensors"));
        CHECK(resolve_model(spec, FileRole::Model, o).dir == m.dir);
        // The text encoder's file rewritten: imported again.
        const std::string before = read_file(m.dir / "text_encoder" / "model.safetensors");
        fs::rename(f.te_q4, f.te_q8);
        // the files were written within one tick of the file system's clock: a later modification time, as a rewrite
        // a moment later has
        fs::last_write_time(f.te_q8, fs::last_write_time(f.te_q8) + std::chrono::seconds(2));
        CHECK(resolve_model(spec, FileRole::Model, o).dir == m.dir);
        CHECK(read_file(m.dir / "text_encoder" / "model.safetensors") != before);
        // Alone in its folder: the pipeline's own text encoder.
        fs::create_directories(dir.path / "alone");
        fs::copy_file(f.dit, dir.path / "alone" / "tiny-image-Q8_0.gguf");
        const ModelSource alone =
            resolve_model({.path = (dir.path / "alone" / "tiny-image-Q8_0.gguf").string(), .base = f.base.string()},
                          FileRole::Model, o);
        CHECK(read_file(alone.dir / "text_encoder" / "model.safetensors") ==
              read_file(f.base / "text_encoder" / "model.safetensors"));
    }

    TEST_CASE("an image pipeline's DiT: refusals by name") {
        FakeHub hub;
        HubTempDir dir("xs_hub_dit_refused");
        const Files f(dir.path / "files");
        hub.add("org/not-a-pipeline", "config.json", R"({"model_type": "tiny"})", false);
        hub.add("org/not-a-pipeline", "model.safetensors", pattern_bytes(100, 1));
        hub.add("org/Tiny-Image-GGUF", "tiny-image-Q8_0.gguf", read_file(f.dit));
        hub.add("org/Tiny-Image-GGUF", "README.md", "---\nbase_model:\n- org/a\n- org/b\n---\n", false);
        SourceOptions o;
        o.hub = hub.options(dir.path / "hf");
        o.cache = dir.path / "xs";
        const auto refused = [&](const ModelSpec& spec, const std::string& words) {
            CAPTURE(words);
            CHECK_THROWS_WITH_AS(resolve_model(spec, FileRole::Model, o), doctest::Contains(words), Error);
        };
        refused({.hf = "org/Tiny-Image-GGUF:Q8_0"}, "names several base models");
        refused({.hf = "org/Tiny-Image-GGUF:Q8_0", .base = "org/not-a-pipeline"}, "org/not-a-pipeline is not an image");
        refused({.hf = "org/Tiny-Image-GGUF:Q8_0", .base = f.root.string()}, "is not an image pipeline");
        refused({.hf = "org/Tiny-Image-GGUF:Q8_0", .base = "org/Tiny-Image:Q8_0"}, "not of GGUF files");
        refused({.path = f.dit.string()}, "--base <dir | org/name>");
        refused({.path = f.dit.string(), .mtp = f.te_q8}, "--mtp and --mmproj are a language model's");
        refused({.path = f.dit.string(), .base = f.base.string(), .text_encoder = f.base.string()},
                "is not a GGUF file");
        // --base and --text-encoder belong to a DiT's file
        refused({.path = f.te_q8.string(), .base = f.base.string()}, "--base goes with a GGUF file of an image");
        refused({.path = f.base.string(), .text_encoder = f.te_q8.string()}, "--text-encoder goes with");
        refused({.hf = "org/not-a-pipeline", .base = f.base.string()}, "--base goes with");
    }

    TEST_CASE("a GGUF file's quantization tag, and a file by it, else Q8_0, else the one model") {
        CHECK(quant_tag("qwen-image-2.1-Q8_0.gguf") == "Q8_0");
        CHECK(quant_tag("Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf") == "UD-Q4_K_XL");
        CHECK(quant_tag("qwen-image-2.1-F16.gguf") == "F16");
        CHECK(quant_tag("model.BF16-00001-of-00002.gguf") == "BF16");
        CHECK(quant_tag("Qwen3-VL-8B-Instruct.gguf") == "");
        CHECK(quant_tag("Qwen3-VL-8B-Instruct-Quick.gguf") == "");
        RepoListing l;
        l.repo = "org/te";
        for (const char* p : {"m-Q4_K_M.gguf", "m-UD-Q4_K_M.gguf", "m-Q8_0.gguf", "mmproj-F16.gguf", "mtp-m-Q8_0.gguf",
                              "m-BF16-00001-of-00002.gguf", "m-BF16-00002-of-00002.gguf"})
            l.files.push_back(RepoFile{p, 1, "", ""});
        CHECK(select_by_quant(l, "Q4_K_M").gguf == "m-Q4_K_M.gguf");
        CHECK(select_by_quant(l, "UD-Q4_K_M").gguf == "m-UD-Q4_K_M.gguf");
        CHECK(select_by_quant(l, "Q6_K").gguf == "m-Q8_0.gguf");
        CHECK(select_by_quant(l, "").gguf == "m-Q8_0.gguf");
        CHECK(select_by_quant(l, "BF16").paths.size() == 2);
        RepoListing one;
        one.repo = "org/one";
        one.files = {RepoFile{"m-IQ4_XS.gguf", 1, "", ""}, RepoFile{"mmproj-F16.gguf", 1, "", ""}};
        CHECK(select_by_quant(one, "Q6_K").gguf == "m-IQ4_XS.gguf");
        RepoListing none;
        none.repo = "org/none";
        none.files = {RepoFile{"a-Q4_K_M.gguf", 1, "", ""}, RepoFile{"b-Q5_K_M.gguf", 1, "", ""}};
        CHECK(select_by_quant(none, "Q6_K").gguf.empty());
    }
}
