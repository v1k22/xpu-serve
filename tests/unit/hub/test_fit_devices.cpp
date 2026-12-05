// CLAUDE.md section 9: `-hf` of a language model's checkpoint that does not fit the device(s) serves its q4 pack,
// converted once into the cache; one that fits, a pack, a local directory and a backend that knows no memory are
// served as they are.

#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

#include "../model/tiny_checkpoints.h"
#include "hub/fit_devices.h"
#include "hub/model_source.h"
#include "models/config_util.h"
#include "io/safetensors.h"

namespace fs = std::filesystem;

namespace {

xs::hub::FitOptions tiny_fit(uint64_t memory) {
    xs::hub::FitOptions o;
    o.backend = "cpu-ref";
    o.memory_bytes = memory;
    o.method = xs::QuantMethod::Rtn;  // the conversion's mechanics; GPTQ's are convert's tests'
    return o;
}

}  // namespace

TEST_SUITE("hub fit devices") {
    TEST_CASE("a checkpoint from the Hub that does not fit is served from its q4 pack, converted once") {
        xs::test::TempDir work("xs_fit_devices");
        const fs::path snapshot = work.path / "hub" / "snapshot";
        xs::test::write_tiny_qwen(snapshot, xs::test::TinyQwen{}, 5);
        xs::hub::ModelSource model{snapshot, "org/tiny", "models--org--tiny", "0123456789abcdef0123"};
        xs::hub::SourceOptions source;
        source.cache = work.path / "cache";

        const xs::hub::DeviceFit fit = xs::hub::device_fit(snapshot, tiny_fit(1000));
        CHECK(fit.weight_bytes > 1000);
        CHECK_FALSE(fit.fits());
        const xs::hub::ModelSource packed = xs::hub::fit_devices(model, tiny_fit(1000), source);
        CHECK(packed.dir == source.cache / "packs" / "models--org--tiny" / "0123456789ab" / "q4");
        CHECK(packed.name == "org/tiny");
        REQUIRE(fs::exists(packed.dir / xs::kPackManifest));
        const auto made = fs::last_write_time(packed.dir / xs::kPackManifest);
        CHECK(xs::hub::fit_devices(model, tiny_fit(1000), source).dir == packed.dir);  // once
        CHECK(fs::last_write_time(packed.dir / xs::kPackManifest) == made);

        // A pack an earlier convert made (no convert_revision: 1) is made again.
        nlohmann::json manifest = xs::cfg::read_json(packed.dir / xs::kPackManifest);
        CHECK(manifest.value("convert_revision", 0) == xs::kConvertRevision);
        manifest.erase("convert_revision");
        std::ofstream(packed.dir / xs::kPackManifest) << manifest.dump();
        CHECK(xs::hub::fit_devices(model, tiny_fit(1000), source).dir == packed.dir);
        CHECK(xs::cfg::read_json(packed.dir / xs::kPackManifest).value("convert_revision", 0) == xs::kConvertRevision);

        // Fits (2 GB), no memory known (cpu-ref's own report), a pack, a local directory: as they are.
        CHECK(xs::hub::fit_devices(model, tiny_fit(uint64_t{2} << 30), source).dir == snapshot);
        CHECK(xs::hub::fit_devices(model, tiny_fit(0), source).dir == snapshot);
        xs::hub::ModelSource pack = model;
        pack.dir = packed.dir;
        CHECK(xs::hub::fit_devices(pack, tiny_fit(1000), source).dir == packed.dir);
        xs::hub::ModelSource local{snapshot, "", "", ""};
        CHECK(xs::hub::fit_devices(local, tiny_fit(1000), source).dir == snapshot);
    }
}

TEST_SUITE("hub commit packs") {
    TEST_CASE("a commit that changes only documents is served from the pack the commit before it made") {
        xs::test::TempDir work("xs_commit_pack");
        const fs::path repo = work.path / "hub" / "models--org--tiny", cache = work.path / "cache";
        const auto blob = [&](const std::string& name, const std::string& text) {
            fs::create_directories(repo / "blobs");
            std::ofstream(repo / "blobs" / name) << text;
        };
        const auto link = [&](const std::string& commit, const std::string& file, const std::string& name) {
            fs::create_directories(repo / "snapshots" / commit);
            fs::create_symlink(fs::path("../../blobs") / name, repo / "snapshots" / commit / file);
        };
        blob("w1", "weights");
        blob("c1", "config");
        blob("c2", "config, another");
        blob("r1", "readme");
        blob("r2", "readme, newer");
        const std::string a = "aaaaaaaaaaaa1111", b = "bbbbbbbbbbbb2222", c = "cccccccccccc3333";
        for (const auto& [commit, config, readme] : {std::tuple{a, "c1", "r1"}, std::tuple{b, "c1", "r2"},
                                                    std::tuple{c, "c2", "r2"}}) {
            link(commit, "model.safetensors", "w1");
            link(commit, "config.json", config);
            link(commit, "README.md", readme);
        }
        const fs::path made_a = cache / "packs" / "models--org--tiny" / "aaaaaaaaaaaa" / "q4";
        fs::create_directories(made_a);
        std::ofstream(made_a / "xpu_pack.json") << "{}";

        const auto pack = [&](const std::string& commit) {
            const fs::path snapshot = repo / "snapshots" / commit;
            CHECK(xs::hub::pack_inputs(snapshot) == std::vector<fs::path>{"config.json", "model.safetensors"});
            return xs::hub::commit_pack(cache, "models--org--tiny", commit, snapshot, "q4",
                                        xs::hub::pack_inputs(snapshot), "xpu_pack.json");
        };
        CHECK(pack(a) == made_a);
        CHECK(pack(b) == made_a);  // only its README changed
        CHECK(pack(c) == cache / "packs" / "models--org--tiny" / "cccccccccccc" / "q4");  // its config changed
    }
}
