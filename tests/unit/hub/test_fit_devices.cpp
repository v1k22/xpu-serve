// CLAUDE.md section 9: `-hf` of a language model's checkpoint that does not fit the device(s) serves its q4 pack,
// converted once into the cache; one that fits, a pack, a local directory and a backend that knows no memory are
// served as they are.

#include <doctest/doctest.h>

#include <filesystem>

#include "../model/tiny_checkpoints.h"
#include "hub/fit_devices.h"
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
