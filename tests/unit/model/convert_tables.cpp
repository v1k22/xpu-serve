// convert's --table: the tables a model reads on the host (Qwen4's n-gram table) at q8 by default and at q4 on
// request, recorded in the manifest, and the rows the host reads from them within each format's rounding of the
// checkpoint's (the tiny Qwen4 of tiny_qwen4_gguf.h, its twin checkpoint in the release's layout).
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "convert/convert.h"
#include "convert/tiny_qwen4_gguf.h"
#include "engine/types.h"
#include "io/safetensors.h"
#include "models/model.h"
#include "tiny_checkpoints.h"

using namespace xs;
namespace fs = std::filesystem;

namespace {

const std::vector<int32_t> kTokens{3, 17, 42, 99, 5, 250, 7, 8, 64, 128, 260, 33, 71, 265, 9, 12, 44, 101, 202, 19};

// The n-gram rows a step of kTokens reads, from the start of a sequence.
std::vector<float> ngram_rows(const fs::path& dir) {
    const auto model = load_model(dir.string(), LoadOptions{.vision = false});
    TensorMap inputs;
    const auto n = static_cast<int64_t>(kTokens.size());
    model->prepare_step_inputs({}, kTokens, 0, consecutive_positions(0, n), {}, inputs);
    const HostTensor& rows = inputs.at("ngram_rows");
    return {rows.data<float>(), rows.data<float>() + rows.numel()};
}

// Largest |a - b| over the largest |b|.
double relative_error(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double diff = 0, scale = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff = std::max(diff, static_cast<double>(std::fabs(a[i] - b[i])));
        scale = std::max(scale, static_cast<double>(std::fabs(b[i])));
    }
    return diff / scale;
}

}  // namespace

TEST_SUITE("convert tables") {
    TEST_CASE("Qwen4's n-gram table: q8 by default, q4 on request, its rows within each format's rounding") {
        const xs::test::TempDir work("xs_convert_tables");
        xs::test::build_tiny_qwen4_gguf(work.path, 11);
        const fs::path twin = work.path / "twin";
        const std::vector<std::string> tables = load_model(twin.string(), LoadOptions{.vision = false})->host_tables();
        REQUIRE_FALSE(tables.empty());
        const auto convert = [&](DType table, const std::string& name, QuantMethod method = QuantMethod::Rtn) {
            ConvertOptions o;
            o.source = twin;
            o.output = work.path / name;
            o.format = DType::Q4;
            o.group = 32;
            o.min_elements = 64;  // the tiny table's shards
            o.method = method;
            o.backend = "cpu-ref";
            o.calibration_ids = kTokens;  // GPTQ: the matmul weights calibrated, the table rounded to nearest
            o.calibration_sample = 16;
            o.table_format = table;
            convert_model(o);
            nlohmann::json manifest;
            std::ifstream(o.output / kPackManifest) >> manifest;
            for (const std::string& t : tables) {
                CAPTURE(t);
                CHECK(manifest["tensors"][t]["format"] == (table == DType::Q4 ? "q4" : "q8"));
            }
            CHECK(manifest["quant"]["host_tables"] == (table == DType::Q4 ? "q4" : "q8"));
            return o.output;
        };
        const fs::path q8 = convert(DType::Q8, "q8");
        const fs::path q4 = convert(DType::Q4, "q4");
        const fs::path gptq = convert(DType::Q4, "gptq", QuantMethod::Gptq);

        const std::vector<float> want = ngram_rows(twin);
        // the twin's table holds Q8_0's values, which q8 at 32 columns keeps exactly
        const double e8 = relative_error(ngram_rows(q8), want), e4 = relative_error(ngram_rows(q4), want);
        MESSAGE("n-gram rows against the checkpoint's: q8 ", e8, ", q4 ", e4, " (largest error over largest value)");
        CHECK(e8 < 0.01);
        CHECK(e4 < 0.1);
        CHECK(e4 > e8);
        CHECK(ngram_rows(gptq) == ngram_rows(q4));  // the table is rounded to nearest whatever the method
    }
}
