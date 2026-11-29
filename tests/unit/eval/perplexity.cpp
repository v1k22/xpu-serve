// eval::perplexity on a tiny random Qwen3.5 on cpu-ref: chunks, the scored rows' negative log-likelihood against
// running each prefix alone through the step graph, steps of any size giving the same, a base file read back (KL 0,
// the same top token everywhere), a q4 pack of the model against its checkpoint's base, and refusals by name.
#include <doctest/doctest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <vector>

#include "backend/backend_test_util.h"
#include "backend/cpu_ref/cpu_backend.h"
#include "convert/convert.h"
#include "eval/perplexity.h"
#include "model/tiny_checkpoints.h"
#include "models/model.h"
#include "util/error.h"

using namespace xs;
namespace fs = std::filesystem;
using xs::test::TempDir;
using xs::test::TinyQwen;
using xs::test::write_tiny_qwen;

namespace {

std::vector<int32_t> text_ids(size_t n) {
    std::vector<int32_t> ids(n);
    for (size_t i = 0; i < n; ++i)
        ids[i] = static_cast<int32_t>((i * 7919 + 13) % 256);
    return ids;
}

SessionOptions f32(int64_t context) {
    SessionOptions so;
    so.precision = DType::F32;
    so.max_context = context;
    return so;
}

}  // namespace

TEST_SUITE("eval") {
    TEST_CASE("perplexity chunks: the prefix and the next tokens of the text each, at most the chunks asked for") {
        const std::vector<int32_t> text = text_ids(30);
        const std::vector<int32_t> bos{200};
        const auto chunks = eval::make_chunks(text, bos, 8, 0);
        REQUIRE(chunks.size() == 4);  // 30 tokens, 7 a chunk
        CHECK(chunks[1] ==
              std::vector<int32_t>{200, text[7], text[8], text[9], text[10], text[11], text[12], text[13]});
        CHECK(eval::make_chunks(text, {}, 8, 2).size() == 2);
        CHECK_THROWS_WITH_AS(eval::make_chunks(text, {}, 64, 0), doctest::Contains("fewer than one chunk"), Error);
        CHECK_THROWS_WITH_AS(eval::make_chunks(text, bos, 2, 0), doctest::Contains("too short"), Error);
    }

    TEST_CASE("perplexity: each scored row is the step graph's prediction from its prefix alone; a base read back") {
        const TempDir work("xs_eval_ppl");
        const fs::path src = work.path / "tiny-qwen";
        write_tiny_qwen(src, TinyQwen{}, 11);
        const auto model = load_model(src, LoadOptions{.vision = false, .batch = true});
        REQUIRE(model->batch_graph() != nullptr);
        const auto cpu = make_cpu_ref_backend();
        const int64_t context = 16;
        const auto chunks = eval::make_chunks(text_ids(40), {}, context, 0);
        REQUIRE(chunks.size() == 2);
        const auto session = cpu->compile(*model->batch_graph(), model->weights(), f32(context));

        // The step graph over each scored row's prefix, from a fresh state.
        const auto step = cpu->compile(model->graph(), model->weights(), f32(context));
        double nll = 0;
        int64_t scored = 0;
        for (const auto& chunk : chunks) {
            for (int64_t r = eval::first_scored(context); r < context - 1; ++r) {
                step->reset();
                TensorMap in, out;
                model->prepare_inputs(std::span<const int32_t>(chunk).first(static_cast<size_t>(r + 1)), 0, {}, in);
                step->run(in, out);
                const HostTensor& l = out.at("logits");
                const float* row = l.data<float>();
                double peak = -1e30, sum = 0;
                for (int64_t i = 0; i < l.numel(); ++i)
                    peak = std::max(peak, static_cast<double>(row[i]));
                for (int64_t i = 0; i < l.numel(); ++i)
                    sum += std::exp(row[i] - peak);
                nll -= row[chunk[static_cast<size_t>(r + 1)]] - peak - std::log(sum);
                ++scored;
            }
        }
        nll /= static_cast<double>(scored);

        eval::PerplexityReport whole;
        for (const int64_t rows : {int64_t{3}, int64_t{5}, context}) {
            eval::PerplexityOptions po;
            po.step = rows;
            const fs::path base_file = work.path / ("base" + std::to_string(rows));
            eval::BaseWriter save(base_file, model->info().vocab_size, chunks);
            const eval::PerplexityReport r = eval::perplexity(*model, *session, chunks, po, &save, nullptr);
            MESSAGE("steps of ", rows, " rows: perplexity ", r.perplexity(), " over ", r.scored, " tokens");
            CHECK(r.chunks == 2);
            CHECK(r.scored == scored);
            CHECK(r.nll == doctest::Approx(nll).epsilon(1e-5));
            CHECK_FALSE(r.compared);
            whole = r;

            eval::BaseReader base(base_file);
            CHECK(base.context() == context);
            CHECK(base.chunks() == chunks);
            const eval::PerplexityReport again = eval::perplexity(*model, *session, chunks, po, nullptr, &base);
            CHECK(again.compared);
            CHECK(again.kl.mean < 1e-5);  // the base's f16 log-probabilities
            CHECK(again.same_top == 1.0);
            CHECK(again.base_nll == doctest::Approx(again.nll).epsilon(1e-3));
        }

        // A q4 pack of the model against the checkpoint's base: further, as KL measures it.
        ConvertOptions o;
        o.source = src;
        o.output = work.path / "q4";
        o.format = DType::Q4;
        o.group = 32;
        o.min_elements = 0;
        convert_model(o);
        const auto pack = load_model(o.output, LoadOptions{.vision = false, .batch = true});
        const auto packed = cpu->compile(*pack->batch_graph(), pack->weights(), f32(context));
        eval::BaseReader base(work.path / ("base" + std::to_string(context)));
        const eval::PerplexityReport q4 = eval::perplexity(*pack, *packed, chunks, {}, nullptr, &base);
        MESSAGE("q4 pack against the checkpoint: KL ", q4.kl.mean, ", same top token ", q4.same_top, ", perplexity ",
                q4.perplexity(), " against ", q4.base_perplexity());
        CHECK(q4.kl.mean > 1e-4);
        CHECK(q4.kl.max >= q4.kl.p99);
        CHECK(q4.base_nll == doctest::Approx(whole.nll).epsilon(1e-3));

        // Another text is not the base's.
        auto other = chunks;
        other[0][3] = (other[0][3] + 1) % 256;
        eval::BaseReader again(work.path / ("base" + std::to_string(context)));
        CHECK_THROWS_WITH_AS(eval::perplexity(*model, *session, other, {}, nullptr, &again),
                             doctest::Contains("not the base file's"), Error);
        std::ofstream(work.path / "junk") << "not a base file";
        CHECK_THROWS_WITH_AS(eval::BaseReader(work.path / "junk"), doctest::Contains("is not a base file"), Error);
    }
}
