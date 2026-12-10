// Qwen4's MTP head as the drafter, in the engine, on cpu-ref: the tiny Qwen4 of tiny_qwen4_gguf.h (its twin
// checkpoint, in the release's layout, and the pack its GGUF file imports into, whose head keeps fc_embedding and
// fc_hidden as one tensor) drafting through the engine with 1 to 3 drafts a round gives exactly the plain greedy
// tokens, the head's sparse attention choosing among groups (the prompt is past the indexer's budget); and requests
// in flight together, their rounds verified and their drafts run as one, give each one's tokens alone.
#include <doctest/doctest.h>

#include <filesystem>
#include <memory>
#include <vector>

#include "backend/cpu_ref/cpu_backend.h"
#include "convert/gguf/gguf_import.h"
#include "convert/tiny_qwen4_gguf.h"
#include "engine/engine.h"
#include "engine/spec/drafter.h"
#include "models/model.h"
#include "test_support.h"

namespace {

using namespace xs;
namespace fs = std::filesystem;

// Past the indexer's budget (16 tokens), with an end of text (265) where the n-gram hashing starts over.
const std::vector<int32_t> kPrompt{3,   17, 42, 99, 5,  250, 7,  8,  64, 128, 260, 33,  71,  265, 9,  12, 44, 101,
                                   202, 19, 77, 88, 21, 13,  14, 15, 16, 150, 151, 152, 153, 154, 40, 41, 42, 43};

// An engine over `dir` on cpu-ref at f32: without speculation (k 0), or drafting k tokens a round with the MTP head;
// `sequences` > 1: requests in flight decode together (their verifies as one step, their drafts as one run).
std::unique_ptr<Engine> engine(const fs::path& dir, int k, int64_t sequences = 1) {
    const bool batch = sequences > 1;
    auto model = load_model(dir, LoadOptions{.vision = false,
                                             .speculation = k > 0,
                                             .batch = batch,
                                             .drafts = k,
                                             .sequences = sequences,
                                             .prefill_chunk = 16});
    std::vector<const graph::Graph*> programs{&model->graph()};
    EngineOptions eo;
    eo.max_context = 256;
    eo.prefill_chunk = 16;
    eo.sequences = sequences;
    SessionOptions so;
    so.precision = DType::F32;
    so.max_context = eo.max_context;
    so.sequences = sequences;
    if (k > 0) {
        const Speculation* spec = model->speculation();
        REQUIRE(spec != nullptr);
        CHECK(spec->drafter_name() == "mtp");
        programs.insert(programs.end(), {&spec->prefill_graph(), &spec->verify_graph(), &spec->draft_graph()});
        so.rewind_tokens = k + 1;
        eo.spec_k = k;
        if (batch) {
            REQUIRE(spec->batch_draft_graph() != nullptr);
            programs.push_back(spec->batch_draft_graph());
            eo.batch = eo.batch_draft = true;
        }
    } else if (batch) {
        programs.push_back(model->batch_graph());
        eo.batch = true;
    }
    auto session = make_cpu_ref_backend()->compile(programs, model->weights(), so);
    return std::make_unique<Engine>(std::move(model), std::move(session), EncoderSessions{}, eo);
}

GenerateRequest greedy(std::vector<int32_t> prompt, int tokens) {
    GenerateRequest r;
    r.prompt = std::move(prompt);
    r.sampling.temperature = 0.0f;
    r.max_new_tokens = tokens;
    return r;
}

}  // namespace

TEST_SUITE("qwen4 mtp") {
    TEST_CASE("Qwen4's MTP head drafting: the plain greedy tokens, alone and with requests in flight together") {
        const xs::test::TempDir work("xs_qwen4_mtp_test");
        const xs::test::GgufWriter file = xs::test::build_tiny_qwen4_gguf(work.path, 7);
        gguf_import::ImportOptions o;
        o.source = xs::test::write_tiny_qwen4_parts(file, (work.path / "tiny").string());
        o.output = work.path / "pack";
        gguf_import::import_gguf(o);
        const GenerateRequest a = greedy(kPrompt, 24);
        const GenerateRequest b = greedy({5, 77, 26, 3, 40, 265, 12, 8}, 20);
        for (const fs::path& dir : {work.path / "twin", work.path / "pack"}) {
            CAPTURE(dir.filename().string());
            const std::vector<int32_t> want_a = engine(dir, 0)->generate(a, {}).tokens;
            const std::vector<int32_t> want_b = engine(dir, 0)->generate(b, {}).tokens;
            REQUIRE(want_a.size() == 24);
            for (const int k : {1, 2, 3}) {
                CAPTURE(k);
                const auto spec = engine(dir, k);
                const GenerateResult got = spec->generate(a, {});
                CHECK(got.error == "");
                CHECK(got.tokens == want_a);
                CHECK(got.stats.spec_drafted > 0);
                MESSAGE(dir.filename().string(), " k ", k, ": ", got.stats.spec_accepted, " of ",
                        got.stats.spec_drafted, " drafts accepted");
                // The next turn extends the cached sequence: the head's cache goes on from it.
                GenerateRequest next = a;
                next.prompt.insert(next.prompt.end(), want_a.begin(), want_a.end());
                next.prompt.insert(next.prompt.end(), {4, 8, 15});
                CHECK(spec->generate(next, {}).tokens == engine(dir, 0)->generate(next, {}).tokens);
            }
            // Two requests in flight: their rounds verified as one step and their drafts as one run.
            const auto together = engine(dir, 2, 2);
            const auto ha = together->start(a, {});
            const auto hb = together->start(b, {});
            REQUIRE(ha.has_value());
            REQUIRE(hb.has_value());
            bool done_a = false, done_b = false;
            while (!done_a || !done_b) {
                if (!done_a) done_a = together->advance(*ha);
                if (!done_b) done_b = together->advance(*hb);
            }
            CHECK(together->finish(*ha).tokens == want_a);
            CHECK(together->finish(*hb).tokens == want_b);
        }
    }
}
