// A session whose runs and resets fail (a device lost): the request ends with the run's error, not the reset's, and
// the engine serves the next request from scratch once the session works again.
#include <doctest/doctest.h>

#include <memory>
#include <vector>

#include "tiny_engine.h"

namespace xs {

namespace {

class FailingSession final : public Session {
public:
    explicit FailingSession(std::unique_ptr<Session> s) : s_(std::move(s)) {}
    bool failing = false;

    void run(size_t program, const TensorMap& inputs, TensorMap& outputs, std::span<const std::string> only) override {
        if (failing) fail("device lost in a run");
        s_->run(program, inputs, outputs, only);
    }
    void run_segments(size_t program, std::span<const Segment> segments, const TensorMap& inputs, TensorMap& outputs,
                      std::span<const std::string> only) override {
        if (failing) fail("device lost in a run");
        s_->run_segments(program, segments, inputs, outputs, only);
    }
    void fetch(std::span<const std::string> names, TensorMap& outputs) override { s_->fetch(names, outputs); }
    int64_t num_cached(size_t program) const override { return s_->num_cached(program); }
    void reset() override {
        if (failing) fail("device lost in a reset");
        s_->reset();
    }
    void use(int64_t sequence) override { s_->use(sequence); }
    int64_t current_sequence() const override { return s_->current_sequence(); }
    void truncate(size_t program, int64_t n) override { s_->truncate(program, n); }
    StateSnapshot save_state(size_t program) const override { return s_->save_state(program); }
    void restore_state(size_t program, const StateSnapshot& snapshot) override { s_->restore_state(program, snapshot); }
    void copy_prefix(size_t program, int64_t from, int64_t tokens) override { s_->copy_prefix(program, from, tokens); }

private:
    std::unique_ptr<Session> s_;
};

}  // namespace

TEST_CASE("a failed generation keeps its error when the session cannot reset either, and the next starts over") {
    static const auto backend = make_cpu_ref_backend();
    // Attention alone (no conv or recurrent state): a new turn keeps the cached prompt, its first run fails.
    auto model = std::make_unique<test::TinySpecModel>(false, false, false, /*sliding=*/true);
    SessionOptions options;
    options.precision = DType::F32;
    options.max_context = 256;
    auto failing = std::make_unique<FailingSession>(backend->compile(model->graph(), model->weights(), options));
    FailingSession* session = failing.get();
    EngineOptions engine_options;
    engine_options.max_context = options.max_context;
    engine_options.prefill_chunk = 4;
    Engine engine(std::move(model), std::move(failing), EncoderSessions{}, engine_options);
    const auto fresh = test::make_engine(0, 4, false, false, 1, false, 64, false, /*sliding=*/true);

    const GenerateRequest first = test::greedy({1, 2, 3, 4, 5, 6, 7}, 6);
    REQUIRE(engine.generate(first, {}).finish != FinishReason::Error);
    // The next turn fails in its first run and again in the reset after it.
    GenerateRequest next = first;
    next.prompt.insert(next.prompt.end(), {9, 10, 11});
    session->failing = true;
    const GenerateResult failed = engine.generate(next, {});
    CHECK(failed.finish == FinishReason::Error);
    CHECK(failed.error.find("device lost in a run") != std::string::npos);
    // Working again, the engine forgot the sequence's cache: the turn runs from scratch, as on a fresh engine.
    session->failing = false;
    const GenerateResult again = engine.generate(next, {});
    REQUIRE(again.finish != FinishReason::Error);
    CHECK(again.stats.cached_tokens == 0);
    CHECK(again.tokens == fresh->generate(next, {}).tokens);
}

}  // namespace xs
