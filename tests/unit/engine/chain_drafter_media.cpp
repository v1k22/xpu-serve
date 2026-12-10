// A chain drafter over a prompt with an image (spec::ChainDrafter, spec::Fed): each pair (row i, token i + 1) goes to
// the model at the target's rotary position of row i, its token with the row that replaced the token's embedding in
// the target, which the drafter keeps as its own copy until the pair runs; a round's chained drafts follow the last
// pair on every axis; a verify's kept rows bring their own positions; truncate keeps rows and positions together.
#include <doctest/doctest.h>

#include <vector>

#include "engine/spec/chain_drafter.h"
#include "graph/graph.h"

namespace xs {
namespace {

// One prepare_draft call as the model saw it.
struct Call {
    std::vector<int32_t> tokens;
    std::vector<int32_t> hidden_at;
    std::vector<int32_t> next_at;
    std::vector<RotaryPosition> positions;
    std::vector<float> embedded;  // per token: its row's first value, or -1 for its own embedding
    int depth = 0;
};

class RecordingChain final : public Speculation, public ChainDrafting {
public:
    explicit RecordingChain(int64_t ring = 10, int64_t sequences = 2, bool keeps_state = true)
        : ring_(ring), sequences_(sequences), keeps_state_(keeps_state) {}
    mutable std::vector<Call> calls;

    const graph::Graph& prefill_graph() const override { return graph_; }
    const graph::Graph& verify_graph() const override { return graph_; }
    const graph::Graph& draft_graph() const override { return graph_; }
    const ChainDrafting* chain() const override { return this; }
    std::string_view drafter_name() const override { return "recording"; }
    bool drafter_keeps_state() const override { return keeps_state_; }
    int64_t draft_ring() const override { return ring_; }
    int64_t draft_sequences() const override { return sequences_; }
    void prepare_draft(std::span<const int32_t> tokens, std::span<const int32_t> hidden_at,
                       std::span<const int32_t> next_at, std::span<const RotaryPosition> positions,
                       std::span<const float* const> embeddings, int depth, TensorMap&) const override {
        REQUIRE(hidden_at.size() == tokens.size());
        REQUIRE(!next_at.empty());
        REQUIRE((embeddings.empty() || embeddings.size() == tokens.size()));
        Call c{{tokens.begin(), tokens.end()},
               {hidden_at.begin(), hidden_at.end()},
               {next_at.begin(), next_at.end()},
               {positions.begin(), positions.end()},
               {},
               depth};
        for (size_t i = 0; i < tokens.size(); ++i) {
            c.embedded.push_back(embeddings.empty() || embeddings[i] == nullptr ? -1.0f : embeddings[i][0]);
        }
        calls.push_back(std::move(c));
    }

private:
    int64_t ring_ = 10;
    int64_t sequences_ = 2;
    bool keeps_state_ = true;
    graph::Graph graph_;
};

// The draft program: proposes 20, 21, 22, ... run after run, and counts the pairs it holds.
struct DraftSession final : Session {
    int64_t cached = 0;
    int32_t next = 20;
    void run(size_t program, const TensorMap&, TensorMap& outputs, std::span<const std::string>) override {
        REQUIRE(program == spec::kDraft);
        HostTensor logits(DType::F32, {1, 64});
        std::fill_n(logits.data<float>(), 64, 0.0f);
        logits.data<float>()[next++] = 1.0f;
        outputs["logits"] = std::move(logits);
    }
    int64_t num_cached(size_t) const override { return cached; }
    void reset() override { cached = 0; }
    void truncate(size_t, int64_t n) override { cached = n; }
    StateSnapshot save_state(size_t) const override { return {cached, {}}; }
    void restore_state(size_t, const StateSnapshot& s) override { cached = s.tokens; }
    void copy_prefix(size_t, int64_t, int64_t tokens) override { cached = tokens; }
    void use(int64_t) override {}
    int64_t current_sequence() const override { return 0; }
};

}  // namespace

TEST_CASE("a chain drafter over an image: each pair at its row's position, its token as the row the target read") {
    const RecordingChain chain(/*ring=*/10, /*sequences=*/2);
    DraftSession session;
    spec::ChainDrafter drafter(chain, session);
    CHECK(drafter.target_outputs().empty());
    // A prompt of text, an image of three soft tokens (50) on a 1 x 2 grid of merged rows, then text: the image takes
    // two positions where it holds three tokens, so the text after it is one position behind its cache index.
    const std::vector<int32_t> prompt{1, 50, 50, 50, 2, 3};
    const std::vector<RotaryPosition> at{{0, 0, 0}, {1, 1, 1}, {1, 1, 2}, {1, 2, 1}, {3, 3, 3}, {4, 4, 4}};
    std::vector<float> image{10.0f, 10.5f, 11.0f, 11.5f, 12.0f, 12.5f};
    const std::vector<const float*> rows{nullptr, &image[0], &image[2], &image[4], nullptr, nullptr};

    // The prompt in two chunks cut inside the image: the second chunk's first token completes the first's last pair.
    TensorMap target_in;
    drafter.target_inputs(0, 3, /*prefill=*/true, target_in);
    CHECK(target_in.at("hidden_at").span<int32_t>().size() == 3);
    CHECK(target_in.at("hidden_at").data<int32_t>()[0] == 0);
    CHECK(target_in.at("hidden_at").data<int32_t>()[2] == 2);
    drafter.add(TensorMap{}, 3, spec::Fed{0, std::span(prompt).first(3), std::span(at).first(3),
                                          std::span(rows).first(3), 2});
    drafter.flush();
    REQUIRE(chain.calls.size() == 1);
    CHECK(chain.calls[0].tokens == std::vector<int32_t>{50, 50});
    CHECK(chain.calls[0].hidden_at == std::vector<int32_t>{0, 1});
    CHECK(chain.calls[0].next_at == std::vector<int32_t>{-1});  // flush drops the chained hidden row
    CHECK(chain.calls[0].positions == std::vector<RotaryPosition>{{0, 0, 0}, {1, 1, 1}});
    CHECK(chain.calls[0].embedded == std::vector<float>{10.0f, 11.0f});
    drafter.target_inputs(3, 3, /*prefill=*/true, target_in);
    drafter.add(TensorMap{}, 3, spec::Fed{3, std::span(prompt).last(3), std::span(at).last(3),
                                          std::span(rows).last(3), 2});
    std::fill(image.begin(), image.end(), -7.0f);  // the target's rows are gone: the drafter holds its own copies
    drafter.flush();
    REQUIRE(chain.calls.size() == 2);
    CHECK(chain.calls[1].tokens == std::vector<int32_t>{50, 2, 3});
    CHECK(chain.calls[1].hidden_at == std::vector<int32_t>{2, 3, 4});
    CHECK(chain.calls[1].positions == std::vector<RotaryPosition>{{1, 1, 2}, {1, 2, 1}, {3, 3, 3}});
    CHECK(chain.calls[1].embedded == std::vector<float>{12.0f, -1.0f, -1.0f});
    session.cached = 5;
    session.next = 20;

    // A round after the prompt: the last pair with the pending token at the last row's position, then two chained
    // drafts ping-ponging slots 8 and 9, the model adding the depth on every axis.
    CHECK(drafter.propose(9, 3) == std::vector<int32_t>{20, 21, 22});
    REQUIRE(chain.calls.size() == 5);
    CHECK(chain.calls[2].tokens == std::vector<int32_t>{9});
    CHECK(chain.calls[2].hidden_at == std::vector<int32_t>{5});
    CHECK(chain.calls[2].next_at == std::vector<int32_t>{8});
    CHECK(chain.calls[2].positions == std::vector<RotaryPosition>{{4, 4, 4}});
    CHECK(chain.calls[2].depth == 0);
    for (int d = 1; d <= 2; ++d) {
        const Call& c = chain.calls[static_cast<size_t>(2 + d)];
        CHECK(c.tokens == std::vector<int32_t>{19 + d});
        CHECK(c.hidden_at == std::vector<int32_t>{8 + ((d - 1) & 1)});
        CHECK(c.next_at == std::vector<int32_t>{8 + (d & 1)});
        CHECK(c.positions == std::vector<RotaryPosition>{{4, 4, 4}});
        CHECK(c.depth == d);
    }
    CHECK(session.cached == 6);  // the chained pairs were cut back

    // The verify of the pending token and its drafts at the text positions after the prompt keeps two rows: the next
    // round's pairs are those rows at their own positions (wrapping around the 8-slot data ring).
    const std::vector<int32_t> fed{9, 20, 21, 22};
    const std::vector<RotaryPosition> text{{5, 5, 5}, {6, 6, 6}, {7, 7, 7}, {8, 8, 8}};
    drafter.target_inputs(6, 4, /*prefill=*/false, target_in);
    CHECK(std::vector<int32_t>(target_in.at("hidden_at").data<int32_t>(),
                               target_in.at("hidden_at").data<int32_t>() + 4) == std::vector<int32_t>{6, 7, 0, 1});
    drafter.add(TensorMap{}, 2, spec::Fed{6, fed, text, {}, 0});
    drafter.propose(30, 1);
    REQUIRE(chain.calls.size() == 6);
    CHECK(chain.calls[5].tokens == std::vector<int32_t>{20, 30});
    CHECK(chain.calls[5].hidden_at == std::vector<int32_t>{6, 7});
    CHECK(chain.calls[5].positions == std::vector<RotaryPosition>{{5, 5, 5}, {6, 6, 6}});
    CHECK(chain.calls[5].embedded == std::vector<float>{-1.0f, -1.0f});

    // Text alone (Drafter::add without positions), on sequence 1 (disjoint ring slice [10, 20)).
    spec::ChainDrafter seq1(chain, session, /*sequence=*/1);
    seq1.target_inputs(4, 3, /*prefill=*/true, target_in);
    CHECK(std::vector<int32_t>(target_in.at("hidden_at").data<int32_t>(),
                               target_in.at("hidden_at").data<int32_t>() + 3) == std::vector<int32_t>{14, 15, 16});
    seq1.add(TensorMap{}, 3, 4, std::vector<int32_t>{5, 6, 7});
    seq1.propose(8, 2);
    const Call& c_first = chain.calls[chain.calls.size() - 2];
    const Call& c_chain = chain.calls.back();
    CHECK(c_first.hidden_at == std::vector<int32_t>{14, 15, 16});
    CHECK(c_first.next_at == std::vector<int32_t>{18});
    CHECK(c_chain.hidden_at == std::vector<int32_t>{18});
    CHECK(c_chain.next_at == std::vector<int32_t>{19});
    CHECK(c_first.positions == std::vector<RotaryPosition>{{4, 4, 4}, {5, 5, 5}, {6, 6, 6}});
    CHECK(c_first.embedded == std::vector<float>{-1.0f, -1.0f, -1.0f});
}

TEST_CASE("chain drafter ring: auto-flush before overflow, truncate/rewind, batched next_at, stateless prefill") {
    // Ring of 6 rows -> 4 target slots (0..3) + 2 draft slots (4, 5).
    const RecordingChain chain(/*ring=*/6, /*sequences=*/1);
    DraftSession session;
    spec::ChainDrafter drafter(chain, session);
    TensorMap in;

    // Repeated 1-token target runs without propose (e.g. ks == 0): auto-flushes before the 5th row wraps over slot 0.
    for (int32_t p = 0; p < 6; ++p) {
        drafter.target_inputs(p, 1, /*prefill=*/false, in);
        CHECK(in.at("hidden_at").data<int32_t>()[0] == p % 4);
        drafter.add(TensorMap{}, 1, p, std::vector<int32_t>{10 + p});
    }
    REQUIRE(chain.calls.size() == 1);  // auto-flushed the first 3 complete pairs before position 4
    CHECK(chain.calls[0].hidden_at == std::vector<int32_t>{0, 1, 2});
    CHECK(chain.calls[0].next_at == std::vector<int32_t>{-1});

    // Truncate inside waiting rows keeps slots 3 and 4 intact and drops 5.
    drafter.truncate(5);
    TensorMap draft_in;
    CHECK(drafter.begin(99, draft_in, /*batched=*/true) == 2);
    REQUIRE(chain.calls.size() == 2);
    CHECK(chain.calls[1].hidden_at == std::vector<int32_t>{3, 0});
    CHECK(chain.calls[1].next_at == std::vector<int32_t>{-1, 4});

    // Stateless drafter (e.g. Gemma 4 assistant): prefill drops all rows but the last.
    const RecordingChain stateless(/*ring=*/6, /*sequences=*/1, /*keeps_state=*/false);
    spec::ChainDrafter assistant(stateless, session);
    assistant.target_inputs(0, 10, /*prefill=*/true, in);
    const auto* at = in.at("hidden_at").data<int32_t>();
    for (int i = 0; i < 9; ++i) CHECK(at[i] == -1);
    CHECK(at[9] == 9 % 4);
}

}  // namespace xs
