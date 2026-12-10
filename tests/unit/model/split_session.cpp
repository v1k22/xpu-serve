// A model's layers split across devices (backend/split) give what the model gives on one device: on cpu-ref, with
// two or three cpu-ref sessions as the devices, every output of every program bit for bit, step after step (prefill
// chunks, decode, a drafter's runs, verifies cut back, snapshots restored, a prefix copied to another sequence, steps
// of several sequences' segments, a reset), and an engine over it the same tokens, speculating and batching. Over a
// Qwen3.5 hybrid (conv, recurrent and KV state) with its MTP head or a block drafter, and Gemma 4 (per-layer inputs
// read by every layer, KV-shared layers, an assistant that reads the target's KV).
// On GPUs (XS_SPLIT_MODEL_DIR, a language model; XS_SPLIT_DEVICES, e.g. GPU.0,GPU.1; XS_SPLIT_LAYERS, the first
// layers of the devices after the first, else chosen; XS_DEVICE_TEST_DEVICE, the one device to hold it against;
// XS_DEVICE_TEST_PRECISION): a prompt's prefill and greedy decode steps on the one device and split, their logits
// and tokens compared, and the time of each.
#include <doctest/doctest.h>

#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "backend/cpu_ref/cpu_backend.h"
#include "backend/device_test_support.h"
#include "backend/split/regions.h"
#include "backend/split/split.h"
#include "convert/import_test_util.h"
#include "convert/tiny_gemma4_gguf.h"
#include "convert/tiny_gguf.h"
#include "convert/tiny_inkling2_gguf.h"
#include "engine/engine.h"
#include "engine/spec/drafter.h"
#include "io/host_weights.h"
#include "models/model.h"
#include "tiny_checkpoints.h"
#include "tokenizer/tokenizer.h"
#include "util/timer.h"

using namespace xs;
namespace fs = std::filesystem;

namespace {

split::Plan plan_of(std::vector<int64_t> first, int64_t layers, size_t head) {
    split::Plan p;
    p.devices.assign(first.size(), "CPU");
    p.first_layer = std::move(first);
    p.layers = layers;
    p.head = head;
    return p;
}

// Equal outputs: bit for bit at `tolerance` 0, else floats within it of the largest value (the largest gap kept in
// `worst`) and integers equal.
void check_same(const TensorMap& a, const TensorMap& b, double tolerance = 0, double* worst = nullptr) {
    CHECK(a.size() == b.size());
    for (const auto& [name, t] : a) {
        CAPTURE(name);
        REQUIRE(b.count(name) == 1);
        const HostTensor& u = b.at(name);
        REQUIRE(t.dtype() == u.dtype());
        REQUIRE(t.shape() == u.shape());
        if (tolerance == 0 || t.dtype() != DType::F32) {
            CHECK(std::memcmp(t.raw(), u.raw(), t.nbytes()) == 0);
            continue;
        }
        double gap = 0, scale = 0;
        for (int64_t i = 0; i < t.numel(); ++i) {
            gap = std::max(gap, static_cast<double>(std::fabs(t.data<float>()[i] - u.data<float>()[i])));
            scale = std::max(scale, static_cast<double>(std::fabs(t.data<float>()[i])));
        }
        CHECK(gap <= tolerance * scale);
        if (worst != nullptr && scale > 0) *worst = std::max(*worst, gap / scale);
    }
}

// The programs a speculating, batching engine compiles (spec::Program order, then the batch graph).
std::vector<const graph::Graph*> programs_of(const Model& model) {
    const Speculation& spec = *model.speculation();
    std::vector<const graph::Graph*> p{&model.graph(), &spec.prefill_graph(), &spec.verify_graph(),
                                       &spec.draft_graph()};
    p.push_back(spec.batch_draft_graph() != nullptr ? spec.batch_draft_graph() : &spec.draft_graph());
    p.push_back(model.batch_graph());
    return p;
}
constexpr size_t kBatch = 5;

SessionOptions options(SessionOptions o = {}) {
    if (o.device.empty()) o.precision = DType::F32;
    o.max_context = 256;
    o.rewind_tokens = 4;
    o.sequences = 2;
    return o;
}

// One session on one device and the split one, driven alike, every output compared.
struct Twins {
    std::unique_ptr<Session> one, split;
    double tolerance = 0;  // check_same's
    double worst = 0;
    TensorMap last;  // the outputs of the last run

    void run(size_t program, const TensorMap& in, std::span<const std::string> only = {}) {
        TensorMap a, b;
        one->run(program, in, a, only);
        split->run(program, in, b, only);
        check_same(a, b, tolerance, &worst);
        CHECK(one->num_cached(program) == split->num_cached(program));
        last = std::move(a);
    }
    void segments(size_t program, std::span<const Segment> segs, const TensorMap& in) {
        TensorMap a, b;
        one->run_segments(program, segs, in, a, {});
        split->run_segments(program, segs, in, b, {});
        check_same(a, b, tolerance, &worst);
        CHECK(one->current_sequence() == split->current_sequence());
        last = std::move(a);
    }
    void use(int64_t s) {
        one->use(s);
        split->use(s);
    }
    void truncate(size_t program, int64_t n) {
        one->truncate(program, n);
        split->truncate(program, n);
        CHECK(one->num_cached(program) == split->num_cached(program));
    }
};

// The model's programs on one session and split by `plan`, through every kind of step and state operation: on
// cpu-ref bit for bit; on GPUs (`device`: the one device, the plan's its own) within `tolerance`.
void check_split(const Model& model, const split::Plan& plan, Backend& backend, SessionOptions device = {},
                 double tolerance = 0) {
    CAPTURE(plan.describe());
    const std::vector<const graph::Graph*> programs = programs_of(model);
    SessionOptions spread = options(device);
    spread.device.clear();
    Twins t{backend.compile(programs, model.weights(), options(device)),
            split::compile(backend, programs, model.weights(), spread, plan), tolerance};
    const Speculation& spec = *model.speculation();
    const auto inputs = [&](std::vector<int32_t> tokens, int64_t pos, bool with_rows = false, int64_t seq = 0) {
        TensorMap in;
        model.prepare_inputs(tokens, pos, {}, in);
        if (with_rows && spec.chain() != nullptr) {
            const int64_t ring = spec.chain()->draft_ring(), data = ring - 2;
            std::vector<int32_t> at(tokens.size());
            for (size_t i = 0; i < tokens.size(); ++i) {
                at[i] = static_cast<int32_t>(seq * ring + ((pos + static_cast<int64_t>(i)) % data));
            }
            spec.chain()->prepare_target_rows(at, in);
        }
        return in;
    };
    const std::vector<int32_t> prompt{5, 17, 26, 3, 40, 9, 12, 33, 2};
    // Prefill in two chunks, then one asked only for its argmax.
    t.run(spec::kPrefill, inputs({prompt.begin(), prompt.begin() + 5}, 0, true));
    t.run(spec::kPrefill, inputs({prompt.begin() + 5, prompt.end() - 1}, 5, true));
    const std::string argmax[] = {"argmax"};
    t.run(spec::kPrefill, inputs({prompt.back()}, 8, true), argmax);
    CHECK(t.last.size() == 1);
    int64_t pos = 9;
    // The drafter's own program on what the target scattered (a chain drafter's), and drafters over both sessions.
    if (const ChainDrafting* chain = spec.chain()) {
        const int64_t ring = chain->draft_ring(), data = ring - 2;
        const int32_t slot = static_cast<int32_t>(pos % data);
        t.run(spec::kPrefill, inputs({7}, pos++, true));
        TensorMap in;
        const int32_t token[] = {11};
        const int32_t hidden_at[] = {slot};
        const int32_t next_at[] = {static_cast<int32_t>(data)};
        const RotaryPosition at[] = {
            {static_cast<int32_t>(pos - 1), static_cast<int32_t>(pos - 1), static_cast<int32_t>(pos - 1)}};
        chain->prepare_draft(token, hidden_at, next_at, at, {}, 0, in);
        t.run(spec::kDraft, in);
        t.truncate(spec::kDraft, 0);
    }
    // Verifies cut back to what a round keeps, and decode steps after them.
    for (const int keep : {1, 4, 2}) {
        t.run(spec::kVerify, inputs({8, 1, 22, 14}, pos, true));
        t.truncate(spec::kVerify, pos + keep);
        pos += keep;
        t.run(spec::kStep, inputs({static_cast<int32_t>(3 + keep)}, pos++));
    }
    // A snapshot, steps past it, the snapshot restored: the same step again gives what it gave.
    const StateSnapshot a = t.one->save_state(spec::kVerify), b = t.split->save_state(spec::kVerify);
    CHECK(a.tokens == pos);
    CHECK(b.tokens == pos);
    t.run(spec::kStep, inputs({19}, pos));
    const TensorMap after = t.last;
    t.run(spec::kStep, inputs({20}, pos + 1));
    t.one->restore_state(spec::kVerify, a);
    t.split->restore_state(spec::kVerify, b);
    CHECK(t.split->num_cached(spec::kVerify) == pos);
    t.run(spec::kStep, inputs({19}, pos));
    check_same(t.last, after);
    // The prefix copied to the other sequence with the snapshot: it goes on as the first did.
    t.use(1);
    t.one->copy_prefix(spec::kVerify, 0, pos);
    t.split->copy_prefix(spec::kVerify, 0, pos);
    t.one->restore_state(spec::kVerify, a);
    t.split->restore_state(spec::kVerify, b);
    t.run(spec::kStep, inputs({19}, pos));
    check_same(t.last, after);
    // Steps of both sequences' segments: decode, then a verify cut back on each.
    t.use(0);
    const int64_t at0 = t.one->num_cached(spec::kStep);
    t.use(1);
    const int64_t at1 = t.one->num_cached(spec::kStep);
    const auto rows = [&](std::vector<int32_t> x, int64_t px, int64_t sx, std::vector<int32_t> y, int64_t py,
                          int64_t sy, bool with_rows) {
        TensorMap in = inputs(std::move(x), px, with_rows, sx), more = inputs(std::move(y), py, with_rows, sy);
        for (auto& [name, v] : in)
            v = concat_rows(std::vector<HostTensor>{v, more.at(name)});
        return in;
    };
    const Segment decode[] = {{0, 1}, {1, 1}};
    t.segments(kBatch, decode, rows({4}, at0, 0, {6}, at1, 1, false));
    if (spec.verify_graph().segmented()) {
        const Segment verify[] = {{1, 3}, {0, 2}};
        t.segments(spec::kVerify, verify, rows({2, 9, 9}, at1 + 1, 1, {5, 5}, at0 + 1, 0, true));
        t.use(1);
        t.truncate(spec::kVerify, at1 + 2);
        t.use(0);
        t.truncate(spec::kVerify, at0 + 2);
    }
    t.run(spec::kStep, inputs({21}, at0 + 2));
    // A reset, and the prompt again.
    t.one->reset();
    t.split->reset();
    CHECK(t.split->num_cached(spec::kStep) == 0);
    t.run(spec::kPrefill, inputs(prompt, 0, true));
    if (tolerance > 0) MESSAGE(plan.describe(), ": the largest gap ", t.worst, " of the largest value");
}

// On cpu-ref, and with XS_DEVICE_TEST_DEVICE and XS_SPLIT_DEVICES (GPU.0,GPU.1) on those GPUs.
void check_split_both(const Model& model, split::Plan plan) {
    check_split(model, plan, *make_cpu_ref_backend());
    namespace dev = xs::test::device;
    const char* devices = std::getenv("XS_SPLIT_DEVICES");
    if (!dev::enabled() || devices == nullptr) return;
    const split::Request r = split::parse_request(devices, "", "");
    if (r.devices.size() != plan.devices.size()) return;
    plan.devices = r.devices;
    check_split(model, plan, dev::backend(), dev::options(), dev::is_f16() ? 2e-2 : 1e-5);
}

// A model without a drafter (its step and batch graphs) on one cpu-ref session and split by `plan`: prefill chunks,
// decode steps, the last step undone, a snapshot restored, two sequences' decode steps as segments.
void check_split_plain(const Model& model, const split::Plan& plan) {
    CAPTURE(plan.describe());
    const auto backend = make_cpu_ref_backend();
    const graph::Graph* programs[] = {&model.graph(), model.batch_graph()};
    Twins t{backend->compile(programs, model.weights(), options()),
            split::compile(*backend, programs, model.weights(), options(), plan)};
    const auto inputs = [&](std::vector<int32_t> tokens, int64_t pos) {
        TensorMap in;
        model.prepare_inputs(tokens, pos, {}, in);
        return in;
    };
    t.run(0, inputs({3, 17, 42, 99, 5}, 0));
    t.run(0, inputs({250, 7, 8}, 5));
    t.run(0, inputs({64}, 8));
    t.truncate(0, 8);  // the last step undone whole
    t.run(0, inputs({64}, 8));
    const StateSnapshot a = t.one->save_state(0), b = t.split->save_state(0);
    t.run(0, inputs({11}, 9));
    const TensorMap after = t.last;
    t.run(0, inputs({12}, 10));
    t.one->restore_state(0, a);
    t.split->restore_state(0, b);
    t.run(0, inputs({11}, 9));
    check_same(t.last, after);
    t.use(1);
    t.run(0, inputs({9, 31}, 0));
    TensorMap in = inputs({77}, 10), more = inputs({5}, 2);
    for (auto& [name, v] : in)
        v = concat_rows(std::vector<HostTensor>{v, more.at(name)});
    const Segment decode[] = {{0, 1}, {1, 1}};
    t.segments(1, decode, in);
}

LoadOptions speculating(fs::path drafter = {}) {
    LoadOptions o;
    o.vision = false;
    o.speculation = true;
    o.batch = true;
    o.sequences = 2;
    o.drafter = std::move(drafter);
    return o;
}

// An engine speculating `spec_k` drafts a round over two sequences whose decode steps run as one, on one cpu-ref
// session or split by `plan`.
std::unique_ptr<Engine> engine(const fs::path& dir, const LoadOptions& load, const std::optional<split::Plan>& plan,
                               int spec_k) {
    auto model = load_model(dir, load);
    const Speculation& spec = *model->speculation();
    std::vector<const graph::Graph*> programs{&model->graph(), &spec.prefill_graph(), &spec.verify_graph(),
                                              &spec.draft_graph()};
    EngineOptions eo;
    eo.max_context = 256;
    eo.prefill_chunk = 4;
    eo.spec_k = spec_k;
    eo.sequences = 2;
    eo.batch = spec.verify_graph().segmented();
    if (eo.batch && spec.chain() != nullptr && spec.batch_draft_graph() != nullptr) {
        programs.push_back(spec.batch_draft_graph());
        eo.batch_draft = true;
    }
    SessionOptions so = options();
    so.rewind_tokens = spec_k + 1;
    const auto backend = make_cpu_ref_backend();
    auto session = plan ? split::compile(*backend, programs, model->weights(), so, *plan)
                        : backend->compile(programs, model->weights(), so);
    return std::make_unique<Engine>(std::move(model), std::move(session), EncoderSessions{}, eo);
}

GenerateRequest greedy(std::vector<int32_t> prompt, int max_new, int64_t snapshot_at = 0) {
    GenerateRequest r;
    r.prompt = std::move(prompt);
    r.max_new_tokens = max_new;
    r.sampling.temperature = 0.0f;
    r.snapshot_at = snapshot_at;
    return r;
}

// Two requests in flight, then a third that shares the first's prompt up to its snapshot: their tokens and rounds.
std::vector<GenerateResult> generate(Engine& e) {
    const GenerateRequest a = greedy({5, 17, 26, 3, 40, 9, 12, 33, 2, 8}, 12, 6), b = greedy({12, 8, 30}, 9);
    std::vector<Engine::Handle> h{*e.start(a, {}), *e.start(b, {})};
    std::vector<GenerateResult> out(2);
    std::vector<bool> done(2, false);
    while (!done[0] || !done[1]) {
        std::vector<Engine::Handle> step;
        std::vector<size_t> at;
        for (size_t i = 0; i < 2; ++i) {
            if (done[i]) continue;
            if (!e.decoding(h[i])) {
                if (e.advance(h[i])) {
                    out[i] = e.finish(h[i]);
                    done[i] = true;
                }
                continue;
            }
            step.push_back(h[i]);
            at.push_back(i);
        }
        const std::vector<bool> finished = e.advance_decoding(step);
        for (size_t j = 0; j < at.size(); ++j) {
            if (!finished[j]) continue;
            out[at[j]] = e.finish(h[at[j]]);
            done[at[j]] = true;
        }
    }
    out.push_back(e.generate(greedy({5, 17, 26, 3, 40, 9, 1, 2, 3}, 8), {}));
    return out;
}

void check_engine(const fs::path& dir, const LoadOptions& load, const split::Plan& plan, int spec_k) {
    CAPTURE(plan.describe());
    const std::vector<GenerateResult> want = generate(*engine(dir, load, std::nullopt, spec_k));
    const std::vector<GenerateResult> got = generate(*engine(dir, load, plan, spec_k));
    for (size_t i = 0; i < want.size(); ++i) {
        CAPTURE(i);
        CHECK(got[i].tokens == want[i].tokens);
        CHECK(got[i].stats.spec_rounds == want[i].stats.spec_rounds);
        CHECK(got[i].stats.spec_accepted == want[i].stats.spec_accepted);
        CHECK(got[i].stats.cached_tokens == want[i].stats.cached_tokens);
    }
    CHECK(want[2].stats.cached_tokens > 0);
}

// A prompt's prefill in chunks, then greedy decode steps: each step's last-row logits (`logits`; else each run gives
// its argmax alone, as the engine asks greedy steps) and the tokens, and the time of the prefill and of the decode
// steps.
struct Greedy {
    std::vector<std::vector<float>> logits;
    std::vector<int32_t> tokens;
    double prefill_ms = 0, decode_ms = 0;
};

Greedy run_greedy(Session& session, const Model& model, const std::vector<int32_t>& prompt, int64_t chunk, int steps,
                  bool logits) {
    Greedy g;
    int64_t pos = 0;
    TensorMap in, out;
    const std::vector<std::string> only{logits ? "logits" : "argmax"};
    Timer timer;
    while (pos < static_cast<int64_t>(prompt.size())) {
        const int64_t n = std::min<int64_t>(chunk, static_cast<int64_t>(prompt.size()) - pos);
        in.clear();
        out.clear();
        model.prepare_inputs(std::span(prompt).subspan(static_cast<size_t>(pos), static_cast<size_t>(n)), pos, {}, in);
        session.run(0, in, out, only);
        pos += n;
    }
    g.prefill_ms = timer.elapsed_ms();
    timer.reset();
    for (int s = 0;; ++s) {
        if (logits) {
            const HostTensor& l = out.at("logits");
            g.logits.emplace_back(l.data<float>(), l.data<float>() + l.numel());
            const auto best = std::max_element(g.logits.back().begin(), g.logits.back().end());
            g.tokens.push_back(static_cast<int32_t>(best - g.logits.back().begin()));
        } else {
            g.tokens.push_back(out.at("argmax").data<int32_t>()[0]);
        }
        if (s == steps) break;
        in.clear();
        out.clear();
        const int32_t token[] = {g.tokens.back()};
        model.prepare_inputs(token, pos++, {}, in);
        session.run(0, in, out, only);
    }
    g.decode_ms = timer.elapsed_ms();
    return g;
}

const char* env(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && *v != '\0' ? v : nullptr;
}

}  // namespace

TEST_SUITE("split") {
    TEST_CASE("Graph::part: a run's nodes fed what came before, values of weights alone computed again") {
        HostWeights weights;
        weights.add("w", HostTensor::from_vector(
                             DType::F32, {4, 4},
                             std::vector<float>{0.5f, -1, 2, 0, 1, 0.25f, -0.5f, 3, 0, 1, 1, -2, 0.75f, 0, -1, 1}));
        graph::Graph g;
        const graph::Value x = g.input("x", DType::F32, {graph::kT, 4});
        const graph::Value w = g.weight(weights, "w");
        const graph::Value w2 = g.scale(w, 2.0f);  // of weights alone
        const graph::Value a = g.matmul(x, w);
        g.output("y", g.add(g.matmul(g.silu(a), w2), x));
        g.allow_segments();
        g.validate();
        const std::vector<char> fixed = g.weight_only();
        CHECK(fixed[static_cast<size_t>(w2.node)]);
        CHECK_FALSE(fixed[static_cast<size_t>(a.node)]);
        CHECK_FALSE(fixed[static_cast<size_t>(x.node)]);
        // The matmul alone, handing `a` on; the nodes after it, fed `a`, x read again, w2 computed again.
        const int32_t first[] = {a.node};
        const graph::Graph head = g.part(first, {{graph::Graph::cut_input(a), a}});
        std::vector<int32_t> rest;
        for (int32_t i = a.node + 1; i < static_cast<int32_t>(g.nodes().size()); ++i)
            rest.push_back(i);
        const graph::Graph tail = g.part(rest, g.outputs());
        head.validate();
        tail.validate();
        CHECK(tail.segmented());
        std::vector<std::string> names;
        for (const graph::Value v : tail.inputs())
            names.push_back(std::get<graph::InputAttrs>(tail.node(v).attrs).name);
        CHECK(names == std::vector<std::string>{graph::Graph::cut_input(a), "x"});
        CHECK_THROWS_WITH(g.part(std::vector<int32_t>{w2.node}, {}), doctest::Contains("weights alone"));
        // The two parts give what the whole gives, bit for bit.
        const auto backend = make_cpu_ref_backend();
        TensorMap in, whole, cut, out;
        in["x"] = HostTensor::from_vector(DType::F32, {3, 4}, std::vector<float>{1, 2, 3, 4, -1, 0, 1, 2, 5, 4, 3, 2});
        backend->compile(g, weights, SessionOptions{})->run(in, whole);
        backend->compile(head, weights, SessionOptions{})->run(in, cut);
        in.insert(cut.begin(), cut.end());
        backend->compile(tail, weights, SessionOptions{})->run(in, out);
        check_same(whole, out);
    }

    TEST_CASE("which layer a label is") {
        CHECK(split::layer_of("layers.3") == 3);
        CHECK(split::layer_of("layers.12.self_attn.q_proj") == 12);
        CHECK(split::layer_of("layers.2.pass1") == 2);
        CHECK(split::layer_of("mtp.layers.0") == -1);
        CHECK(split::layer_of("assistant.layers.1") == -1);
        CHECK(split::layer_of("layers.x") == -1);
        CHECK(split::layer_of("layers.3x") == -1);
        CHECK(split::layer_of("head") == -1);
    }

    TEST_CASE("requests: --devices, --split, --split-layers") {
        const split::Request r = split::parse_request("GPU.0, GPU.1", "3,1", "");
        CHECK(r.devices == std::vector<std::string>{"GPU.0", "GPU.1"});
        CHECK(r.shares == std::vector<double>{3.0, 1.0});
        CHECK(split::parse_request("GPU.0,GPU.1,GPU.2", "", "10,20").layers == std::vector<int64_t>{10, 20});
        CHECK_THROWS_WITH(split::parse_request("GPU.0", "", ""), doctest::Contains("--device"));
        CHECK_THROWS_WITH(split::parse_request("GPU.0,GPU.0", "", ""), doctest::Contains("twice"));
        CHECK_THROWS_WITH(split::parse_request("GPU.0,GPU.1", "1", ""), doctest::Contains("1 shares"));
        CHECK_THROWS_WITH(split::parse_request("GPU.0,GPU.1", "1,-1", ""), doctest::Contains("positive"));
        CHECK_THROWS_WITH(split::parse_request("GPU.0,GPU.1", "", "0"), doctest::Contains("ascending"));
        CHECK_THROWS_WITH(split::parse_request("GPU.0,GPU.1,GPU.2", "", "20,10"), doctest::Contains("ascending"));
        CHECK_THROWS_WITH(split::parse_request("GPU.0,GPU.1", "1,1", "3"), doctest::Contains("not both"));
    }

    TEST_CASE("qwen3_5 with its MTP head: every program and state operation, split two and three ways") {
        const xs::test::TempDir work("xs_split_qwen");
        xs::test::build_tiny_gguf(work.path / "mtp", 11);  // twin/: a hybrid of linear and full attention, MTP head
        const auto model = load_model(work.path / "mtp" / "twin", speculating());
        const int64_t layers = split::count_layers(programs_of(*model));
        CHECK(layers == 4);
        for (const split::Plan& p : {plan_of({0, 2}, layers, 1), plan_of({0, 3}, layers, 0), plan_of({0, 1}, layers, 1),
                                     plan_of({0, 1, 3}, layers, 2)}) {
            check_split_both(*model, p);
        }
        // Stages: the layers' state on their devices; the MTP head, which reads the embedding and the output layer,
        // with the head.
        const std::vector<std::vector<split::Stage>> stages = split::place(programs_of(*model), plan_of({0, 2}, 4, 1));
        REQUIRE(stages[spec::kStep].size() == 2);
        CHECK(stages[spec::kStep][0].graph.conv_slots().size() == 2);
        CHECK(stages[spec::kStep][0].graph.kv_slots().empty());
        CHECK(stages[spec::kStep][1].graph.kv_slots().size() == 1);
        CHECK(stages[spec::kStep][0].hands.size() == 1);  // the residual stream alone
        REQUIRE(stages[spec::kDraft].size() == 1);
        CHECK(stages[spec::kDraft][0].device == 1);
        CHECK(stages[spec::kPrefill].back().mirrors.empty());  // MTP head sits with the target's hidden on plan.head
        const auto mtp_bills = split::bills(programs_of(*model), {}, model->weights(), options(),
                                            plan_of({0, 2}, 4, 1));
        const auto plain_bills = split::bills(std::vector<const graph::Graph*>{&model->graph()}, {}, model->weights(),
                                              options(), plan_of({0, 2}, 4, 1));
        const int64_t row_bytes = model->speculation()->chain()->draft_sequences() *
                                  model->speculation()->chain()->draft_ring() * model->info().hidden_size * 4;
        CHECK(mtp_bills[1].state >= plain_bills[1].state + row_bytes);
        // The engine: the same tokens, rounds and reused prefixes.
        check_engine(work.path / "mtp" / "twin", speculating(), plan_of({0, 2}, layers, 1), 3);
        check_engine(work.path / "mtp" / "twin", speculating(), plan_of({0, 1}, layers, 0), 2);
    }

    TEST_CASE("qwen3_5 with a block drafter: the context it reads handed from every device to the head's") {
        const xs::test::TempDir work("xs_split_block");
        xs::test::write_tiny_qwen(work.path / "target", xs::test::TinyQwen{}, 3);
        xs::test::TinyDrafter d;
        xs::test::write_tiny_drafter(work.path / "dspine", d, xs::test::TinyQwen{}, 11);
        const LoadOptions load = speculating(work.path / "dspine");
        check_engine(work.path / "target", load, plan_of({0, 2}, 4, 1), 3);
        check_engine(work.path / "target", load, plan_of({0, 3}, 4, 0), 3);
    }

    TEST_CASE("gemma4 with its assistant: per-layer inputs, KV-shared layers, the assistant on the target's KV") {
        const xs::test::TempDir work("xs_split_gemma4");
        fs::create_directories(work.path);
        xs::test::build_tiny_gemma4_gguf(work.path, 7);            // twin/: the target
        xs::test::build_tiny_gemma4_assistant_gguf(work.path, 9);  // twin-assistant/: its drafter
        const LoadOptions load = speculating(work.path / "twin-assistant");
        const auto model = load_model(work.path / "twin", load);
        const std::vector<const graph::Graph*> programs = programs_of(*model);
        const int64_t layers = split::count_layers(programs);
        REQUIRE(layers == 6);
        // Layers 4 and 5 read the KV caches of layers 2 and 3: those four stay on one device.
        for (const int64_t k : {3, 4, 5}) {
            CAPTURE(k);
            CHECK_THROWS_WITH(split::place(programs, plan_of({0, k}, layers, 1)), doctest::Contains("KV"));
        }
        for (const split::Plan& p : {plan_of({0, 2}, layers, 0), plan_of({0, 1}, layers, 1)})
            check_split_both(*model, p);
        // The assistant reads the KV of layers 2 and 3: it runs where they are, whatever the head's device.
        const std::vector<std::vector<split::Stage>> stages = split::place(programs, plan_of({0, 2}, layers, 0));
        REQUIRE(stages[spec::kDraft].size() == 1);
        CHECK(stages[spec::kDraft][0].device == 1);
        CHECK_FALSE(stages[spec::kPrefill].back().mirrors.empty());
        CHECK(stages[spec::kPrefill].back().mirrors[0].target_device == 1);
        CHECK(stages[spec::kDraft][0].mirrors.empty());
        // The per-layer inputs computed on the first device are handed on with the residual stream.
        CHECK(stages[spec::kStep][0].hands.size() == 2);
        check_engine(work.path / "twin", load, plan_of({0, 2}, layers, 0), 3);
    }

    TEST_CASE("looped layers: SenseNova Loop and Inkling 2, a loop's passes crossing the cut") {
        const xs::test::TempDir work("xs_split_loops");
        xs::test::TinyQwen loop;
        loop.layers = {"linear_attention", "linear_attention", "linear_attention", "full_attention",
                       "linear_attention", "linear_attention", "linear_attention", "full_attention"};
        loop.loop_start = 2;
        loop.loop_end = 6;
        loop.loop_count = 2;
        xs::test::write_tiny_qwen(work.path / "loop", loop, 7);
        LoadOptions batched;
        batched.batch = true;
        const auto sensenova = load_model(work.path / "loop", batched);
        // Layers 2 to 5 run twice: cut at 4, each pass crosses it, and the second pass comes back.
        const graph::Graph* step[] = {&sensenova->graph()};
        CHECK(split::place(step, plan_of({0, 4}, 8, 1))[0].size() == 4);
        for (const split::Plan& p : {plan_of({0, 4}, 8, 1), plan_of({0, 2, 6}, 8, 0)}) {
            check_split_plain(*sensenova, p);
        }
        fs::create_directories(work.path / "inkling");
        xs::test::tiny_inkling2_gguf(true).write(work.path / "inkling" / "tiny.gguf");
        xs::test::import_into(work.path / "inkling" / "tiny.gguf", work.path / "inkling" / "pack");
        const auto inkling = load_model(work.path / "inkling" / "pack", batched);
        const graph::Graph* programs[] = {&inkling->graph()};
        const int64_t layers = split::count_layers(programs);
        REQUIRE(layers >= 2);
        for (int64_t k = 1; k < layers; ++k)
            check_split_plain(*inkling, plan_of({0, k}, layers, 1));
    }

    TEST_CASE("plans: the cuts, the head and the encoders chosen; refusals by name") {
        const xs::test::TempDir work("xs_split_plan");
        fs::create_directories(work.path);
        xs::test::build_tiny_gemma4_gguf(work.path, 7);
        const auto model = load_model(work.path / "twin", speculating());
        const std::vector<const graph::Graph*> programs{&model->graph(), model->batch_graph()};
        SessionOptions o = options();
        const std::vector<DeviceInfo> devices{{"GPU.0", "a", uint64_t{1} << 30, false},
                                              {"GPU.1", "b", uint64_t{1} << 30, false}};
        // Automatic: the first layers a device may start at (1 or 2), the head tied to the embedding on the first.
        split::Plan p =
            split::plan(programs, {}, model->weights(), o, split::parse_request("GPU.0,GPU.1", "", ""), devices);
        CHECK(p.layers == 6);
        CHECK((p.first_layer == std::vector<int64_t>{0, 2} || p.first_layer == std::vector<int64_t>{0, 1}));
        CHECK(p.head == 0);
        CHECK_NOTHROW(split::place(programs, p));
        p = split::plan(programs, {}, model->weights(), o, split::parse_request("GPU.0,GPU.1", "", "2"), devices);
        CHECK(p.first_layer == std::vector<int64_t>{0, 2});
        CHECK_THROWS_WITH(
            split::plan(programs, {}, model->weights(), o, split::parse_request("GPU.0,GPU.1", "", "4"), devices),
            doctest::Contains("may start at layers 1-2"));
        CHECK_THROWS_WITH(
            split::plan(programs, {}, model->weights(), o, split::parse_request("GPU.0,GPU.1", "", "9"), devices),
            doctest::Contains("the model has 6"));
        CHECK_THROWS_WITH(
            split::plan(programs, {}, model->weights(), o, split::parse_request("GPU.0,GPU.7", "", ""), devices),
            doctest::Contains("no device GPU.7"));
        // Shares of the layers.
        const xs::test::TempDir qwen("xs_split_plan_qwen");
        xs::test::TinyQwen eight;
        eight.layers = {"linear_attention", "linear_attention", "linear_attention", "full_attention",
                        "linear_attention", "linear_attention", "linear_attention", "full_attention"};
        xs::test::write_tiny_qwen(qwen.path, eight, 3);
        const auto q = load_model(qwen.path, LoadOptions{});
        const graph::Graph* step[] = {&q->graph()};
        p = split::plan(step, {}, q->weights(), o, split::parse_request("GPU.0,GPU.1", "3,1", ""), devices);
        CHECK(p.first_layer == std::vector<int64_t>{0, 6});
        // Balanced: the layers' weights and state halved (an untied head would go after the last layer).
        p = split::plan(step, {}, q->weights(), o, split::parse_request("GPU.0,GPU.1", "", ""), devices);
        CHECK(p.first_layer == std::vector<int64_t>{0, 4});
        const std::vector<split::DeviceBill> bills = split::bills(step, {}, q->weights(), o, p);
        CHECK(bills[0].weights > 0);
        CHECK(bills[1].state > 0);
        // A device of more room takes more layers.
        const std::vector<DeviceInfo> uneven{{"GPU.0", "a", uint64_t{1} << 30, false},
                                             {"GPU.1", "b", (uint64_t{1} << 30) + 4 * (bills[0].total() / 4), false}};
        CHECK(
            split::plan(step, {}, q->weights(), o, split::parse_request("GPU.0,GPU.1", "", ""), uneven).first_layer[1] <
            4);
        CHECK_THROWS_WITH(
            split::plan(step, {}, q->weights(), o,
                        split::parse_request("GPU.0,GPU.1,GPU.2,GPU.3,GPU.4,GPU.5,GPU.6,GPU.7,GPU.8", "", ""), devices),
            doctest::Contains("fewer than the 9 devices"));
    }

    TEST_CASE("a language model split across GPUs against one GPU: logits, greedy tokens, time") {
        const char* dir = env("XS_SPLIT_MODEL_DIR");
        const char* devices = env("XS_SPLIT_DEVICES");
        if (dir == nullptr || devices == nullptr || !xs::test::device::enabled()) return;
        namespace dev = xs::test::device;
        const auto model = load_model(dir, LoadOptions{.vision = false});
        const auto tokenizer = tok::Tokenizer::load(dir);
        std::string text = "The history of the printing press begins in the fifteenth century, when";
        std::vector<int32_t> prompt = tokenizer->encode(text);
        const char* more = env("XS_SPLIT_PROMPT_TOKENS");
        const auto want = more != nullptr ? static_cast<size_t>(std::stoll(more)) : size_t{512};
        const std::string filler = " Then the presses spread from Mainz to the cities of Europe, and books grew cheap.";
        while (prompt.size() < want) {
            text += filler;
            prompt = tokenizer->encode(text);
        }
        prompt.resize(want);
        SessionOptions o = dev::options(4096);
        o.max_step_tokens = {256};
        const int steps = 64;
        // Logits compared over `steps` steps; the time of 4 x `steps` steps, each giving its argmax alone.
        Greedy one, two, one_timed, two_timed;
        const auto measure = [&](Session& session, Greedy& compared, Greedy& timed) {
            run_greedy(session, *model, prompt, 256, 4, true);  // the kernels' first runs
            session.reset();
            compared = run_greedy(session, *model, prompt, 256, steps, true);
            session.reset();
            timed = run_greedy(session, *model, prompt, 256, 4 * steps, false);
        };
        {
            const auto session = dev::backend().compile(model->graph(), model->weights(), o);
            measure(*session, one, one_timed);
        }
        o.device.clear();
        const graph::Graph* programs[] = {&model->graph()};
        const char* layers = env("XS_SPLIT_LAYERS");
        split::Plan plan =
            split::plan(programs, {}, model->weights(), o,
                        split::parse_request(devices, "", layers != nullptr ? layers : ""), dev::backend().devices());
        if (const char* head = env("XS_SPLIT_HEAD")) {  // first | last: the head's device, for measuring
            plan.head = std::string(head) == "last" ? plan.devices.size() - 1 : 0;
        }
        {
            const auto session = split::compile(dev::backend(), programs, model->weights(), o, plan);
            measure(*session, two, two_timed);
        }
        size_t same = 0;
        while (same < one.tokens.size() && one.tokens[same] == two.tokens[same])
            ++same;
        double gap = 0, scale = 0, first_gap = 0, first_scale = 0, cos_min = 1;
        for (size_t s = 0; s < std::min<size_t>(same + 1, one.logits.size()); ++s) {
            double dot = 0, na = 0, nb = 0, g = 0, sc = 0;
            for (size_t i = 0; i < one.logits[s].size(); ++i) {
                const double a = one.logits[s][i], b = two.logits[s][i];
                g = std::max(g, std::fabs(a - b));
                sc = std::max(sc, std::fabs(a));
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            if (s == 0) {
                first_gap = g;
                first_scale = sc;
            }
            gap = std::max(gap, g);
            scale = std::max(scale, sc);
            cos_min = std::min(cos_min, dot / std::sqrt(na * nb));
        }
        const double n = static_cast<double>(prompt.size()), timed = 4.0 * steps;
        MESSAGE(plan.describe(), " (", dtype_name(o.precision), "): greedy tokens equal for ", same, " of ",
                one.tokens.size(), "; logits after the prompt differ by at most ", first_gap, " (largest ", first_scale,
                "), over the steps alike ", gap, " (largest ", scale, "), cosine at least ", cos_min);
        MESSAGE("one device: prefill ", n / one_timed.prefill_ms * 1000.0, " tok/s, decode ",
                timed / one_timed.decode_ms * 1000.0, " tok/s; split: prefill ", n / two_timed.prefill_ms * 1000.0,
                " tok/s, decode ", timed / two_timed.decode_ms * 1000.0, " tok/s (",
                (two_timed.decode_ms - one_timed.decode_ms) / timed, " ms more a decode step, ",
                two_timed.prefill_ms - one_timed.prefill_ms, " ms more for the prompt)");
        CHECK(same == one.tokens.size());
        CHECK(two_timed.tokens == one_timed.tokens);
        CHECK(cos_min > (dev::is_f16() ? 0.995 : 0.9999));
    }

    TEST_CASE("a language model split across GPUs against one GPU: the engine's tokens, speculating with its drafter") {
        const char* dir = env("XS_SPLIT_ENGINE_DIR");
        const char* devices = env("XS_SPLIT_DEVICES");
        if (dir == nullptr || devices == nullptr || !xs::test::device::enabled()) return;
        namespace dev = xs::test::device;
        const auto tokenizer = tok::Tokenizer::load(dir);
        const std::vector<std::string> texts = {
            "Explain how a refrigerator keeps food cold.", "What were the main causes of the First World War?",
            "Write a Python function that returns the n-th Fibonacci number.", "Compare TCP and UDP briefly."};
        // Each prompt's greedy tokens and the decode time, on one GPU (`plan` empty) or split.
        const auto generate = [&](const std::optional<split::Plan>& plan, double& decode_ms, int& rounds) {
            auto model = load_model(dir, speculating());
            const Speculation& spec = *model->speculation();
            const graph::Graph* programs[] = {&model->graph(), &spec.prefill_graph(), &spec.verify_graph(),
                                              &spec.draft_graph()};
            SessionOptions o = dev::options(4096);
            o.rewind_tokens = 4;
            o.max_step_tokens = {0, 512, 4, 0};
            if (plan) o.device.clear();
            auto session = plan ? split::compile(dev::backend(), programs, model->weights(), o, *plan)
                                : dev::backend().compile(programs, model->weights(), o);
            EngineOptions eo;
            eo.max_context = 4096;
            eo.prefill_chunk = 512;
            eo.spec_k = 3;
            Engine engine(std::move(model), std::move(session), EncoderSessions{}, eo);
            std::vector<std::vector<int32_t>> out;
            decode_ms = 0;
            rounds = 0;
            for (int pass = 0; pass < 2; ++pass) {  // the first pass compiles the kernels
                out.clear();
                for (const std::string& t : texts) {
                    const GenerateResult r = engine.generate(greedy(tokenizer->encode(t), 128), {});
                    out.push_back(r.tokens);
                    if (pass == 1) {
                        decode_ms += r.stats.decode_ms;
                        rounds += r.stats.spec_rounds;
                    }
                }
            }
            return out;
        };
        double one_ms = 0, two_ms = 0;
        int one_rounds = 0, two_rounds = 0;
        const std::vector<std::vector<int32_t>> one = generate(std::nullopt, one_ms, one_rounds);
        split::Request request;  // the devices as given: one device twice is a split too, for a test
        for (size_t pos = 0; pos <= std::string_view(devices).size();) {
            const std::string_view rest = std::string_view(devices).substr(pos);
            const size_t comma = std::min(rest.find(','), rest.size());
            request.devices.emplace_back(rest.substr(0, comma));
            pos += comma + 1;
        }
        auto probe = load_model(dir, speculating());
        const Speculation& spec = *probe->speculation();
        const graph::Graph* programs[] = {&probe->graph(), &spec.prefill_graph(), &spec.verify_graph(),
                                          &spec.draft_graph()};
        SessionOptions o = dev::options(4096);
        o.device.clear();
        o.max_step_tokens = {0, 512, 4, 0};
        const split::Plan plan = split::plan(programs, {}, probe->weights(), o, request, dev::backend().devices());
        probe.reset();
        const std::vector<std::vector<int32_t>> two = generate(plan, two_ms, two_rounds);
        size_t tokens = 0;
        for (const auto& t : one)
            tokens += t.size();
        MESSAGE(plan.describe(), ": ", tokens, " greedy tokens speculating, the same split: ", one == two, "; decode ",
                tokens / one_ms * 1000.0, " tok/s on one device, ", tokens / two_ms * 1000.0, " split; rounds ",
                one_rounds, " and ", two_rounds);
        CHECK(one == two);
        CHECK(one_rounds == two_rounds);
    }
}
