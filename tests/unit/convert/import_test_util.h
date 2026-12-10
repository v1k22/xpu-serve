#pragma once

// What the GGUF import tests share: importing a file, a model's logits, greedy tokens and drafts on cpu-ref, a weight's
// values, and the error a changed file gives.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "backend/cpu_ref/cpu_backend.h"
#include "convert/gguf/gguf_import.h"
#include "engine/spec/chain_drafter.h"
#include "io/gguf_test_util.h"
#include "model/step_logits.h"
#include "models/model.h"
#include "quant/quant.h"
#include "util/error.h"

namespace xs::test {

// `gguf` imported into `out`, with its MTP head from the file `mtp` when one is given.
inline gguf_import::ImportReport import_into(const std::filesystem::path& gguf, const std::filesystem::path& out,
                                             const std::filesystem::path& mtp = {}) {
    gguf_import::ImportOptions o;
    o.source = gguf;
    o.output = out;
    o.mtp = mtp;
    return gguf_import::import_gguf(o);
}

inline SessionOptions f32_session() {
    SessionOptions so;
    so.precision = DType::F32;
    return so;
}

// The logits of a prefill of `prompt` and of one decode step per token of `steps` after it, on cpu-ref.
inline std::vector<std::vector<float>> step_logits(const Model& model, const std::vector<int32_t>& prompt,
                                                   const std::vector<int32_t>& steps) {
    return step_logits(*make_cpu_ref_backend(), model, f32_session(), prompt, steps);
}

// `tokens` greedy tokens after `prompt`.
inline std::vector<int32_t> greedy(const Model& model, const std::vector<int32_t>& prompt, int tokens) {
    const auto backend = make_cpu_ref_backend();
    const auto session = backend->compile(model.graph(), model.weights(), f32_session());
    std::vector<int32_t> out, feed = prompt;
    int64_t pos = 0;
    for (int i = 0; i < tokens; ++i) {
        TensorMap inputs, outputs;
        model.prepare_inputs(feed, pos, {}, inputs);
        session->run(inputs, outputs);
        pos += static_cast<int64_t>(feed.size());
        const HostTensor& l = outputs.at("logits");
        const float* row = l.data<float>();
        const auto best = static_cast<int32_t>(std::max_element(row, row + l.numel()) - row);
        out.push_back(best);
        feed = {best};
    }
    return out;
}

// The MTP head's logits for three pairs (hidden row, next token), from its own program.
inline std::vector<float> draft_logits(const Model& model) {
    const Speculation* spec = model.speculation();
    REQUIRE(spec != nullptr);
    REQUIRE(spec->chain() != nullptr);
    const graph::BufferAttrs* buf = nullptr;
    for (const graph::Node& n : spec->draft_graph().nodes()) {
        if (n.kind == graph::OpKind::BufferGather) {
            buf = &std::get<graph::BufferAttrs>(n.attrs);
            break;
        }
    }
    REQUIRE(buf != nullptr);
    const int64_t width = numel(buf->shape) / buf->shape[0];
    graph::Graph seed;
    Dims x_shape = buf->shape;
    x_shape[0] = graph::kT;
    seed.output("written", seed.buffer_scatter(buf->label, buf->shape, seed.input("x", DType::F32, x_shape),
                                               seed.input("rows", DType::I32, {graph::kT})));
    const graph::Graph* programs[] = {&spec->draft_graph(), &seed};
    const auto session = make_cpu_ref_backend()->compile(programs, model.weights(), f32_session());
    std::vector<float> rows(static_cast<size_t>(3 * width));
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = std::sin(0.37f * static_cast<float>(i));
    Dims seeded_shape = buf->shape;
    seeded_shape[0] = 3;
    const std::vector<int32_t> slots{0, 1, 2};
    TensorMap inputs, outputs;
    inputs["x"] = HostTensor::from_vector(DType::F32, seeded_shape, std::move(rows));
    inputs["rows"] = HostTensor::from_vector(DType::I32, {3}, slots);
    session->run(1, inputs, outputs);
    inputs.clear();
    outputs.clear();
    const int32_t next_at[] = {-1};
    spec->chain()->prepare_draft(std::vector<int32_t>{5, 77, 266}, slots, next_at, consecutive_positions(4, 3), {}, 0,
                                 inputs);
    session->run(0, inputs, outputs);
    const HostTensor& l = outputs.at("logits");
    return {l.data<float>(), l.data<float>() + l.numel()};
}

// A model's drafter after a prefill of `prompt`: its logits for (the first greedy token, the prompt's last hidden row),
// and the three drafts it chains from them.
struct Drafts {
    std::vector<float> logits;
    std::vector<int32_t> tokens;
};
inline Drafts drafts(const Model& model, const std::vector<int32_t>& prompt) {
    const Speculation* spec = model.speculation();
    REQUIRE(spec != nullptr);
    REQUIRE(spec->chain() != nullptr);
    SessionOptions options = f32_session();
    options.rewind_tokens = 4;
    const graph::Graph* programs[] = {&model.graph(), &spec->prefill_graph(), &spec->verify_graph(),
                                      &spec->draft_graph()};
    const auto session = make_cpu_ref_backend()->compile(programs, model.weights(), options);
    spec::ChainDrafter drafter(*spec, *session);
    const auto n = static_cast<int64_t>(prompt.size());
    TensorMap inputs, outputs;
    model.prepare_inputs(prompt, 0, {}, inputs);
    drafter.target_inputs(0, n, /*prefill=*/true, inputs);
    session->run(spec::kPrefill, inputs, outputs);
    const HostTensor& l = outputs.at("logits");
    const auto first =
        static_cast<int32_t>(std::max_element(l.data<float>(), l.data<float>() + l.numel()) - l.data<float>());
    drafter.add(outputs, n, 0, prompt);
    inputs.clear();
    drafter.begin(first, inputs);
    session->run(spec::kDraft, inputs, outputs);
    Drafts out;
    out.logits.assign(outputs.at("logits").data<float>(),
                      outputs.at("logits").data<float>() + outputs.at("logits").numel());
    out.tokens.push_back(drafter.first(outputs, 0));
    for (int depth = 1; depth < 3; ++depth) {
        drafter.chained(depth, inputs);
        session->run(spec::kDraft, inputs, outputs);
        out.tokens.push_back(drafter.next(outputs, 0));
    }
    drafter.end();
    return out;
}

inline std::vector<float> values(const TensorView& v) {
    std::vector<float> out(static_cast<size_t>(v.numel()));
    quant::read_rows(v, 0, quant::matrix_rows(v.shape), out.data());
    return out;
}

// Every file of the pack in `dir`, by its path in it: its bytes. Hidden files (xpu-serve's cache stamps the imports it
// keeps) are left out.
inline std::map<std::string, std::string> pack_files(const std::filesystem::path& dir) {
    std::map<std::string, std::string> files;
    for (const auto& e : std::filesystem::recursive_directory_iterator(dir)) {
        if (!e.is_regular_file() || e.path().filename().string().starts_with(".")) continue;
        std::ifstream in(e.path(), std::ios::binary);
        files[e.path().lexically_relative(dir).generic_string()] = {std::istreambuf_iterator<char>(in),
                                                                     std::istreambuf_iterator<char>()};
    }
    return files;
}

// `error` names `text`; else it is shown.
inline bool has(const std::string& error, const std::string& text) {
    const bool found = error.find(text) != std::string::npos;
    if (!found) MESSAGE("the error is: '" << error << "'");
    return found;
}

// The GGUF `build(dir / "src")` writes, with `change` applied, imported into a fresh directory: the error it gives,
// or "" when it imports.
template <typename Build, typename Change>
std::string refusal(const std::filesystem::path& dir, Build build, Change change) {
    GgufWriter w = build(dir / "src");
    change(w);
    w.write(dir / "variant.gguf");
    std::filesystem::remove_all(dir / "variant");
    try {
        import_into(dir / "variant.gguf", dir / "variant");
    } catch (const Error& e) {
        return e.what();
    }
    return "";
}

}  // namespace xs::test
