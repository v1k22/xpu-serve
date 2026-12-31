// Text-only Mobius-1-Flash (vllm-sr/mobius-1-flash): a Qwen3.5 decoder whose middle layers loop with a prefix
// bidirectional read and a fixed read-out over answer codes. Tiny checkpoint in the released layout: model_kind and
// load_decision_model, the three core question types with the checkpoint's calibrated temperatures, cpu-ref against
// the GPU, and the refusals a checkpoint or request gets by name.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "backend/device_test_support.h"
#include "decision_test_util.h"
#include "models/policy.h"

namespace {

using namespace xs;
using nlohmann::json;
namespace dev = xs::test::device;
namespace fs = std::filesystem;

// Bytes and the template's control tokens; the answer codes are single bytes.
xs::test::ByteTools mobius_tools() {
    return xs::test::ByteTools({{"<|im_start|>", true}, {"<|im_end|>", true}, {"<think>", true}, {"</think>", true}});
}

DecisionRequest ticket() {
    DecisionRequest r;
    r.state = "Customer message: I was charged twice for my order last week and nobody has replied.";
    r.questions = {xs::test::choice(
                       "team", "Which team should handle this?",
                       {{"billing", "Charges and refunds"}, {"shipping", "Delivery and tracking"}, {"other", nullptr}}),
                   xs::test::noul("urgent", "Is the customer angry?"),
                   xs::test::score("urgency", "How urgent is this?", {"can wait", "this week", "today"})};
    return r;
}
double max_diff(const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b) {
    REQUIRE(a.size() == b.size());
    double d = 0;
    for (size_t q = 0; q < a.size(); ++q) {
        REQUIRE(a[q].size() == b[q].size());
        for (size_t o = 0; o < a[q].size(); ++o)
            d = std::max(d, std::abs(a[q][o] - b[q][o]));
    }
    return d;
}

double sum_of(const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0);
}
// The logit gap between options b and a recovered from their probabilities and the question's temperature.
double logit_gap(double pa, double pb, double temperature) {
    REQUIRE((pa > 0 && pb > 0));
    return std::log(pb / pa) * temperature;
}

}  // namespace

TEST_SUITE("mobius model") {
    TEST_CASE("mobius: cross-backend answers and calibrated temperatures") {
        const xs::test::TempDir dir("xs_tiny_mobius");
        xs::test::write_tiny_mobius(dir.path, 7);
        CHECK(xs::model_kind(dir.path) == xs::ModelKind::Decision);
        const auto model = xs::load_decision_model(dir.path);
        CHECK(model->spec().arch == "mobius");
        CHECK_FALSE(model->spec().chat_template);
        REQUIRE(!model->programs().empty());
        const auto session = xs::make_backend("cpu-ref")->compile(model->programs(), model->weights(),
                                                                  xs::SessionOptions{.precision = xs::DType::F32});
        const xs::test::ByteTools tools = mobius_tools();
        const DecisionLimits whole{4096, 4096};
        const auto ask = [&](const DecisionRequest& r) {
            session->reset();
            return xs::test::decide(*model, *session, r, whole, nullptr, nullptr, &tools);
        };

        const auto p = ask(ticket());
        REQUIRE(p.size() == 3);
        CHECK(p[0].size() == 3);
        CHECK(p[1].size() == 2);
        CHECK(p[2].size() == 3);
        for (const auto& question : p)
            CHECK(sum_of(question) == doctest::Approx(1.0));
        double widest = 0;
        for (const auto& question : p)
            widest = std::max(widest, *std::max_element(question.begin(), question.end()) -
                                          *std::min_element(question.begin(), question.end()));
        CHECK(widest > 0.02);  // the weights make answers depend on the prompt

        // Noul lists false then true in the prompt, opposite DecisionQuestion order, and uses the noul temperature;
        // the same prompt as a two-option choice uses the choice "2" temperature.
        DecisionRequest noul_request = ticket(), as_choice = ticket();
        noul_request.questions = {xs::test::noul("q", "Is it urgent?")};
        as_choice.questions = {
            xs::test::choice("q", "Is it urgent?", {{"No / false", nullptr}, {"Yes / true", nullptr}})};
        REQUIRE(model->start(noul_request, tools, whole)->sequences() ==
                model->start(as_choice, tools, whole)->sequences());
        const auto pn = ask(noul_request), pc = ask(as_choice);
        REQUIRE(pn[0].size() == 2);
        REQUIRE(pc[0].size() == 2);
        CHECK(std::abs(logit_gap(pn[0][1], pn[0][0], 0.9689) - logit_gap(pc[0][0], pc[0][1], 0.9999)) < 1e-3);

        // A score's levels read as a three-option choice's options; score temperature 1.0, choice "3-4" 1.0802.
        DecisionRequest score_request = ticket(), level_choice = ticket();
        score_request.questions = {xs::test::score("q", "How angry?", {"calm", "annoyed", "furious"})};
        level_choice.questions = {
            xs::test::choice("q", "How angry?", {{"calm", nullptr}, {"annoyed", nullptr}, {"furious", nullptr}})};
        REQUIRE(model->start(score_request, tools, whole)->sequences() ==
                model->start(level_choice, tools, whole)->sequences());
        const auto ps = ask(score_request), pl = ask(level_choice);
        REQUIRE(ps[0].size() == 3);
        REQUIRE(pl[0].size() == 3);
        for (size_t i = 1; i < 3; ++i)
            CHECK(std::abs(logit_gap(ps[0][0], ps[0][i], 1.0) - logit_gap(pl[0][0], pl[0][i], 1.0802)) < 1e-3);

        if (!dev::enabled()) return;
        const auto gpu = dev::backend().compile(model->programs(), model->weights(), dev::options());
        gpu->reset();
        const auto pg = xs::test::decide(*model, *gpu, ticket(), whole, nullptr, nullptr, &tools);
        CHECK(max_diff(p, pg) < (dev::is_f16() ? 3e-2 : 3e-4));
    }

    TEST_CASE("mobius: unsupported checkpoint settings and request limits are refused by name") {
        const json good = xs::test::tiny_mobius_decision();
        const auto load_error = [](const fs::path& dir) {
            try {
                xs::load_decision_model(dir);
            } catch (const xs::Error& e) {
                return std::string(e.what());
            }
            return std::string("loaded");
        };
        const auto refuses = [&](const char* what, auto&& edit, const char* word) {
            const xs::test::TempDir dir("xs_tiny_mobius_refused");
            json bad = good;
            edit(bad);
            xs::test::write_tiny_mobius(dir.path, 5, bad);
            const std::string error = load_error(dir.path);
            CAPTURE(what);
            CAPTURE(error);
            CHECK(error != "loaded");
            CHECK(error.find(word) != std::string::npos);
        };
        refuses("layout", [](json& j) { j["layout"] = "mobius-qwen/2"; }, "layout");
        refuses("mode", [](json& j) { j["mode"] = "causal"; }, "mode");
        refuses("overlapping recurrence", [](json& j) { j["recurrence"]["blocks"].push_back({2, 4}); }, "block");
        refuses("step", [](json& j) { j["recurrence"]["steps"][0] = 1; }, "steps");
        refuses("temperature", [](json& j) { j["temperature"]["score"] = 0; }, "temperature");
        refuses("question_list", [](json& j) { j["question_list"]["beyond"] = "split"; }, "question_list");

        const xs::test::TempDir dir("xs_tiny_mobius_limits");
        xs::test::write_tiny_mobius(dir.path, 6);
        const auto model = xs::load_decision_model(dir.path);
        const xs::test::ByteTools tools = mobius_tools();
        const auto refusal = [&](const DecisionRequest& r, DecisionLimits limits) {
            try {
                model->start(r, tools, limits);
            } catch (const xs::DecisionRefused& e) {
                return std::pair<std::string, std::string>{e.code(), e.what()};
            }
            return std::pair<std::string, std::string>{"accepted", ""};
        };
        DecisionRequest long_one = ticket();
        long_one.questions.resize(1);
        const auto too_long = refusal(long_one, {40, 40});
        CHECK(too_long.first == "max_tokens_exceeded");
        CHECK(too_long.second.find("longest question") != std::string::npos);

        DecisionRequest many = ticket();
        many.questions = {xs::test::choice("pick", "Which one?", {})};
        for (size_t i = 0; i <= good.at("codes").size(); ++i)
            many.questions[0].options.push_back({"option " + std::to_string(i), Json(nullptr)});
        const auto over_codes = refusal(many, {4096, 4096});
        CHECK(over_codes.first == "unsupported_question");
        CHECK(over_codes.second.find("option") != std::string::npos);
    }
}
