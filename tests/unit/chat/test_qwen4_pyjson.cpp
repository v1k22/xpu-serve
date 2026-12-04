#include <doctest/doctest.h>

#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "chat/qwen4_pyjson.h"
#include "util/error.h"

namespace py = xs::chat::qwen4::py;
using nlohmann::ordered_json;

namespace {

ordered_json read_cases() {
    std::ifstream in(std::filesystem::path(XS_SOURCE_DIR) / "tests/fixtures/chat/qwen4_pyjson_cases.json",
                     std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "missing fixture: run tests/parity/chat/gen_qwen4_pyjson_cases.py");
    std::stringstream ss;
    ss << in.rdbuf();
    return py::loads(ss.str());
}

// float.hex() -> double
double from_hex(std::string s) {
    bool negative = false;
    if (s.starts_with('-')) {
        negative = true;
        s.erase(0, 1);
    }
    REQUIRE(s.starts_with("0x"));
    double d = 0;
    REQUIRE(std::from_chars(s.data() + 2, s.data() + s.size(), d, std::chars_format::hex).ec == std::errc{});
    return negative ? -d : d;
}

}  // namespace

TEST_SUITE("chat qwen4 python json") {
    TEST_CASE("float repr, json.loads, json.dumps, str() and strip() match CPython") {
        const ordered_json cases = read_cases();
        size_t n = 0;
        for (const ordered_json& f : cases["floats"]) {
            const double x = from_hex(f[0].get<std::string>());
            CAPTURE(f[1].get<std::string>());
            CHECK(py::float_repr(x) == f[1].get<std::string>());
            CHECK(py::dumps(ordered_json(x)) == f[2].get<std::string>());
            ++n;
        }
        for (const ordered_json& c : cases["loads"]) {
            const std::string text = c[0].get<std::string>();
            CAPTURE(text.substr(0, 60));
            std::string got;
            try {
                got = py::dumps(py::loads(text));
            } catch (const xs::Error& e) {
                got = "error";
            }
            if (c[1].is_null()) {
                CHECK(got == "error");
            } else if (c[1] == "LONE SURROGATE") {
                CHECK(got == "error");  // refused on purpose
            } else {
                CHECK(got == c[1].get<std::string>());
            }
            ++n;
        }
        for (const ordered_json& c : cases["str"]) {
            const ordered_json v = py::loads(c[0].get<std::string>());
            CAPTURE(c[1].get<std::string>());
            CHECK(py::str(v) == c[1].get<std::string>());
            ++n;
        }
        for (const ordered_json& c : cases["strip"]) {
            const std::string text = c[0].get<std::string>();
            CHECK(py::strip(text) == c[1].get<std::string>());
            CHECK(py::lstrip(text) == c[2].get<std::string>());
            CHECK(py::rstrip(text) == c[3].get<std::string>());
            ++n;
        }
        for (const ordered_json& c : cases["ints"]) {
            CHECK(py::str(py::int_of_double(from_hex(c[0].get<std::string>()))) == c[1].get<std::string>());
            ++n;
        }
        MESSAGE("qwen4 python json: ", n, " cases checked against CPython");
    }

    TEST_CASE("big integers survive a round trip; compact dumps are valid JSON") {
        const ordered_json v = py::loads(R"({"big": 123456789012345678901234567890, "f": 1e16, "s": "a\u0001"})");
        CHECK(py::is_big_int(v["big"]));
        CHECK(py::dumps(v) == R"({"big": 123456789012345678901234567890, "f": 1e+16, "s": "a\u0001"})");
        CHECK(py::dumps_compact(v) == R"({"big":123456789012345678901234567890,"f":1e+16,"s":"a\u0001"})");
        CHECK(ordered_json::parse(py::dumps_compact(v))["f"] == 1e16);
        CHECK_THROWS_AS(py::dumps_compact(py::loads("[NaN]")), xs::Error);
        CHECK(py::has_non_finite(py::loads(R"({"a": [1, -Infinity]})")));
        CHECK_FALSE(py::has_non_finite(py::loads(R"({"a": [1, 2.5]})")));
    }

    TEST_CASE("truthiness") {
        for (const char* t : {"null", "false", "0", "0.0", "-0.0", "\"\"", "[]", "{}"}) {
            CAPTURE(t);
            CHECK_FALSE(py::truthy(py::loads(t)));
        }
        for (const char* t :
             {"true", "1", "-1", "0.5", "NaN", "\" \"", "[0]", "{\"\": 0}", "123456789012345678901234567890"}) {
            CAPTURE(t);
            CHECK(py::truthy(py::loads(t)));
        }
    }

    TEST_CASE("invalid UTF-8 is never written out") {
        CHECK(py::dumps(ordered_json(std::string("a\xff"
                                                 "b"))) ==
              "\"a\xEF\xBF\xBD"
              "b\"");
        CHECK(py::rstrip(std::string("a \xff")) == "a \xff");
        CHECK(py::lstrip(std::string("\xc2 x")) == "\xc2 x");
    }
}
