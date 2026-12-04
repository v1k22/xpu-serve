#pragma once

// The pieces of CPython 3.10 that Qwen4's reference chat encoding (encoding_qwen4.py) and its reply parsers lean on,
// reproduced byte for byte where they reach the prompt or a parsed reply: json.loads, json.dumps(ensure_ascii=False),
// str() of a JSON value (the reference matches tool-call ids by str()), float repr, str.strip() with Unicode
// whitespace and truthiness.
//
// Integers json.loads reads beyond the 64-bit range keep their digits (Python's int has no limit): such a value is held
// as a binary value of subtype kBigIntSubtype whose bytes are its decimal digits; dumps() writes them back. nlohmann's
// own parser turns them into doubles.

#include <cstdint>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace xs::chat::qwen4::py {

using ordered_json = nlohmann::ordered_json;

inline constexpr std::uint64_t kBigIntSubtype = 0x51;  // 'Q'

// json.loads(s): the value, with Python's extensions (NaN, Infinity, -Infinity; integers of any size up to Python's
// 4300 digits; duplicate keys keep their first place and last value). Throws xs::Error where json.loads raises, and on
// a lone surrogate escape (\ud800), which Python keeps but no tokenizer can encode.
ordered_json loads(std::string_view s);

// json.dumps(v, ensure_ascii=False): ", " and ": " separators, keys in their order, floats as Python's repr,
// NaN / Infinity / -Infinity spelled as Python does. Invalid UTF-8 in a string comes out as U+FFFD.
std::string dumps(const ordered_json& v);

// The same value as compact, valid JSON ("," and ":"), for an API response. Non-finite numbers have no JSON spelling
// and throw; callers keep such values as text (has_non_finite).
std::string dumps_compact(const ordered_json& v);

// str(v) and repr(v) for a value json.loads could produce. Strings repr with Python's quoting and escapes; which
// characters beyond ASCII Python counts as unprintable (and escapes) is approximated by a short table.
std::string str(const ordered_json& v);
std::string repr(const ordered_json& v);

// repr(float): the shortest digits that read back to x; fixed notation for exponents -4..15, else 1e+16 style.
// "inf", "-inf", "nan" for the non-finite.
std::string float_repr(double x);

// bool(v).
bool truthy(const ordered_json& v);

// Whether v is an integer json.loads read beyond 64 bits (see above), or holds a NaN or an infinity anywhere.
bool is_big_int(const ordered_json& v);
bool has_non_finite(const ordered_json& v);

// An integer-valued double as Python's int(x): a 64-bit integer when it fits, else a big integer.
ordered_json int_of_double(double x);

// str.strip() / lstrip() / rstrip() with no argument: Python's whitespace (str.isspace), which includes U+0085, U+00A0,
// U+1680, U+2000..U+200A, U+2028, U+2029, U+202F, U+205F, U+3000 and \x1c..\x1f besides ASCII's.
std::string_view strip(std::string_view s);
std::string_view lstrip(std::string_view s);
std::string_view rstrip(std::string_view s);

}  // namespace xs::chat::qwen4::py
