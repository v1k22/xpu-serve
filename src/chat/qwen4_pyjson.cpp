#include "chat/qwen4_pyjson.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "util/error.h"

namespace xs::chat::qwen4::py {
namespace {

// ---- UTF-8 ------------------------------------------------------------------------------------------------------

constexpr char32_t kInvalid = 0xFFFFFFFF;

// The code point at s[i] and its length in bytes; kInvalid and 1 for a byte that does not start a valid sequence.
std::pair<char32_t, size_t> decode_at(std::string_view s, size_t i) {
    const auto b = [&](size_t k) { return static_cast<unsigned char>(s[i + k]); };
    const unsigned char c = b(0);
    if (c < 0x80) return {c, 1};
    size_t len = 0;
    char32_t cp = 0;
    if (c >= 0xC2 && c <= 0xDF) {
        len = 2;
        cp = c & 0x1F;
    } else if (c >= 0xE0 && c <= 0xEF) {
        len = 3;
        cp = c & 0x0F;
    } else if (c >= 0xF0 && c <= 0xF4) {
        len = 4;
        cp = c & 0x07;
    } else {
        return {kInvalid, 1};
    }
    if (i + len > s.size()) return {kInvalid, 1};
    for (size_t k = 1; k < len; ++k) {
        if ((b(k) & 0xC0) != 0x80) return {kInvalid, 1};
        cp = (cp << 6) | (b(k) & 0x3F);
    }
    // Overlong forms, surrogates and code points past U+10FFFF are not UTF-8.
    if ((len == 3 && cp < 0x800) || (len == 4 && (cp < 0x10000 || cp > 0x10FFFF)) || (cp >= 0xD800 && cp <= 0xDFFF)) {
        return {kInvalid, 1};
    }
    return {cp, len};
}

void append_utf8(std::string& out, char32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// str.isspace() in CPython 3.10.
bool is_space(char32_t c) {
    return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// Where the code point that ends at `end` starts, or npos when the bytes before `end` are not one valid code point.
size_t start_of_last(std::string_view s, size_t end) {
    for (size_t len = 1; len <= 4 && len <= end; ++len) {
        const size_t start = end - len;
        if ((static_cast<unsigned char>(s[start]) & 0xC0) == 0x80) continue;
        const auto [cp, n] = decode_at(s, start);
        return cp != kInvalid && n == len ? start : std::string_view::npos;
    }
    return std::string_view::npos;
}

// Python's str.isprintable() beyond ASCII, approximately: the format, separator, private-use and surrogate ranges and
// the C1 controls are unprintable; unassigned code points (also unprintable in Python) are not listed.
bool is_unprintable(char32_t c) {
    static constexpr std::pair<char32_t, char32_t> kRanges[] = {
        {0x80, 0xA0},        {0xAD, 0xAD},       {0x600, 0x605},     {0x61C, 0x61C},     {0x6DD, 0x6DD},
        {0x70F, 0x70F},      {0x8E2, 0x8E2},     {0x1680, 0x1680},   {0x180E, 0x180E},   {0x2000, 0x200F},
        {0x2028, 0x202F},    {0x205F, 0x2064},   {0x2066, 0x206F},   {0x3000, 0x3000},   {0xD800, 0xF8FF},
        {0xFEFF, 0xFEFF},    {0xFFF9, 0xFFFB},   {0xFFFE, 0xFFFF},   {0x110BD, 0x110BD}, {0x110CD, 0x110CD},
        {0x13430, 0x13438},  {0x1BCA0, 0x1BCA3}, {0x1D173, 0x1D17A}, {0xE0001, 0xE0001}, {0xE0020, 0xE007F},
        {0xF0000, 0x10FFFF},
    };
    for (const auto& [lo, hi] : kRanges) {
        if (c >= lo && c <= hi) return true;
    }
    return false;
}

void append_hex(std::string& out, const char* prefix, unsigned value, int digits) {
    char buf[16];
    std::snprintf(buf, sizeof buf, "%0*x", digits, value);
    out += prefix;
    out += buf;
}

// ---- json.loads ---------------------------------------------------------------------------------------------------

// Python's json.loads recurses once per nested array or object and stops near its recursion limit (1000).
constexpr int kMaxDepth = 990;
// Python 3.10.7+ refuses to read an int of more digits (sys.get_int_max_str_digits()).
constexpr size_t kMaxIntDigits = 4300;

bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

class Loader {
public:
    explicit Loader(std::string_view s) : s_(s) {}

    ordered_json document() {
        skip_whitespace();
        ordered_json v = value();
        skip_whitespace();
        if (i_ != s_.size()) error("extra data");
        return v;
    }

private:
    [[noreturn]] void error(const char* what) const { fail("not valid JSON: ", what, " at byte ", i_); }

    void skip_whitespace() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r'))
            ++i_;
    }

    bool rest_starts_with(std::string_view word) const { return s_.substr(i_).starts_with(word); }

    ordered_json value() {
        if (i_ >= s_.size()) error("expecting a value");
        switch (s_[i_]) {
            case '"':
                ++i_;
                return string();
            case '{':
                return object();
            case '[':
                return array();
            case 'n':
                if (rest_starts_with("null")) return i_ += 4, ordered_json(nullptr);
                break;
            case 't':
                if (rest_starts_with("true")) return i_ += 4, ordered_json(true);
                break;
            case 'f':
                if (rest_starts_with("false")) return i_ += 5, ordered_json(false);
                break;
            case 'N':
                if (rest_starts_with("NaN")) return i_ += 3, ordered_json(std::numeric_limits<double>::quiet_NaN());
                break;
            case 'I':
                if (rest_starts_with("Infinity")) return i_ += 8, ordered_json(std::numeric_limits<double>::infinity());
                break;
            case '-':
                if (rest_starts_with("-Infinity")) {
                    i_ += 9;
                    return ordered_json(-std::numeric_limits<double>::infinity());
                }
                break;
            default:
                break;
        }
        return number();
    }

    unsigned hex4() {
        if (i_ + 4 > s_.size()) error("invalid \\uXXXX escape");
        unsigned v = 0;
        for (size_t k = 0; k < 4; ++k) {
            const char c = s_[i_ + k];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<unsigned>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<unsigned>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<unsigned>(c - 'A' + 10);
            } else {
                error("invalid \\uXXXX escape");
            }
        }
        i_ += 4;
        return v;
    }

    // After the opening quote. Raw control characters are refused (json.loads' strict mode); other bytes are copied.
    std::string string() {
        std::string out;
        for (;;) {
            if (i_ >= s_.size()) error("unterminated string");
            const char c = s_[i_++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20) error("invalid control character in a string");
            if (c != '\\') {
                out += c;
                continue;
            }
            if (i_ >= s_.size()) error("unterminated string");
            switch (s_[i_++]) {
                case '"':
                    out += '"';
                    break;
                case '\\':
                    out += '\\';
                    break;
                case '/':
                    out += '/';
                    break;
                case 'b':
                    out += '\b';
                    break;
                case 'f':
                    out += '\f';
                    break;
                case 'n':
                    out += '\n';
                    break;
                case 'r':
                    out += '\r';
                    break;
                case 't':
                    out += '\t';
                    break;
                case 'u': {
                    char32_t cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF && rest_starts_with("\\u")) {
                        const size_t save = i_;
                        i_ += 2;
                        const unsigned low = hex4();
                        if (low >= 0xDC00 && low <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                        } else {
                            i_ = save;
                        }
                    }
                    if (cp >= 0xD800 && cp <= 0xDFFF) error("lone surrogate escape (not encodable as UTF-8)");
                    append_utf8(out, cp);
                    break;
                }
                default:
                    --i_;
                    error("invalid escape");
            }
        }
    }

    ordered_json object() {
        ++i_;
        if (++depth_ > kMaxDepth) error("nested too deeply");
        ordered_json obj = ordered_json::object();
        skip_whitespace();
        if (i_ < s_.size() && s_[i_] == '}') {
            ++i_;
            --depth_;
            return obj;
        }
        for (;;) {
            if (i_ >= s_.size() || s_[i_] != '"') error("expecting a property name in double quotes");
            ++i_;
            std::string key = string();
            skip_whitespace();
            if (i_ >= s_.size() || s_[i_] != ':') error("expecting ':'");
            ++i_;
            skip_whitespace();
            obj[key] = value();  // a repeated key keeps its first place and takes the last value, as a dict does
            skip_whitespace();
            if (i_ < s_.size() && s_[i_] == '}') {
                ++i_;
                --depth_;
                return obj;
            }
            if (i_ >= s_.size() || s_[i_] != ',') error("expecting ',' delimiter");
            ++i_;
            skip_whitespace();
        }
    }

    ordered_json array() {
        ++i_;
        if (++depth_ > kMaxDepth) error("nested too deeply");
        ordered_json arr = ordered_json::array();
        skip_whitespace();
        if (i_ < s_.size() && s_[i_] == ']') {
            ++i_;
            --depth_;
            return arr;
        }
        for (;;) {
            arr.push_back(value());
            skip_whitespace();
            if (i_ < s_.size() && s_[i_] == ']') {
                ++i_;
                --depth_;
                return arr;
            }
            if (i_ >= s_.size() || s_[i_] != ',') error("expecting ',' delimiter");
            ++i_;
            skip_whitespace();
        }
    }

    // CPython's _match_number_unicode: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?, a float when it has a fraction
    // or an exponent, else an int.
    ordered_json number() {
        const size_t start = i_;
        const size_t n = s_.size();
        if (i_ < n && s_[i_] == '-') {
            ++i_;
            if (i_ >= n) error("expecting a value");
        }
        if (i_ < n && s_[i_] >= '1' && s_[i_] <= '9') {
            while (i_ < n && is_digit(s_[i_]))
                ++i_;
        } else if (i_ < n && s_[i_] == '0') {
            ++i_;
        } else {
            i_ = start;
            error("expecting a value");
        }
        bool is_float = false;
        if (i_ + 1 < n && s_[i_] == '.' && is_digit(s_[i_ + 1])) {
            is_float = true;
            i_ += 2;
            while (i_ < n && is_digit(s_[i_]))
                ++i_;
        }
        if (i_ + 1 < n && (s_[i_] == 'e' || s_[i_] == 'E')) {
            const size_t e_start = i_++;
            if (i_ + 1 < n && (s_[i_] == '-' || s_[i_] == '+')) ++i_;
            while (i_ < n && is_digit(s_[i_]))
                ++i_;
            if (is_digit(s_[i_ - 1])) {
                is_float = true;
            } else {
                i_ = e_start;
            }
        }
        const std::string_view text = s_.substr(start, i_ - start);
        return is_float ? ordered_json(to_double(text)) : to_int(text);
    }

    // float(text): correctly rounded; out of range is an infinity or a zero, as in Python.
    static double to_double(std::string_view text) {
        double d = 0;
        const char* first = text.data();
        const char* last = first + text.size();
        if (auto r = std::from_chars(first, last, d); r.ec == std::errc{}) return d;
        long double ld = 0;
        if (auto r = std::from_chars(first, last, ld); r.ec == std::errc{}) return static_cast<double>(ld);
        // Beyond even long double: the decimal exponent of the first significant digit decides.
        const bool negative = text.starts_with('-');
        const size_t e = std::min(text.find_first_of("eE"), text.size());
        const std::string_view mantissa = text.substr(negative ? 1 : 0, e - (negative ? 1 : 0));
        long long exponent = 0;
        if (e < text.size()) {
            std::string_view exp_text = text.substr(e + 1);
            if (exp_text.starts_with('+')) exp_text.remove_prefix(1);
            if (std::from_chars(exp_text.data(), exp_text.data() + exp_text.size(), exponent).ec != std::errc{}) {
                exponent = exp_text.starts_with('-') ? std::numeric_limits<long long>::min() / 2
                                                     : std::numeric_limits<long long>::max() / 2;
            }
        }
        const size_t dot = std::min(mantissa.find('.'), mantissa.size());
        const size_t first_digit = std::min(mantissa.find_first_of("123456789"), mantissa.size());
        const long long magnitude = first_digit < dot ? static_cast<long long>(dot - first_digit) - 1
                                                      : -static_cast<long long>(first_digit - dot);
        const double big = magnitude + exponent >= 0 ? std::numeric_limits<double>::infinity() : 0.0;
        return negative ? -big : big;
    }

    // int(text): 64 bits when it fits, else its digits as a big integer.
    static ordered_json to_int(std::string_view text) {
        const bool negative = text.starts_with('-');
        if (text.size() - (negative ? 1 : 0) > kMaxIntDigits)
            fail("not valid JSON: an integer of more than 4300 digits");
        const char* first = text.data();
        const char* last = first + text.size();
        std::int64_t i = 0;
        if (std::from_chars(first, last, i).ec == std::errc{}) return ordered_json(i);
        std::uint64_t u = 0;
        if (!negative && std::from_chars(first, last, u).ec == std::errc{}) return ordered_json(u);
        return ordered_json::binary(std::vector<std::uint8_t>(text.begin(), text.end()), kBigIntSubtype);
    }

    std::string_view s_;
    size_t i_ = 0;
    int depth_ = 0;
};

// ---- json.dumps ---------------------------------------------------------------------------------------------------

// encode_basestring (ensure_ascii=False): \" \\ \b \f \n \r \t, other controls below 0x20 as \u00xx; the rest as is.
void append_json_string(std::string& out, std::string_view s) {
    out += '"';
    for (size_t i = 0; i < s.size();) {
        const auto [cp, len] = decode_at(s, i);
        i += len;
        switch (cp) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (cp == kInvalid) {
                    out += "\xEF\xBF\xBD";
                } else if (cp < 0x20) {
                    append_hex(out, "\\u", cp, 4);
                } else {
                    out.append(s.substr(i - len, len));
                }
        }
    }
    out += '"';
}

std::string big_int_digits(const ordered_json& v) {
    const auto& bytes = v.get_binary();
    return std::string(bytes.begin(), bytes.end());
}

void dump(std::string& out, const ordered_json& v, bool compact) {
    using t = ordered_json::value_t;
    switch (v.type()) {
        case t::null:
            out += "null";
            return;
        case t::boolean:
            out += v.get<bool>() ? "true" : "false";
            return;
        case t::number_integer:
            out += std::to_string(v.get<std::int64_t>());
            return;
        case t::number_unsigned:
            out += std::to_string(v.get<std::uint64_t>());
            return;
        case t::number_float: {
            const double d = v.get<double>();
            if (std::isfinite(d)) {
                out += float_repr(d);
            } else if (compact) {
                fail("a non-finite number has no JSON spelling");
            } else {
                out += std::isnan(d) ? "NaN" : d > 0 ? "Infinity" : "-Infinity";
            }
            return;
        }
        case t::string:
            append_json_string(out, v.get_ref<const std::string&>());
            return;
        case t::array: {
            out += '[';
            bool first = true;
            for (const ordered_json& e : v) {
                if (!first) out += compact ? "," : ", ";
                first = false;
                dump(out, e, compact);
            }
            out += ']';
            return;
        }
        case t::object: {
            out += '{';
            bool first = true;
            for (const auto& [key, e] : v.items()) {
                if (!first) out += compact ? "," : ", ";
                first = false;
                append_json_string(out, key);
                out += compact ? ":" : ": ";
                dump(out, e, compact);
            }
            out += '}';
            return;
        }
        case t::binary:
            if (is_big_int(v)) {
                out += big_int_digits(v);
                return;
            }
            break;
        case t::discarded:
            break;
    }
    fail("a value of type ", v.type_name(), " has no JSON spelling");
}

void append_repr_string(std::string& out, std::string_view s) {
    const bool single = s.find('\'') == std::string_view::npos || s.find('"') != std::string_view::npos;
    const char quote = single ? '\'' : '"';
    out += quote;
    for (size_t i = 0; i < s.size();) {
        auto [cp, len] = decode_at(s, i);
        i += len;
        if (cp == kInvalid) cp = 0xFFFD;
        if (cp == static_cast<char32_t>(quote) || cp == '\\') {
            out += '\\';
            out += static_cast<char>(cp);
        } else if (cp == '\t') {
            out += "\\t";
        } else if (cp == '\n') {
            out += "\\n";
        } else if (cp == '\r') {
            out += "\\r";
        } else if (cp < 0x20 || cp == 0x7F) {
            append_hex(out, "\\x", cp, 2);
        } else if (cp < 0x7F || !is_unprintable(cp)) {
            append_utf8(out, cp);
        } else if (cp <= 0xFF) {
            append_hex(out, "\\x", cp, 2);
        } else if (cp <= 0xFFFF) {
            append_hex(out, "\\u", cp, 4);
        } else {
            append_hex(out, "\\U", cp, 8);
        }
    }
    out += quote;
}

void append_repr(std::string& out, const ordered_json& v) {
    if (v.is_string()) {
        append_repr_string(out, v.get_ref<const std::string&>());
    } else if (v.is_array()) {
        out += '[';
        bool first = true;
        for (const ordered_json& e : v) {
            if (!first) out += ", ";
            first = false;
            append_repr(out, e);
        }
        out += ']';
    } else if (v.is_object()) {
        out += '{';
        bool first = true;
        for (const auto& [key, e] : v.items()) {
            if (!first) out += ", ";
            first = false;
            append_repr_string(out, key);
            out += ": ";
            append_repr(out, e);
        }
        out += '}';
    } else {
        out += str(v);
    }
}

}  // namespace

ordered_json loads(std::string_view s) {
    // json.loads refuses a leading byte order mark; its bytes are no JSON either way.
    return Loader(s).document();
}

std::string dumps(const ordered_json& v) {
    std::string out;
    dump(out, v, /*compact=*/false);
    return out;
}

std::string dumps_compact(const ordered_json& v) {
    std::string out;
    dump(out, v, /*compact=*/true);
    return out;
}

std::string float_repr(double x) {
    if (std::isnan(x)) return "nan";
    if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof buf, x, std::chars_format::scientific);
    std::string_view sci(buf, static_cast<size_t>(r.ptr - buf));  // [-]d[.ddd]e(+|-)dd
    std::string out;
    if (sci.starts_with('-')) {
        out += '-';
        sci.remove_prefix(1);
    }
    const size_t e = sci.find('e');
    std::string digits(sci.substr(0, e));
    digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
    int exponent = 0;
    const std::string_view exp_text = sci.substr(e + 1);
    std::from_chars(exp_text.data() + (exp_text.starts_with('+') ? 1 : 0), exp_text.data() + exp_text.size(), exponent);
    const int decpt = exponent + 1;  // digits[0] sits just left of the decimal point at decpt == 1
    const int n = static_cast<int>(digits.size());
    if (decpt <= -4 || decpt > 16) {
        out += digits[0];
        if (n > 1) {
            out += '.';
            out.append(digits, 1);
        }
        char tail[16];
        std::snprintf(tail, sizeof tail, "e%c%02d", exponent < 0 ? '-' : '+', exponent < 0 ? -exponent : exponent);
        out += tail;
    } else if (decpt <= 0) {
        out += "0.";
        out.append(static_cast<size_t>(-decpt), '0');
        out += digits;
    } else if (decpt >= n) {
        out += digits;
        out.append(static_cast<size_t>(decpt - n), '0');
        out += ".0";
    } else {
        out.append(digits, 0, static_cast<size_t>(decpt));
        out += '.';
        out.append(digits, static_cast<size_t>(decpt));
    }
    return out;
}

std::string str(const ordered_json& v) {
    using t = ordered_json::value_t;
    switch (v.type()) {
        case t::null:
            return "None";
        case t::boolean:
            return v.get<bool>() ? "True" : "False";
        case t::number_integer:
            return std::to_string(v.get<std::int64_t>());
        case t::number_unsigned:
            return std::to_string(v.get<std::uint64_t>());
        case t::number_float:
            return float_repr(v.get<double>());
        case t::string:
            return v.get<std::string>();
        case t::binary:
            if (is_big_int(v)) return big_int_digits(v);
            break;
        case t::array:
        case t::object:
            return repr(v);
        case t::discarded:
            break;
    }
    fail("a value of type ", v.type_name(), " has no Python spelling");
}

std::string repr(const ordered_json& v) {
    std::string out;
    append_repr(out, v);
    return out;
}

bool truthy(const ordered_json& v) {
    using t = ordered_json::value_t;
    switch (v.type()) {
        case t::null:
            return false;
        case t::boolean:
            return v.get<bool>();
        case t::number_integer:
            return v.get<std::int64_t>() != 0;
        case t::number_unsigned:
            return v.get<std::uint64_t>() != 0;
        case t::number_float:
            return v.get<double>() != 0.0;  // NaN is true, as in Python
        case t::string:
            return !v.get_ref<const std::string&>().empty();  // json::empty() is false for every scalar
        case t::array:
        case t::object:
            return !v.empty();
        case t::binary:
            return true;  // a big integer is never zero
        case t::discarded:
            break;
    }
    return false;
}

bool is_big_int(const ordered_json& v) {
    return v.is_binary() && v.get_binary().has_subtype() && v.get_binary().subtype() == kBigIntSubtype;
}

bool has_non_finite(const ordered_json& v) {
    if (v.is_number_float()) return !std::isfinite(v.get<double>());
    if (v.is_array() || v.is_object()) {
        for (const ordered_json& e : v) {
            if (has_non_finite(e)) return true;
        }
    }
    return false;
}

ordered_json int_of_double(double x) {
    XS_CHECK(std::isfinite(x) && x == std::trunc(x), "int_of_double needs an integral value");
    constexpr double kTwo63 = 9223372036854775808.0;
    if (x >= -kTwo63 && x < kTwo63) return ordered_json(static_cast<std::int64_t>(x));
    // |x| >= 2^63: x = mantissa * 2^shift with a 53-bit mantissa; multiply out in base 10^9.
    int exp2 = 0;
    const double m = std::frexp(std::fabs(x), &exp2);  // |x| = m * 2^exp2, 0.5 <= m < 1
    auto mantissa = static_cast<std::uint64_t>(std::ldexp(m, 53));
    int shift = exp2 - 53;
    std::vector<std::uint32_t> limbs;  // little-endian, base 1e9
    while (mantissa > 0) {
        limbs.push_back(static_cast<std::uint32_t>(mantissa % 1000000000u));
        mantissa /= 1000000000u;
    }
    for (; shift > 0; --shift) {
        std::uint32_t carry = 0;
        for (std::uint32_t& limb : limbs) {
            const std::uint64_t d = static_cast<std::uint64_t>(limb) * 2 + carry;
            limb = static_cast<std::uint32_t>(d % 1000000000u);
            carry = static_cast<std::uint32_t>(d / 1000000000u);
        }
        if (carry) limbs.push_back(carry);
    }
    std::string digits = x < 0 ? "-" : "";
    digits += std::to_string(limbs.back());
    for (size_t i = limbs.size() - 1; i-- > 0;) {
        char buf[16];
        std::snprintf(buf, sizeof buf, "%09u", limbs[i]);
        digits += buf;
    }
    return ordered_json::binary(std::vector<std::uint8_t>(digits.begin(), digits.end()), kBigIntSubtype);
}

std::string_view lstrip(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        const auto [cp, len] = decode_at(s, i);
        if (cp == kInvalid || !is_space(cp)) break;
        i += len;
    }
    return s.substr(i);
}

std::string_view rstrip(std::string_view s) {
    size_t end = s.size();
    while (end > 0) {
        const size_t start = start_of_last(s, end);
        if (start == std::string_view::npos || !is_space(decode_at(s, start).first)) break;
        end = start;
    }
    return s.substr(0, end);
}

std::string_view strip(std::string_view s) {
    return rstrip(lstrip(s));
}

}  // namespace xs::chat::qwen4::py
