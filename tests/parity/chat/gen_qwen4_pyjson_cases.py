"""Records what CPython does for the pieces the Qwen4 port reproduces (src/chat/qwen4_pyjson.h).

Usage: python -I tests/parity/chat/gen_qwen4_pyjson_cases.py
Writes tests/fixtures/chat/qwen4_pyjson_cases.json:
    {"floats": [[float.hex(x), repr(x), json.dumps(x)], ...],
     "loads": [[text, json.dumps(json.loads(text), ensure_ascii=False), null when json.loads raises, or
                "LONE SURROGATE" when the value holds one], ...],
     "str": [[json.dumps(value), str(value)], ...],
     "strip": [[text, text.strip(), text.lstrip(), text.rstrip()], ...],
     "ints": [[float.hex(x), str(int(x))], ...]}
"""

import json
import math
import random
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "tests/fixtures/chat/qwen4_pyjson_cases.json"


def floats(rng):
    xs = [0.0, -0.0, 1.0, -1.0, 0.1, 0.5, 1e15, 1e16, 9999999999999998.0, 1e17, 123456789012345678.0, 1e-4, 1e-5,
          0.00012345, 1.5e-7, 1e22, 1e100, 1.7976931348623157e308, 5e-324, 2.2250738585072014e-308, 3.141592653589793,
          2.0 ** 52, 2.0 ** 53, 2.0 ** 63, 2.0 ** 64, 1234.5, 100.0, 1e2, 12345678901234567.0, 0.3, 2 / 3]
    for _ in range(3000):
        bits = rng.getrandbits(64)
        x = struct.unpack("<d", struct.pack("<Q", bits))[0]
        if math.isfinite(x):
            xs.append(x)
    for _ in range(2000):
        xs.append(float(f"{rng.randint(1, 10 ** rng.randint(1, 17))}e{rng.randint(-30, 30)}"))
        xs.append(rng.uniform(-1e6, 1e6))
    return [[x.hex(), repr(x), json.dumps(x)] for x in xs]


LOADS = [
    "0", "-0", "1", "-1", "01", "1.", ".5", "1.5", "-1.5e3", "1E+2", "1e", "1e+", "1e-", "-", "--1", "+1", "1.0e400",
    "-1e400", "1e-400", "-1e-400", "123456789012345678901234567890", "-123456789012345678901234567890",
    "9223372036854775807", "9223372036854775808", "-9223372036854775808", "-9223372036854775809",
    "18446744073709551615", "18446744073709551616", "1" * 4300, "1" * 4301, "-" + "1" * 4300,
    "0." + "0" * 400 + "1", "1" + "0" * 400 + ".0", "0." + "0" * 5000 + "1e5", "1e99999999999999999999",
    "1e-99999999999999999999", "NaN", "-NaN", "nan", "Infinity", "-Infinity", "infinity", "true", "false", "null",
    "True", "None", "tru", "nul", '""', '"a"', '"\\u00e9"', '"\\u00E9"', '"\\ud83d\\ude00"', '"\\ud83d"',
    '"\\ude00"', '"\\ud83dx"', '"\\uzzzz"', '"\\u12"', '"\\x41"', '"\\/"', '"\\b\\f\\n\\r\\t"', '"a\tb"',
    '"a\nb"', '"\x7f"', '"\x1f"', '"unterminated', '"é日本🤖"', "[]", "[ ]", "[1,]", "[,1]", "[1 2]",
    "[1, [2, [3]]]", "{}", "{ }", '{"a":1}', '{"a":1,}', "{'a':1}", '{"a" 1}', '{"a":1 "b":2}',
    '{"a":1,"b":2,"a":3}', '{"b":1,"a":2}', "  [1]  ", "\t\n\r 1", "\x0c1", "\ufeff1", "1 2", "[1] x",
    "[" * 50 + "]" * 50, "[" * 5000 + "]" * 5000, '{"k": [1.0, -0.0, 1e16, 1e-5, 2.5]}',
]

STR_VALUES = [None, True, False, 0, -5, 2 ** 70, 1.0, -0.0, 1e16, 1e-5, float("nan"), float("inf"), float("-inf"),
              "plain", "", [1, "two", None, True, 2.5], {"a": 1, "b": [None]}, ["it's"], ['say "hi"'], ["both ' \""],
              ["back\\slash", "tab\t", "nl\n", "\x00\x7f"], ["naïve 日本 🤖"], {"k": {"n": []}}, [[]]]

STRIP = ["", " ", "  a  ", "\t\n\x0b\x0c\r a \r\n", "\x1c\x1d\x1e\x1fa\x1f", "\x85a\x85", "\u00a0a\u00a0",
         "\u1680\u2000\u2001\u200a a \u2028\u2029\u202f\u205f\u3000", "\u200ba\u200b", "\ufeffa\ufeff",
         "\u180ea\u180e", "日本", " 日本 ", "a b", "\u3000\u3000", "\x00a\x00"]


def main():
    rng = random.Random(7)
    loads = []
    for text in LOADS:
        try:
            dumped = json.dumps(json.loads(text), ensure_ascii=False)
        except (ValueError, RecursionError):
            loads.append([text, None])
            continue
        try:
            dumped.encode("utf-8")
        except UnicodeEncodeError:
            dumped = "LONE SURROGATE"  # Python keeps it; the port refuses it (no tokenizer can encode it)
        loads.append([text, dumped])
    out = {
        "floats": floats(rng),
        "loads": loads,
        "str": [[json.dumps(v), str(v)] for v in STR_VALUES],
        "strip": [[t, t.strip(), t.lstrip(), t.rstrip()] for t in STRIP],
        "ints": [[x.hex(), str(int(x))] for x in [2.0 ** 63, -(2.0 ** 63), 2.0 ** 64, 1e20, -1e20, 1e300,
                                                   1.7976931348623157e308, 123456789.0, -0.0, 2.0 ** 100 + 2.0 ** 48]],
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{sum(len(v) for v in out.values())} cases -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
