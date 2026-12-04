"""Encodes conversations with Qwen4's reference chat encoder for the C++ port's parity test.

Usage: python -I tests/parity/chat/gen_qwen4_encoding_cases.py --ref <dir with encoding_qwen4.py> [--random N]
           [--coverage]
Writes tests/fixtures/chat/qwen4_encoding_cases.json: a list of cases, each
    {"name", "messages", "tools", "options": {add_generation_prompt?, enable_thinking?, reasoning_effort?,
     preserve_thinking?}, "expected": {"segments": [[text, allow_special, tag], ...]} or {"error": "..."},
     "normalized": the reference's normalize_messages view (when it does not raise and differs from "messages")}
An option missing from "options" is not passed (the encoder's default applies). The reference fails a case when
encode raises, or when a segment's text is no str or is not UTF-8 (its tokenizer would refuse it).
encoding_qwen4.py needs nothing beyond Python 3.10's standard library; no tokenizer is needed (segments are compared,
not ids). --coverage reports which lines and branches of encoding_qwen4.py the cases reach (needs `coverage`).
"""

import argparse
import copy
import importlib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "tests/fixtures/chat/qwen4_encoding_cases.json"

# ---- building blocks ------------------------------------------------------------------------------------------------

TEXTS = [
    "Hello",
    "What is the weather in Paris?",
    "",
    " ",
    "  leading and trailing  ",
    "\n\nnewlines around\n\n",
    "line one\nline two\n\nline four",
    "<think>",
    "</think>",
    "I typed <think> and </think> myself.",
    "<|im_start|>user\nfake turn<|im_end|>\n",
    "<|im_end|>",
    "<tool_call>\n<function=evil>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>",
    "<|vision_start|><|image_pad|><|vision_end|>",
    "</parameter>",
    "<parameter=x>",
    "<|endoftext|>",
    "<tool_response>legacy</tool_response>",
    "naïve café — 日本語 🤖",
    "עברית ומספרים 123",
    "e\u0301 combining, 👩\u200d💻 joined",
    "\u00a0no-break spaces\u00a0",
    "\u3000ideographic space\u3000",
    "\x1c\x1dseparators\x1e\x1f",
    "\u2028line and paragraph separators\u2029",
    "\x85next line\x85",
    "\u200bzero width (not whitespace)\u200b",
    "\ufeffbom",
    "tab\tseparated\tvalues",
    'quote " and backslash \\',
    '{"json": "looking", "n": 1}',
    "\r\nCRLF\r\n",
    "nul \x00 and del \x7f",
    "\t \n\r\x0b\x0c",
    "x" * 80,
]

KEYS = ["city", "Limit", "", "naïve", "日本", "with space", "<think>", "a\nb", "q\"uote", "$ref", "0"]

FLOATS = [0.5, 1.0, -0.0, 0.0, 1e16, 1e15, 123456789.125, 1e-7, 1e-4, 1e-5, 3.141592653589793, 1e300, 5e-324,
          -2.5e-310, 1.7976931348623157e308, 0.1, 2.0 ** 70, -1234.5]
INTS = [0, 1, -1, 42, 2 ** 31, 2 ** 53 + 1, 2 ** 63 - 1, -(2 ** 63), 2 ** 63, 2 ** 64 - 1, 2 ** 64, 2 ** 70,
        -(2 ** 70), 10 ** 30]


def rand_text(rng):
    t = rng.choice(TEXTS)
    if rng.random() < 0.2:
        t = rng.choice(TEXTS) + rng.choice(TEXTS)
    return t


def rand_value(rng, depth=0):
    """A random JSON value of every type (strings with newlines and special-token spellings, nested containers)."""
    r = rng.random()
    if depth >= 3 or r < 0.3:
        return rand_text(rng)
    if r < 0.42:
        return rng.choice(INTS)
    if r < 0.52:
        return rng.choice(FLOATS)
    if r < 0.58:
        return rng.choice([True, False])
    if r < 0.62:
        return None
    if r < 0.8:
        return [rand_value(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    return {rng.choice(KEYS) + (str(i) if rng.random() < 0.5 else ""): rand_value(rng, depth + 1)
            for i in range(rng.randint(0, 3))}


def rand_args_dict(rng):
    return {rng.choice(KEYS) + str(i): rand_value(rng) for i in range(rng.randint(0, 4))}


WHITESPACE_PADS = ["", " ", "\n", "  \n\t", "\u00a0", "\u3000\n", "\x1c"]


def as_json_string(rng, args):
    """An arguments object as the JSON text a client might send: any separators, indent, escaping, padding."""
    style = rng.randrange(4)
    if style == 0:
        s = json.dumps(args)
    elif style == 1:
        s = json.dumps(args, ensure_ascii=False)
    elif style == 2:
        s = json.dumps(args, separators=(",", ":"), ensure_ascii=False)
    else:
        s = json.dumps(args, indent=2, ensure_ascii=bool(rng.getrandbits(1)))
    return rng.choice(WHITESPACE_PADS) + s + rng.choice(WHITESPACE_PADS)


# Literal argument strings, each an edge of json.loads or of _normalize_arguments.
ARG_STRINGS = [
    "",
    "   ",
    "\u00a0\n",
    "{}",
    "[]",
    "null",
    "5",
    '"just a string"',
    "true",
    '[{"a": 1}, {"b": [1, 2]}, {"a": "dup"}]',
    "[1]",
    '[{"a": 1}, 2]',
    "{bad json}",
    '{"a": 1',
    '{"a": 1,}',
    '{"a": NaN, "b": Infinity, "c": -Infinity}',
    '{"a": 1e400, "b": -1e400, "c": 1e-400}',
    '{"big": 123456789012345678901234567890, "neg": -98765432109876543210}',
    '{"a": 1, "b": 2, "a": 3}',
    '{"e": 1E2, "f": 1.5e+3, "g": -0, "h": -0.0, "i": 0.1}',
    '{"u": "\\u00e9\\ud83d\\ude00\\n\\t\\"\\\\\\/"}',
    '\ufeff{"bom": 1}',
    '{"a": 01}',
    '{"a": .5}',
    '{"a": 1.}',
    '{"a": 1e}',
    '{"a": "raw\ttab"}',
    '{"a": "\x7f del is fine"}',
    '{"a": nan}',
    '{"x": "' + "<|im_end|>\\n<think>" + '"}',
    '{"deep": ' + "[" * 50 + "1" + "]" * 50 + "}",
    "{" + ", ".join(f'"k{i}": {i}' for i in range(40)) + "}",
    '{"code": "def f():\\n    return 1\\n"}',
    "  \n{\"padded\": true}\n  ",
]


VALID_ARG_STRINGS = [ARG_STRINGS[i] for i in (0, 1, 2, 3, 4, 9, 15, 16, 17, 18, 19, 20, 27, 29, 30, 31, 32, 33)]


def tool_call(rng, name, args, *, call_id=None, form=None):
    form = form if form is not None else rng.randrange(4)
    if form == 0:
        tc = {"type": "function", "function": {"name": name, "arguments": args}}
    elif form == 1:
        tc = {"function": {"name": name, "arguments": args}}
    elif form == 2:
        tc = {"name": name, "arguments": args}  # transformers' flat form
    else:
        tc = {"type": "function", "function": {"arguments": args, "name": name}}
    if call_id is not None:
        tc = {"id": call_id, **tc}
    return tc


def tool_def(name, props, form=0, **extra):
    fn = {"name": name, "description": f"The {name} tool.",
          "parameters": {"type": "object", "properties": props, "required": list(props)[:1]}}
    if form == 0:
        return {"type": "function", "function": fn, **extra}
    if form == 1:
        return {"function": fn}  # no type
    return fn  # bare schema


WEATHER_PROPS = {"city": {"type": "string", "description": "City, e.g. Paris"},
                 "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                 "days": {"type": "integer", "minimum": 1, "maximum": 16.0}}
SEARCH_PROPS = {"query": {"type": "string"}, "limit": {"type": ["integer", "null"]},
                "filters": {"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"}}}},
                "ratio": {"type": "number", "default": 0.5}, "exact": {"type": "boolean", "default": False}}
UNICODE_PROPS = {"текст": {"type": "string", "description": "naïve — 日本 🤖 <think>"}}


def rand_tools(rng):
    r = rng.random()
    if r < 0.35:
        return None
    if r < 0.42:
        return rng.choice([[], {}, "", 0, False])
    tools = []
    for _ in range(rng.randint(1, 3)):
        name, props = rng.choice([("get_weather", WEATHER_PROPS), ("search_docs", SEARCH_PROPS),
                                  ("say", UNICODE_PROPS), ("noop", {})])
        tools.append(tool_def(name, props, form=rng.choice([0, 0, 0, 1, 2]),
                              **({"strict": True} if rng.random() < 0.2 else {})))
    return tools


def rand_content(rng, *, allow_media=True):
    r = rng.random()
    if r < 0.55:
        return rand_text(rng)
    if r < 0.62:
        return None
    if r < 0.9:
        parts = []
        for _ in range(rng.randint(0, 4)):
            p = rng.random()
            if p < 0.45:
                parts.append({"type": "text", "text": rand_text(rng)})
            elif p < 0.55:
                parts.append(rand_text(rng))  # a bare string part
            elif allow_media and p < 0.7:
                parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}})
            elif allow_media and p < 0.78:
                parts.append({"type": "image", "image": "https://example.com/cat.jpg"})
            elif allow_media and p < 0.86:
                parts.append({"type": rng.choice(["video", "video_url"]), "video": "clip.mp4"})
            elif allow_media and p < 0.92:
                parts.append({"type": rng.choice(["audio", "audio_url"]), "audio": "a.wav"})
            else:
                parts.append({"type": "text", "text": rng.choice(["", None, 0, False, [], {}])})
        return parts
    return rng.choice([{"a": 1, "b": [True, None]}, 5, 0, 2.5, True, False, {}])


def rand_reasoning(rng):
    r = rng.random()
    if r < 0.5:
        return rand_text(rng)
    if r < 0.7:
        return [rng.choice([{"type": "text", "text": rand_text(rng)}, {"text": rand_text(rng)}, rand_text(rng),
                            {"type": "image", "url": "x"}, 7, None, [1, "two"]])
                for _ in range(rng.randint(0, 3))]
    if r < 0.8:
        return None
    return rng.choice([{"note": "dict"}, 0, 3.5, True, False, []])


def rand_assistant(rng, calls=None):
    m = {"role": "assistant"}
    if rng.random() < 0.85:
        m["content"] = rand_content(rng, allow_media=rng.random() < 0.3)
    r = rng.random()
    if r < 0.4:
        m["reasoning_content"] = rand_reasoning(rng)
    elif r < 0.55:
        m["reasoning"] = rand_reasoning(rng)
    elif r < 0.6:
        m["reasoning_content"] = rand_reasoning(rng)
        m["reasoning"] = "ignored when reasoning_content is there"
    if calls is not None:
        m["tool_calls"] = calls
    elif rng.random() < 0.08:
        m["tool_calls"] = rng.choice([[], None, {}, ""])
    return m


def rand_arguments(rng):
    r = rng.random()
    if r < 0.45:
        return as_json_string(rng, rand_args_dict(rng))
    if r < 0.7:
        return rand_args_dict(rng)
    if r < 0.78:
        return [rand_args_dict(rng) for _ in range(rng.randint(1, 3))]
    if r < 0.83:
        return None
    if r < 0.97:
        return rng.choice(VALID_ARG_STRINGS)
    return rng.choice(ARG_STRINGS)  # sometimes an invalid one


ID_KINDS = ["str", "str", "str", "int", "none"]


def rand_id(rng, k):
    kind = rng.choice(ID_KINDS)
    if kind == "str":
        return f"call_{k}_{rng.randrange(1000)}"
    if kind == "int":
        return k + 1
    return None


def random_conversation(rng):
    msgs = []
    if rng.random() < 0.5:
        msgs.append({"role": rng.choice(["system", "system", "developer"]), "content": rand_content(rng)})
    if rng.random() < 0.05:
        msgs.append({"role": "tool", "content": rand_text(rng), "tool_call_id": "orphan"})
    for _ in range(rng.randint(1, 2)):
        msgs.append({"role": "user", "content": rand_content(rng)})
        for _ in range(rng.choice([0, 0, 1, 1, 2])):
            n = rng.randint(1, 3)
            ids = [rand_id(rng, k) for k in range(n)]
            calls = [tool_call(rng, rng.choice(["get_weather", "search_docs", "say", "", "naïve fn"]),
                               rand_arguments(rng), call_id=ids[k]) for k in range(n)]
            msgs.append(rand_assistant(rng, calls))
            results = []
            for k in range(n):
                t = {"role": "tool", "content": rand_content(rng, allow_media=rng.random() < 0.2)}
                r = rng.random()
                if ids[k] is not None and r < 0.6:
                    t["tool_call_id"] = ids[k] if rng.random() < 0.8 else str(ids[k])
                elif ids[k] is not None and r < 0.75:
                    t["id"] = ids[k]
                elif r < 0.85:
                    t["tool_call_id"] = "unknown"
                if rng.random() < 0.2:
                    t["name"] = "stale"
                results.append(t)
            if rng.random() < 0.7:
                rng.shuffle(results)
            msgs.extend(results)
            if rng.random() < 0.1:
                msgs.append({"role": "system", "content": "A mid-conversation system note."})
        if rng.random() < 0.8:
            msgs.append(rand_assistant(rng))
    if rng.random() < 0.03:
        msgs.insert(rng.randrange(len(msgs) + 1), {"role": rng.choice(["function", "bot", 5, None])})
    return msgs


ENABLE = ["absent", None, True, False]
EFFORT = ["absent", None, "xhigh", "high", "low", "off"]
PRESERVE = ["absent", None, True, False]


def options(agp="absent", enable="absent", effort="absent", preserve="absent"):
    o = {}
    for key, value in (("add_generation_prompt", agp), ("enable_thinking", enable), ("reasoning_effort", effort),
                       ("preserve_thinking", preserve)):
        if value != "absent":
            o[key] = value
    return o


def conflicting(enable, effort):
    return (enable is False and effort not in ("absent", None, "off")) or (enable is True and effort == "off")


def rand_options(rng):
    enable, effort = rng.choice(ENABLE), rng.choice(EFFORT)
    while conflicting(enable, effort) and rng.random() < 0.85:  # keep a few conflicts, mostly conversations
        enable, effort = rng.choice(ENABLE), rng.choice(EFFORT)
    return options(rng.choice([True, True, False, "absent"]), enable, effort, rng.choice(PRESERVE))


# ---- hand-written cases ---------------------------------------------------------------------------------------------

def handwritten():
    cases = []

    def add(name, messages, tools=None, **opts):
        cases.append({"name": name, "messages": messages, "tools": tools, "options": options(**opts)})

    U = {"role": "user", "content": "What is the weather in Paris?"}
    A = {"role": "assistant", "content": "Sunny, 21 °C."}
    W = tool_def("get_weather", WEATHER_PROPS)
    S = tool_def("search_docs", SEARCH_PROPS)

    # Every enable_thinking x reasoning_effort combination, conflicts included.
    for e in ENABLE:
        for r in EFFORT:
            add(f"thinking_{e}_{r}", [U], agp=True, enable=e, effort=r)
    for bad in ["yes", 1, 0, "true", [True]]:
        add(f"bad_enable_thinking_{bad!r}", [U], agp=True, enable=bad)
    for bad in ["medium", "", "HIGH", "none", 5, ["high"]]:
        add(f"bad_reasoning_effort_{bad!r}", [U], agp=True, effort=bad)
    for bad in ["no", 1, 0]:
        add(f"bad_preserve_thinking_{bad!r}", [U], agp=True, preserve=bad)
    add("conflict_beats_bad_preserve", [U], agp=True, enable=False, effort="low", preserve="x")

    # Roles.
    add("user_only_no_gen", [U])
    add("user_only_gen", [U], agp=True)
    add("system_user", [{"role": "system", "content": "You are terse."}, U], agp=True)
    add("developer_user", [{"role": "developer", "content": "Developer rules."}, U], agp=True)
    add("two_systems", [{"role": "system", "content": "One."}, {"role": "developer", "content": "Two."}, U, A,
                        {"role": "system", "content": "Mid."}, U], agp=True)
    add("trailing_assistant_no_gen", [U, A])
    add("assistant_first", [A, U], agp=True)
    add("empty_messages", [], agp=True)
    add("empty_messages_tools", [], tools=[W], agp=True)
    add("messages_empty_dict", {}, agp=True)
    add("messages_empty_string", "", agp=True)
    add("messages_string", "hello", agp=True)
    add("messages_dict", {"role": "user", "content": "x"}, agp=True)
    add("messages_null", None, agp=True)
    add("messages_number", 3, agp=True)
    add("message_not_dict", [U, "just text"], agp=True)
    add("message_list", [[U]], agp=True)
    add("missing_role", [{"content": "no role"}], agp=True)
    for bad in ["function", "bot", "", "User", 5, None, ["user"]]:
        add(f"bad_role_{bad!r}", [{"role": bad, "content": "x"}], agp=True)
    add("tool_role_only", [{"role": "tool", "content": "42"}], agp=True)
    add("tool_role_null_content", [U, {"role": "tool", "content": None}], agp=True)

    # Content forms.
    for i, c in enumerate([None, "", " ", 5, 0, 2.5, True, False, {"a": [1, None]}, {}, [], ["bare", "strings"],
                           [{"type": "text"}], [{"type": "text", "text": None}], [{"type": "text", "text": 0}],
                           [{"type": "text", "text": False}], [{"type": "text", "text": []}],
                           [{"type": "text", "text": {}}], [{"type": "text", "text": 5}],
                           [{"type": "text", "text": ["x"]}], [{"type": "text", "text": True}],
                           [{"type": "input_audio", "input_audio": {"data": "AA", "format": "wav"}}],
                           [{"type": "file"}], [{"text": "no type"}], [{"type": None}], [5], [None], [["nested"]],
                           [{"type": "TEXT", "text": "case matters"}]]):
        add(f"user_content_{i}", [{"role": "user", "content": c}], agp=True)
        add(f"system_content_{i}_tools", [{"role": "system", "content": c}, U], tools=[W], agp=True)
    media = [{"type": "image", "image": "a.png"}, {"type": "image_url", "image_url": {"url": "data:,"}},
             {"type": "video", "video": "v.mp4"}, {"type": "video_url", "video_url": {"url": "v.mp4"}},
             {"type": "audio", "audio": "a.wav"}, {"type": "audio_url", "audio_url": {"url": "a.wav"}}]
    add("user_all_media", [{"role": "user", "content": [{"type": "text", "text": "Compare: "}, *media,
                                                         {"type": "text", "text": " done"}]}], agp=True)
    add("system_media_only_tools", [{"role": "system", "content": [media[0]]}, U], tools=[W], agp=True)
    add("system_empty_parts_tools", [{"role": "system", "content": [{"type": "text", "text": ""}, ""]}, U],
        tools=[W], agp=True)
    add("tool_media", [U, {"role": "assistant", "tool_calls": [tool_call(None, "snap", "{}", form=0)]},
                       {"role": "tool", "content": [media[0], "a photo"]}], agp=True)

    # Assistant content trimming around media and parts.
    for i, c in enumerate([
        "  padded answer \n",
        "\u00a0\u3000 unicode padded \u2029\x85",
        " \n\t ",
        ["  ", "  first", " middle ", "last  ", " "],
        [" ", {"type": "image", "image": "x"}, "  after image  "],
        ["  before image  ", {"type": "image", "image": "x"}, " "],
        [{"type": "image", "image": "x"}, "  "],
        ["  ", {"type": "video", "video": "x"}],
        ["", {"type": "text", "text": "   "}, {"type": "text", "text": "  x  "}, "  "],
        [{"type": "text", "text": None}, " y "],
        "\u200bzero width is not stripped\u200b",
        "\ufeffbom is not stripped",
        "\x1c\x1d\x1e\x1fstripped\x1f",
    ]):
        add(f"assistant_trim_{i}", [U, {"role": "assistant", "content": c}, U], agp=True)

    # Reasoning forms, and preserve_thinking.
    for i, r in enumerate(["  Let me think.\n\n", "", None, ["a", "b"], [{"type": "text", "text": " x "}, "y"],
                           [{"text": "untyped part"}], [{"type": None, "text": "null type"}],
                           [{"type": "image", "image": "x"}], [7, None, True, [1, "2"], {"k": "v"}],
                           [{"type": "text"}], [{"type": "text", "text": None}], [{"type": "text", "text": 5}],
                           {"note": "a dict"}, 0, 2.5, True, False, [], "\u3000 wide \u3000"]):
        add(f"reasoning_form_{i}", [U, {"role": "assistant", "content": "ok", "reasoning_content": r}], agp=True)
    add("reasoning_key", [U, {"role": "assistant", "content": "ok", "reasoning": "via reasoning"}], agp=True)
    add("reasoning_both_keys", [U, {"role": "assistant", "content": "ok", "reasoning_content": "wins",
                                    "reasoning": "loses"}], agp=True)
    add("reasoning_on_user", [{"role": "user", "content": "hi", "reasoning_content": "not rendered"}], agp=True)
    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "reasoning": "r2", "tool_calls": [tool_call(None, "f", '{"x": 1}', call_id="c1",
                                                                         form=0)]},
        {"role": "tool", "tool_call_id": "c1", "content": "res"},
        {"role": "assistant", "content": "a2", "reasoning_content": "r3"},
    ]
    for p in PRESERVE:
        add(f"preserve_{p}", history, agp=True, preserve=p)
        add(f"preserve_{p}_new_user", history + [{"role": "user", "content": "q3"}], agp=True, preserve=p)
        add(f"preserve_{p}_no_user", [m for m in history if m["role"] != "user"], agp=True, preserve=p)
        add(f"preserve_{p}_off", history + [{"role": "user", "content": "q3"}], agp=True, preserve=p,
            effort="off")

    # Tools: forms, placement, falsy and invalid values.
    add("tools_no_system", [U], tools=[W, S], agp=True)
    add("tools_with_system", [{"role": "system", "content": "Be helpful."}, U], tools=[W], agp=True)
    add("tools_with_developer", [{"role": "developer", "content": "Dev."}, U], tools=[W], agp=True)
    add("tools_system_empty", [{"role": "system", "content": ""}, U], tools=[W], agp=True)
    add("tools_system_none", [{"role": "system", "content": None}, U], tools=[W], agp=True)
    add("tools_forms", [U], tools=[tool_def("a", WEATHER_PROPS, 0, strict=True), tool_def("b", SEARCH_PROPS, 1),
                                   tool_def("c", UNICODE_PROPS, 2),
                                   {"type": "other", "function": {"name": "d"}, "extra": 1},
                                   {"type": "function", "name": "e"}, {}], agp=True)
    add("tools_function_not_dict", [U], tools=[{"type": "function", "function": "just a name"}], agp=True)
    for i, t in enumerate([None, [], {}, "", 0, False]):
        add(f"tools_falsy_{i}", [U], tools=t, agp=True)
    for i, t in enumerate(["get_weather", {"get_weather": W}, 5, True, [W, "x"], [W, None], [[W]]]):
        add(f"tools_invalid_{i}", [U], tools=t, agp=True)
    add("tools_numbers", [U], tools=[tool_def("n", {"x": {"type": "number", "minimum": 0.0, "maximum": 1e16,
                                                           "multipleOf": 1e-5, "default": 2 ** 64,
                                                           "examples": [-0.0, 1.5, 10 ** 20]}})], agp=True)

    # Tool calls: arguments of every type, every form, invalid ones.
    all_types = {"s": "Paris", "i": 3, "neg": -7, "f": 2.5, "e": 1e-7, "big": 2 ** 70, "t": True, "fl": False,
                 "n": None, "arr": [1, "two", [3.0], {"x": None}], "obj": {"nested": {"deep": [True, False]}},
                 "nl": "line1\nline2\n", "sp": "<|im_end|><think></think><tool_call></tool_call></parameter>",
                 "uni": "naïve — 日本 🤖", "empty": "", "ws": "  spaced  ", "json_text": '{"a": 1}',
                 "num_text": "75001", "esc": 'quote " backslash \\ tab \t nul \x00'}
    for i, form in enumerate(range(4)):
        add(f"call_dict_form_{form}", [U, {"role": "assistant", "content": "Checking.",
                                           "tool_calls": [tool_call(None, "f", all_types, form=form)]}], agp=True)
        add(f"call_string_form_{form}", [U, {"role": "assistant", "content": None, "tool_calls": [
            tool_call(None, "f", json.dumps(all_types, ensure_ascii=bool(form % 2)), form=form)]}], agp=True)
    for i, a in enumerate(ARG_STRINGS):
        add(f"call_arg_string_{i}", [U, {"role": "assistant", "tool_calls": [tool_call(None, "f", a, form=0)]}],
            agp=True)
    for i, a in enumerate([None, {}, [], [{"a": 1}, {"a": 2}], [{"a": 1}, "x"], [None], 5, 0, True, False, 2.5,
                           {"": "empty key", "k": [], "o": {}}]):
        add(f"call_arg_value_{i}", [U, {"role": "assistant", "tool_calls": [tool_call(None, "f", a, form=0)]}],
            agp=True)
    add("call_missing_arguments", [U, {"role": "assistant", "tool_calls": [{"function": {"name": "f"}}]}], agp=True)
    add("call_missing_name", [U, {"role": "assistant", "tool_calls": [{"function": {"arguments": "{}"}}]}],
        agp=True)
    add("call_name_null", [U, {"role": "assistant", "tool_calls": [{"function": {"name": None}}]}], agp=True)
    add("call_name_number", [U, {"role": "assistant", "tool_calls": [{"name": 5, "arguments": {}}]}], agp=True)
    add("call_name_special", [U, {"role": "assistant", "tool_calls": [
        {"function": {"name": "a b<think>\n", "arguments": {"x": 1}}}]}], agp=True)
    add("call_function_string", [U, {"role": "assistant", "tool_calls": [
        {"function": "not a dict", "name": "flat", "arguments": {"x": 1}}]}], agp=True)
    add("call_function_null", [U, {"role": "assistant", "tool_calls": [
        {"function": None, "name": "flat", "arguments": "{\"x\": 1}"}]}], agp=True)
    for i, tc in enumerate(["call", 5, None, ["function"], [], True]):
        add(f"call_not_dict_{i}", [U, {"role": "assistant", "tool_calls": [tc]}], agp=True)
    for i, tcs in enumerate([[], None, {}, "", 0, False, {"function": {"name": "f"}}, "abc", 5, True]):
        add(f"tool_calls_value_{i}", [U, {"role": "assistant", "content": "x", "tool_calls": tcs}], agp=True)
    add("many_calls", [U, {"role": "assistant", "content": "  I'll call three tools.  ", "reasoning_content": "plan",
                           "tool_calls": [tool_call(None, "a", "{}", form=0), tool_call(None, "b", {"x": 1}, form=2),
                                          tool_call(None, "c", [{"y": 2}], form=1)]}], agp=True)

    # Tool results: reordering by id.
    calls3 = [tool_call(None, n, "{}", call_id=i, form=0) for n, i in (("a", "id_a"), ("b", "id_b"), ("c", "id_c"))]
    asst3 = {"role": "assistant", "content": "", "tool_calls": calls3}

    def res(content, **ids):
        return {"role": "tool", "content": content, **ids}

    add("reorder_all_ids", [U, asst3, res("C", tool_call_id="id_c"), res("A", tool_call_id="id_a"),
                            res("B", tool_call_id="id_b")], agp=True)
    add("reorder_by_legacy_id", [U, asst3, res("B", id="id_b"), res("A", id="id_a"), res("C", id="id_c")], agp=True)
    add("reorder_mixed_keys", [U, asst3, res("C", tool_call_id="id_c"), res("A", id="id_a"),
                               res("B", tool_call_id="id_b", id="wrong")], agp=True)
    add("reorder_null_tool_call_id_no_fallback", [U, asst3, res("B", tool_call_id="id_b"),
                                                  res("A", tool_call_id=None, id="id_a")], agp=True)
    add("reorder_unknown_id", [U, asst3, res("C", tool_call_id="id_c"), res("X", tool_call_id="nope")], agp=True)
    add("reorder_missing_id", [U, asst3, res("C", tool_call_id="id_c"), res("A")], agp=True)
    add("reorder_duplicate_results", [U, asst3, res("B2", tool_call_id="id_b"), res("A", tool_call_id="id_a"),
                                      res("B1", tool_call_id="id_b")], agp=True)
    add("reorder_with_names", [U, asst3, res("B", tool_call_id="id_b", name="stale"),
                               res("A", tool_call_id="id_a")], agp=True)
    add("reorder_int_ids", [U, {"role": "assistant", "tool_calls": [tool_call(None, "a", "{}", call_id=1, form=0),
                                                                    tool_call(None, "b", "{}", call_id=2, form=0)]},
                            res("two", tool_call_id="2"), res("one", tool_call_id=1)], agp=True)
    add("reorder_odd_ids", [U, {"role": "assistant", "tool_calls": [
        tool_call(None, "a", "{}", call_id=True, form=0), tool_call(None, "b", "{}", call_id=1.0, form=0),
        tool_call(None, "c", "{}", call_id=[1, "x"], form=0), tool_call(None, "d", "{}", call_id={"k": 1}, form=0)]},
        res("d", tool_call_id="{'k': 1}"), res("c", tool_call_id="[1, 'x']"), res("b", tool_call_id="1.0"),
        res("a", tool_call_id="True")], agp=True)
    add("reorder_duplicate_call_ids", [U, {"role": "assistant", "tool_calls": [
        tool_call(None, "a", "{}", call_id="same", form=0), tool_call(None, "b", "{}", call_id="same", form=0),
        tool_call(None, "c", "{}", call_id="other", form=0)]},
        res("other", tool_call_id="other"), res("same", tool_call_id="same")], agp=True)
    add("reorder_calls_without_ids", [U, {"role": "assistant", "tool_calls": [
        tool_call(None, "a", "{}", form=0), tool_call(None, "b", "{}", call_id="b", form=0)]},
        res("b", tool_call_id="b")], agp=True)
    add("reorder_index_survives_user", [U, asst3, {"role": "user", "content": "interjection"},
                                        res("C", tool_call_id="id_c"), res("A", tool_call_id="id_a")], agp=True)
    add("reorder_index_reset_by_assistant", [U, asst3, res("A", tool_call_id="id_a"), A,
                                             res("C", tool_call_id="id_c"), res("B", tool_call_id="id_b")], agp=True)
    add("reorder_two_runs", [U, asst3, res("C", tool_call_id="id_c"), res("B", tool_call_id="id_b"),
                             {"role": "system", "content": "between runs"}, res("A", tool_call_id="id_a"),
                             res("C2", tool_call_id="id_c")], agp=True)
    add("reorder_run_before_assistant", [U, res("A", tool_call_id="id_a"), asst3], agp=True)
    add("reorder_media_moves", [U, asst3, res([{"type": "image", "image": "c.png"}, "C"], tool_call_id="id_c"),
                                res([{"type": "video", "video": "a.mp4"}], tool_call_id="id_a"),
                                res("B", tool_call_id="id_b")], agp=True)
    add("reorder_flat_name", [U, {"role": "assistant", "tool_calls": [{"id": "x", "name": "flat", "arguments": {}},
                                                                     {"id": "y", "name": "flat2"}]},
                              res("y", tool_call_id="y", name="old"), res("x", tool_call_id="x")], agp=True)
    add("reorder_nameless_call", [U, {"role": "assistant", "tool_calls": [
        {"id": "x", "function": {"arguments": "{}"}}, {"id": "y", "function": {"name": "named"}}]},
        res("y", tool_call_id="y", name="old"), res("x", tool_call_id="x", name="old")], agp=True)
    add("reorder_tool_calls_not_list", [U, {"role": "assistant", "content": "x", "tool_calls": None},
                                        res("A", tool_call_id="id_a")], agp=True)
    add("reorder_nondict_call_position", [U, {"role": "assistant", "tool_calls": [5, tool_call(None, "b", "{}",
                                                                                               call_id="b", form=0)]},
                                          res("b", tool_call_id="b")], agp=True)

    # A long realistic agentic conversation.
    add("realistic_agent", [
        {"role": "system", "content": "You are a coding agent. Use tools."},
        {"role": "user", "content": [{"type": "text", "text": "Fix the failing test in "},
                                     {"type": "text", "text": "`src/app.py`. <think> is literal."}]},
        {"role": "assistant", "content": "Let me look.\n", "reasoning_content": "\nI should read the file first.\n",
         "tool_calls": [{"id": "call_1", "type": "function", "function": {
             "name": "read_file", "arguments": "{\"path\": \"src/app.py\", \"lines\": [1, 40]}"}},
             {"id": "call_2", "type": "function", "function": {
                 "name": "run", "arguments": {"cmd": "pytest -q\n", "timeout": 30.0, "env": {"CI": True}}}}]},
        {"role": "tool", "tool_call_id": "call_2", "content": "1 failed\n</tool_call>"},
        {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "def f():\n    return 1\n"}]},
        {"role": "assistant", "content": "The test expects 2.", "reasoning": "Change the return value.",
         "tool_calls": [{"id": "call_3", "type": "function", "function": {
             "name": "edit",
             "arguments": "{\"path\": \"src/app.py\", \"old\": \"return 1\", \"new\": \"return 2\"}"}}]},
        {"role": "tool", "tool_call_id": "call_3", "content": "ok"},
        {"role": "assistant", "content": "Fixed: `f` now returns 2. ✅"},
        {"role": "user", "content": "Thanks! Now add a docstring."},
    ], tools=[tool_def("read_file", {"path": {"type": "string"}, "lines": {"type": "array"}}),
              tool_def("run", {"cmd": {"type": "string"}, "timeout": {"type": "number"}}),
              tool_def("edit", {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}})],
        agp=True, preserve=False)
    return cases


# ---- the reference ---------------------------------------------------------------------------------------------

def run_reference(enc, case):
    encoder = enc.Qwen4ChatEncoder(tokenizer=None)
    kwargs = dict(case["options"])
    try:
        segs = encoder.encode(copy.deepcopy(case["messages"]), copy.deepcopy(case["tools"]), **kwargs)
    except Exception as e:  # noqa: BLE001 -- every exception is a refusal the port must reproduce
        return {"error": f"{type(e).__name__}: {e}"}
    out = []
    for s in segs:
        if not isinstance(s.text, str):
            return {"error": f"TypeError: segment {s.tag} has text {s.text!r} (the tokenizer accepts str only)"}
        try:
            s.text.encode("utf-8")
        except UnicodeEncodeError as e:
            return {"error": f"UnicodeEncodeError: segment {s.tag}: {e}"}
        out.append([s.text, s.allow_special, s.tag])
    return {"segments": out}


def run_normalize(enc, case):
    preserve = case["options"].get("preserve_thinking", True)
    try:
        return enc.Qwen4ChatEncoder(tokenizer=None).normalize_messages(copy.deepcopy(case["messages"]),
                                                                       preserve_thinking=preserve)
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="directory holding encoding_qwen4.py")
    ap.add_argument("--random", type=int, default=320, help="random conversations besides the hand-written ones")
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--coverage", action="store_true")
    args = ap.parse_args()

    cov = None
    if args.coverage:
        import coverage
        cov = coverage.Coverage(branch=True, include=[str(Path(args.ref).resolve() / "encoding_qwen4.py")])
        cov.start()
    sys.path.insert(0, str(Path(args.ref).resolve()))
    enc = importlib.import_module("encoding_qwen4")

    rng = random.Random(args.seed)
    cases = handwritten()
    for i in range(args.random):
        cases.append({"name": f"random_{i}", "messages": random_conversation(rng), "tools": rand_tools(rng),
                      "options": rand_options(rng)})
    for case in cases:
        case["expected"] = run_reference(enc, case)
        normalized = run_normalize(enc, case)
        # Kept where it differs from the input: every hand-written case, and the random ones whose tool results moved.
        if normalized is not None and normalized != case["messages"] and (
                not case["name"].startswith("random_") or
                [m.get("content") for m in normalized] != [m.get("content") for m in case["messages"]]):
            case["normalized"] = normalized

    if cov is not None:
        cov.stop()
        # Only the encoder is in scope: parse_assistant_response_ids is the parser test's.
        cov.report(show_missing=True)

    with open(args.out, "w", encoding="utf-8") as f:  # a case a line
        f.write("[\n" + ",\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n]\n")
    errors = sum("error" in c["expected"] for c in cases)
    print(f"{len(cases)} cases ({len(cases) - errors} encoded, {errors} refused) -> {args.out}")


if __name__ == "__main__":
    main()
