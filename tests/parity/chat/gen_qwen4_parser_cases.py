"""Parses constructed Qwen4 replies with the reference's own parsers, for the C++ streaming parser's parity test.

Usage: python -I tests/parity/chat/gen_qwen4_parser_cases.py --ref <dir with encoding_qwen4.py, qwen4_detector.py>
Writes tests/fixtures/chat/qwen4_parser_cases.json: a list of
    {"name", "prompt_tail", "text", "tools",
     "expected": {"reasoning": str|null, "content": str|null, "tool_calls": [{"name", "arguments"}]} or {"error"}}
"arguments" is json.dumps(ensure_ascii=False) of the parsed arguments.

The reference is parse_assistant_response_ids (encoding_qwen4.py) on the token ids of the body (the prompt's
assistant prefill plus the reply), with a lossless stand-in tokenizer: every special token of tokenizer_config.json is
one id when it appears in the text, every other character one id (the real BPE only changes how ordinary text is
split, which the parser never looks at). Where tools are given, each parameter's value is typed as the SGLang detector
(qwen4_detector.py) types it: its _decode_value with the tool's schema from its _properties. Values holding NaN or an
infinity are kept as their text (the port's one deliberate change: they have no JSON spelling). The detector's own
detect_and_parse is run on the same text as a cross-check where the two references agree by construction (no \\r, names
without outer whitespace); disagreements are printed.

Every reply is also rendered back through the reference encoder where it parsed, as a sanity check that the encoder's
own tool-call rendering parses to the arguments it was given.
"""

import argparse
import copy
import dataclasses
import importlib
import json
import math
import random
import re
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "tests/fixtures/chat/qwen4_parser_cases.json"


def install_sglang_stub():
    """qwen4_detector imports SGLang's detector base and result types; these stand-ins are all it uses."""

    @dataclasses.dataclass
    class ToolCallItem:
        tool_index: int
        name: str | None = None
        parameters: str = ""

    @dataclasses.dataclass
    class StreamingParseResult:
        normal_text: str = ""
        calls: list = dataclasses.field(default_factory=list)

    class BaseFormatDetector:
        def __init__(self):
            self._buffer = ""
            self.prev_tool_call_arr = []
            self.current_tool_id = -1
            self.current_tool_name_sent = False
            self.streamed_args_for_tool = []

    mods = {}
    for name in ("sglang", "sglang.srt", "sglang.srt.function_call", "sglang.srt.function_call.base_format_detector",
                 "sglang.srt.function_call.core_types"):
        mods[name] = types.ModuleType(name)
        sys.modules[name] = mods[name]
    mods["sglang.srt.function_call.base_format_detector"].BaseFormatDetector = BaseFormatDetector
    mods["sglang.srt.function_call.core_types"].StreamingParseResult = StreamingParseResult
    mods["sglang.srt.function_call.core_types"].ToolCallItem = ToolCallItem


class CharTokenizer:
    """Special tokens as single ids where allowed, every other character its own id; decode inverts it exactly."""

    def __init__(self, specials):
        self.specials = {s: 248044 + i for i, s in enumerate(specials)}
        self.by_id = {i: s for s, i in self.specials.items()}
        self.pattern = re.compile("|".join(re.escape(s) for s in sorted(specials, key=len, reverse=True)))

    def tokenize_segment(self, text, *, allow_special=False):
        ids, pos = [], 0
        if allow_special:
            for m in self.pattern.finditer(text):
                ids.extend(300000 + ord(c) for c in text[pos:m.start()])
                ids.append(self.specials[m.group()])
                pos = m.end()
        ids.extend(300000 + ord(c) for c in text[pos:])
        return ids

    def decode(self, ids, **kwargs):
        return "".join(self.by_id[i] if i in self.by_id else chr(i - 300000) for i in ids)


def prefill_of(prompt_tail):
    header = "<|im_start|>assistant\n"
    last = prompt_tail.rfind("<|im_start|>")
    if last >= 0 and prompt_tail[last:].startswith(header):
        return prompt_tail[last + len(header):]
    return ""


def has_non_finite(v):
    if isinstance(v, float):
        return not math.isfinite(v)
    if isinstance(v, list):
        return any(has_non_finite(x) for x in v)
    if isinstance(v, dict):
        return any(has_non_finite(x) for x in v.values())
    return False


class Reference:
    def __init__(self, ref_dir):
        sys.path.insert(0, str(Path(ref_dir).resolve()))
        install_sglang_stub()
        self.enc = importlib.import_module("encoding_qwen4")
        self.det = importlib.import_module("qwen4_detector")
        config = json.loads((Path(ref_dir) / "tokenizer_config.json").read_text())
        self.tok = CharTokenizer([t["content"] for t in config["added_tokens_decoder"].values()])
        self.detector_checked = self.detector_agreed = 0

    def typed_arguments(self, name, body, tools):
        """parse_assistant_response_ids' parameters, each value typed by the detector's rules (no schema: as the
        reference's own _parse_parameters)."""
        schemas = self.det._properties(name, tools) if tools else {}
        args = {}
        for m in self.enc._PARAMETER_RE.finditer(body):
            raw = m.group("value")
            value = self.det._decode_value(raw, schemas.get(m.group("key")))
            args[m.group("key")] = raw if has_non_finite(value) else value
        return args

    def parse(self, prompt_tail, text, tools):
        body = prefill_of(prompt_tail) + text
        ids = self.tok.tokenize_segment(body, allow_special=True)
        try:
            result = self.enc.parse_assistant_response_ids(ids, self.tok)
        except Exception as e:  # noqa: BLE001
            return {"error": f"{type(e).__name__}: {e}"}
        # Typing (and the NaN rule) needs each call's parameter text: walk the calls as the reference does.
        open_id, close_id = self.tok.specials["<tool_call>"], self.tok.specials["</tool_call>"]
        if self.tok.specials["<|im_end|>"] in ids:
            ids = ids[: ids.index(self.tok.specials["<|im_end|>"])]
        start = 0
        if ids and ids[0] == self.tok.specials["<think>"]:
            start = ids.index(self.tok.specials["</think>"]) + 1
        calls, pos = [], ids.index(open_id, start) if open_id in ids[start:] else len(ids)
        while pos < len(ids):
            close = ids.index(close_id, pos + 1)
            m = self.enc._TOOLCALL_RE.fullmatch("<tool_call>" + self.tok.decode(ids[pos + 1:close]) + "</tool_call>")
            args = self.typed_arguments(m.group("name"), m.group("body"), tools)
            if not tools:  # untyped, the reference's own _parse_parameters gives the same values
                untyped = self.enc._parse_parameters(m.group("body"))
                assert list(untyped) == list(args), (untyped, args)
                assert all(has_non_finite(untyped[k]) or json.dumps(untyped[k]) == json.dumps(args[k]) for k in args)
            calls.append({"name": m.group("name"), "arguments": json.dumps(args, ensure_ascii=False)})
            pos = ids.index(open_id, close + 1) if open_id in ids[close + 1:] else len(ids)
        assert [c["name"] for c in calls] == [c["name"] for c in result["tool_calls"]]
        if tools and "\r" not in text and all(c["name"] == c["name"].strip() and c["name"] for c in calls):
            # The SGLang detector on the text after the reasoning: it must find the same calls.
            after = body[body.index("</think>") + len("</think>"):] if body.startswith("<think>") else body
            found = self.det.Qwen4Detector().detect_and_parse(after, tools)
            self.detector_checked += 1
            mine = [(c["name"], json.loads(c["arguments"])) for c in calls]
            # Values the detector reads as NaN or an infinity are the port's (and this script's) text instead.
            theirs = [(c.name, json.loads(c.parameters)) for c in found.calls]
            for (_, a), (_, b) in zip(mine, theirs):
                for k in [k for k in b if has_non_finite(b[k])]:
                    b[k] = a.get(k)
            if json.dumps(mine) == json.dumps(theirs):
                self.detector_agreed += 1
            else:
                print(f"detector differs on {text!r}:\n  ids-parser+typing {mine}\n  detector {theirs}")
        return {"reasoning": result["reasoning_content"], "content": result["content"], "tool_calls": calls}


# ---- constructed replies -------------------------------------------------------------------------------------------

def schema_tool(name, props):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": props}}}


TYPED_TOOLS = [
    schema_tool("typed", {
        "s": {"type": "string"}, "i": {"type": "integer"}, "n": {"type": "number"}, "b": {"type": "boolean"},
        "o": {"type": "object"}, "a": {"type": "array"}, "z": {"type": "null"}, "S": {"type": "STRING"},
        "opt": {"type": ["null", "integer"]}, "nul": {"type": ["null"]}, "weird": {"type": [True, "x"]},
        "any": {"anyOf": [{"type": "null"}, {"type": "number"}]}, "one": {"oneOf": [{"type": "boolean"}]},
        "props": {"properties": {}}, "items": {"items": {}}, "es": {"enum": ["a", None]}, "eb": {"enum": [True]},
        "ei": {"enum": [1, 2]}, "en": {"enum": [1, 2.5]}, "ez": {"enum": [None]}, "emix": {"enum": [1, "a"]},
        "nothing": {}, "notdict": "string",
    }),
    {"type": "function", "function": {"name": "typed", "parameters": {"properties": {"s": {"type": "integer"}}}}},
    schema_tool("get_weather", {"city": {"type": "string"}, "days": {"type": "integer"}, "zip": {"type": "string"}}),
    {"type": "function", "function": {"name": "noparams"}},
    {"function": {"name": "untyped_entry", "parameters": {"properties": {"x": {"type": "string"}}}}},  # no "type"
]

RAW_VALUES = ["75001", "Paris", "1", "1.0", "1.5", "-0", "-0.0", "1e2", "1e999", "-1e999", "NaN", "Infinity",
              "123456789012345678901234567890", "true", "false", "True", "null", "None", "[]", "[1, \"two\"]", "{}",
              '{"k": [NaN]}', '{"k": {"n": null}}', '"quoted"', "  7  ", " ", "", "line1\nline2", "a</parameter>b",
              "\n", "{bad}", "naïve 日本 🤖", "<think></think><tool_call>", "\u00a0", "\ufeff1", "01", "1e"]

PROMPTS = {
    "think": "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>",
    "off": "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>",
    "open": "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
    "none": "",
    "user_last": "<|im_start|>user\nHi",
}


def render_call(enc, name, arguments):
    segs = enc.Qwen4ChatEncoder(None)._tool_call_segments({"function": {"name": name, "arguments": arguments}},
                                                           trainable=True)
    return "".join(s.text for s in segs)


def call_text(name, params, nl="\n"):
    body = "".join(f"<parameter={k}>{nl}{v}{nl}</parameter>{nl}" for k, v in params)
    return f"<tool_call>{nl}<function={name}>{nl}{body}</function>{nl}</tool_call>"


def handwritten(enc):
    cases = []

    def add(name, prompt, text, tools=None):
        cases.append({"name": name, "prompt_tail": PROMPTS.get(prompt, prompt), "text": text, "tools": tools})

    weather = render_call(enc, "get_weather", {"city": "Paris", "days": 3})
    add("plain_content_off", "off", "The answer is 4.")
    add("reasoning_then_content", "think", "Let me think.\n\nOK.</think>The answer is 4.")
    add("reasoning_whitespace_verbatim", "think", "\n  spaced reasoning \n\n</think>\n\n  spaced content \n")
    add("empty_reasoning", "think", "</think>Hi")
    add("empty_everything", "think", "</think>")
    add("empty_reply_off", "off", "")
    add("reasoning_unclosed", "think", "still thinking")
    add("reasoning_with_markers_inside", "think", "maybe <tool_call>\n<function=f>\n</function>\n</tool_call> or "
                                                  "<think> nested?</think>done")
    add("content_with_markers", "off", "a <think>b</think> c </tool_call> d <function=f>\n</function>\n e")
    add("open_turn_model_thinks", "open", "<think>own thought</think>answer")
    add("open_turn_no_think", "open", "  <think>not at the start</think>")
    add("no_prompt_think", "none", "<think>r</think>c")
    add("no_prompt_plain", "none", "plain")
    add("user_last_think", "user_last", "<think>r</think>c")
    add("off_then_think_again", "off", "<think>more?</think>text")
    add("partial_think_at_start", "open", "<thi")
    add("partial_think_reasoning_end", "think", "r </thi")
    add("partial_call_at_end", "off", "text <tool_ca")
    add("one_call", "think", "Need weather.</think>Checking." + weather)
    add("one_call_no_content", "think", "r</think>" + weather)
    add("call_off", "off", weather)
    add("calls_back_to_back", "off", weather + render_call(enc, "noop", None) + render_call(enc, "x", "{}"))
    add("calls_with_text_between_and_after", "off", "pre " + weather + "\n\n between \n" + weather + " after")
    add("content_after_call_dropped", "off", weather + "Oops, more text.")
    add("call_crlf", "off", call_text("get_weather", [("city", "Paris"), ("days", "3")], nl="\r\n"))
    add("call_mixed_newlines", "off", "<tool_call>\r\n<function=f>\n<parameter=a>\r\nx\r\ny\n</parameter>\r\n"
                                      "</function>\r\n</tool_call>")
    add("call_empty_name", "off", "<tool_call>\n<function=>\n</function>\n</tool_call>")
    add("call_name_spaces", "off", "<tool_call>\n<function= get weather >\n</function>\n</tool_call>")
    add("call_name_with_gt", "off", "<tool_call>\n<function=a>b>\n</function>\n</tool_call>")
    add("call_name_newline", "off", "<tool_call>\n<function=a\nb>\n</function>\n</tool_call>")
    add("call_no_params", "off", "<tool_call>\n<function=f>\n</function>\n</tool_call>")
    add("param_junk_between", "off", "<tool_call>\n<function=f>\njunk\n<parameter=a>\n1\n</parameter>\nmore junk"
                                     "\n<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>")
    add("param_missing_close", "off", "<tool_call>\n<function=f>\n<parameter=a>\nx\n<parameter=b>\n2\n</parameter>\n"
                                      "</function>\n</tool_call>")
    add("param_no_newlines", "off", "<tool_call>\n<function=f>\n<parameter=a>x</parameter>\n</function>\n"
                                    "</tool_call>")
    add("param_empty_key", "off", call_text("f", [("", "v")]))
    add("param_key_gt", "off", "<tool_call>\n<function=f>\n<parameter=a>b>\nv\n</parameter>\n</function>\n"
                               "</tool_call>")
    add("param_duplicate", "off", call_text("f", [("a", "1"), ("b", "2"), ("a", "3")]))
    add("param_value_close_inside", "off", call_text("f", [("a", "x\n</parameter>y")]))
    add("param_empty_value", "off", call_text("f", [("a", "")]))
    add("param_newline_value", "off", call_text("f", [("a", "\n")]))
    add("malformed_no_newline", "off", "ok<tool_call><function=f>\n</function>\n</tool_call>")
    add("malformed_no_function_close", "off", "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n"
                                              "</tool_call>")
    add("malformed_trailing_text", "off", "<tool_call>\n<function=f>\n</function>\njunk</tool_call>")
    add("malformed_not_a_call", "off", "<tool_call>not a call</tool_call>after")
    add("malformed_then_good", "off", "<tool_call>bad</tool_call>" + weather)
    add("good_then_malformed", "off", weather + "<tool_call>bad</tool_call>")
    add("unterminated_call_complete", "off", "Sure." + weather[: -len("</tool_call>")])
    add("unterminated_call_cut", "off", "Sure." + weather[:30])
    add("call_inside_unclosed_reasoning", "think", "I'll call." + weather)
    add("stray_close_in_content", "off", "a</tool_call>b")
    add("unicode_everywhere", "think", "考える 🤔</think>Ответ ✓" + render_call(enc, "say", {"текст": "naïve — 日本"}))
    add("im_end_spelled", "off", "answer<|im_end|>ignored")
    add("json_args_rendered", "off", render_call(enc, "f", '{"a": 1, "b": [true, null], "c": {"d": "e"}, "f": 1.5,'
                                                           ' "g": "75001", "h": "line\\nnext"}'))
    add("nonfinite_values", "off", call_text("f", [("a", "NaN"), ("b", "[1, Infinity]"), ("c", "-1e999"),
                                                   ("d", "1e308")]))
    add("big_ints", "off", call_text("f", [("a", "123456789012345678901234567890"), ("b", "-" + "9" * 40),
                                           ("c", "18446744073709551616"), ("d", "1" * 4301)]))

    # Typing by schema.
    for i, raw in enumerate(RAW_VALUES):
        params = [(k, raw) for k in ["s", "i", "n", "b", "o", "a", "z", "S", "opt", "nul", "weird", "any", "one",
                                     "props", "items", "es", "eb", "ei", "en", "ez", "emix", "nothing", "notdict",
                                     "unknown"]]
        add(f"typed_{i}", "off", call_text("typed", params), TYPED_TOOLS)
        add(f"untyped_{i}", "off", call_text("typed", params))
    add("typed_weather", "think", "r</think>" + call_text("get_weather", [("city", "75001"), ("days", "3.0"),
                                                                          ("zip", "75001")]), TYPED_TOOLS)
    add("typed_first_tool_wins", "off", call_text("typed", [("s", "5")]), list(reversed(TYPED_TOOLS)))
    add("typed_untyped_entry", "off", call_text("untyped_entry", [("x", "5")]), TYPED_TOOLS)
    add("typed_noparams", "off", call_text("noparams", [("x", "5")]), TYPED_TOOLS)
    add("typed_tools_odd", "off", call_text("f", [("x", "5")]),
        [None, 5, "x", {"type": "function", "function": "f"}, {"type": "function", "function": {"name": "f",
                                                                                                "parameters": [1]}}])
    return cases


def random_value_text(rng):
    return rng.choice(RAW_VALUES + ["text with <think> and </think>", "x" * rng.randint(1, 50)])


def random_reply(rng, enc):
    parts = []
    prompt = rng.choice(["think", "think", "off", "off", "open", "none"])
    if prompt in ("open", "none") and rng.random() < 0.5:
        parts.append("<think>")
    if prompt == "think" or parts:
        parts.append(rng.choice(["", "Thinking.", "\nmulti\nline\n", "uses <think> words", "考える"]))
        if rng.random() < 0.95:
            parts.append("</think>")
    parts.append(rng.choice(["", "", "Answer.", "  padded  ", "\n\n", "text </think> more", "🙂"]))
    for _ in range(rng.choice([0, 0, 1, 1, 2, 3])):
        name = rng.choice(["get_weather", "typed", "f", "naïve fn"])
        r = rng.random()
        if r < 0.5:
            args = {k: random_value_text(rng) for k in rng.sample(["s", "i", "n", "b", "city", "days", "zip", "o"],
                                                                 rng.randint(0, 4))}
            parts.append(render_call(enc, name, args))
        elif r < 0.75:
            params = [(rng.choice(["s", "i", "n", "a", "days"]), random_value_text(rng))
                      for _ in range(rng.randint(0, 3))]
            parts.append(call_text(name, params, nl=rng.choice(["\n", "\n", "\r\n"])))
        elif r < 0.9:
            parts.append(render_call(enc, name, json.dumps({"q": random_value_text(rng), "n": rng.randint(-5, 5)})))
        else:
            parts.append(rng.choice(["<tool_call>broken</tool_call>", "<tool_call>\n<function=f>\n",
                                     call_text("f", [("a", "1")])[:-12]]))
        if rng.random() < 0.3:
            parts.append(rng.choice(["\n", " text between ", "\n\n"]))
    return prompt, "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--random", type=int, default=250)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    ref = Reference(args.ref)
    cases = handwritten(ref.enc)
    rng = random.Random(args.seed)
    for i in range(args.random):
        prompt, text = random_reply(rng, ref.enc)
        cases.append({"name": f"random_{i}", "prompt_tail": PROMPTS[prompt], "text": text,
                      "tools": TYPED_TOOLS if rng.random() < 0.5 else None})
    # Realistic prompt tails: the end of prompts the reference encoder renders.
    for i, (enable, effort) in enumerate([(None, None), (False, None), (True, "low"), (None, "off")]):
        prompt = "".join(s.text for s in ref.enc.Qwen4ChatEncoder(None).encode(
            [{"role": "user", "content": "Weather in Paris?"}], [TYPED_TOOLS[2]], add_generation_prompt=True,
            enable_thinking=enable, reasoning_effort=effort))
        reply = ("Weather needed.</think>" if not prompt.endswith("</think>") else "") + \
            "Checking." + render_call(ref.enc, "get_weather", {"city": "75001", "days": 3})
        cases.append({"name": f"encoder_prompt_{i}", "prompt_tail": prompt[-256:], "text": reply,
                      "tools": [TYPED_TOOLS[2]]})
    for case in cases:
        case["expected"] = ref.parse(case["prompt_tail"], case["text"], case["tools"])
    with open(args.out, "w", encoding="utf-8") as f:  # a case a line
        f.write("[\n" + ",\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n]\n")
    errors = sum("error" in c["expected"] for c in cases)
    print(f"{len(cases)} cases ({len(cases) - errors} parsed, {errors} refused by the reference) -> {args.out}; "
          f"detector cross-check: {ref.detector_agreed}/{ref.detector_checked} agree")


if __name__ == "__main__":
    main()
