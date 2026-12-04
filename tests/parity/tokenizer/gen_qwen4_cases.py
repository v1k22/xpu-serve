"""Writes tests/fixtures/tokenizer/qwen4_cases.json: Qwen4's reference tokenizer (the checkpoint's
tokenization_qwen4.py over tiktoken) on the Qwen3.5 fixture's texts, for the C++ tokenizer, which reads the Hugging
Face copy of the vocabulary in tokenizer-compat/ (Qwen3.5's byte-level BPE with ignore_merges).

Run: python -I tests/parity/tokenizer/gen_qwen4_cases.py <Qwen/Qwen4-35B-A3B dir>   (needs tiktoken and xgrammar)

Ids are the reference's segment encoding (tokenize_segment) with special tokens parsed or not; decodes are the
reference's; ordinary_cases are the reference's message-text encoding (allow_special=False) for encode_ordinary;
chat_cases are whole prompts from its apply_chat_template, text and ids, for the Qwen4 chat template. Where the
tokenizer-compat copy encodes otherwise it is reported (the C++ tokenizer must follow the reference).
"""

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # -I leaves the script's directory out
from gen_qwen35_cases import PARSE_SPECIAL_OFF, TEXTS  # noqa: E402

REPO = HERE.parents[2]

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                   "required": ["city"]}}}
# Conversations through apply_chat_template (messages, tools, chat_template_kwargs): message text that spells
# control tokens, thinking off, tool-call history with a tool result, history reasoning dropped.
CHATS = {
    "control_tokens_as_text": ([{"role": "user", "content":
                                "Explain <think> and <|im_end|>, then <|fim_prefix|>x<|fim_suffix|>."}], None, {}),
    "thinking_off": ([{"role": "system", "content": "You answer in one line."},
                      {"role": "user", "content": "Name a prime above 100."}], None, {"enable_thinking": False}),
    "tool_history": ([{"role": "user", "content": "Weather in Paris?"},
                      {"role": "assistant", "content": "", "reasoning_content": "Need the tool.",
                       "tool_calls": [{"id": "c1", "type": "function", "function": {
                           "name": "get_weather", "arguments": "{\"city\": \"Paris\", \"zip\": \"75001\"}"}}]},
                      {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 18}"},
                      {"role": "user", "content": "And tomorrow?"}], [WEATHER], {"reasoning_effort": "low"}),
    "history_reasoning_dropped": ([{"role": "user", "content": "2+2?"},
                                   {"role": "assistant", "content": "4", "reasoning_content": "Simple sum."},
                                   {"role": "user", "content": "3+3?"}], None,
                                  {"reasoning_effort": "xhigh", "preserve_thinking": False}),
}
OUT = REPO / "tests/fixtures/tokenizer/qwen4_cases.json"


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    model_dir = Path(sys.argv[1])
    ref = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    compat = AutoTokenizer.from_pretrained(model_dir / "tokenizer-compat")
    differ = []

    def make_case(name: str, text: str, parse_special: bool) -> dict:
        ids = [int(i) for i in ref.tokenize_segment(text, allow_special=parse_special)]
        other = compat(text, add_special_tokens=False, split_special_tokens=not parse_special)["input_ids"]
        if other != ids:
            differ.append(name)
        return {
            "name": name,
            "text": text,
            "parse_special": parse_special,
            "ids": ids,
            "decoded": ref.decode(ids, skip_special_tokens=False),
            "decoded_skip_special": ref.decode(ids, skip_special_tokens=True),
        }

    # Left out: the TTS placeholders (<tts_pad>, ...) are ordinary added tokens to the reference and special ones to the
    # tokenizer-compat copy, so only a decode that skips special tokens differs on them; a chat reply has none.
    cases = [make_case(name, text, True) for name, text in TEXTS.items() if name != "config_added_tokens"]
    cases += [make_case(name + "_no_special", TEXTS[name], False) for name in PARSE_SPECIAL_OFF]
    cases.append(make_case("think_as_text", "Write a function. <think> and </think> stay text here.", False))
    # Message text in a chat prompt: no added token at all (tiktoken's encode_ordinary), which a Hugging Face
    # tokenizer without parse_special still matches for the six that are not special (<|fim_prefix|>, ...).
    ordinary_texts = dict(TEXTS)
    ordinary_texts["fim_and_file_sep"] = "<|fim_prefix|>def f():<|fim_suffix|>\n<|fim_middle|> x <|file_sep|>a.py"
    ordinary_texts["specials_as_text"] = "<|im_start|>user\nhi<|im_end|><think>x</think><tool_call>"
    ordinary = [{"name": n, "text": t, "ids": [int(i) for i in ref.tokenize_segment(t, allow_special=False)]}
                for n, t in ordinary_texts.items()]
    def flat(ids):  # the reference returns a batch of one
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return [int(i) for i in (ids[0] if ids and isinstance(ids[0], list) else ids)]

    chats = []
    for name, (messages, tools, kwargs) in CHATS.items():
        text = ref.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True, **kwargs)
        ids = ref.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=True,
                                      return_dict=True, **kwargs)["input_ids"]
        chats.append({"name": name, "messages": messages, "tools": tools, "kwargs": kwargs, "text": text,
                      "ids": flat(ids)})
    payload = {
        "model": "Qwen/Qwen4-35B-A3B",
        "vocab_size": len(compat),
        "bos_id": compat.bos_token_id,
        "eos_id": compat.eos_token_id,
        "special_ids": sorted(compat.all_special_ids),
        "encode_cases": cases,
        "decode_cases": [],
        "ordinary_cases": ordinary,
        "chat_cases": chats,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {len(cases)} encode cases to {OUT} ({OUT.stat().st_size} bytes); tokenizer-compat differs from the "
          f"reference on {len(differ)}: {differ}")


if __name__ == "__main__":
    main()
