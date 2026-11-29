# 0039: Gemma 4 assistants over images, and for 31B and 12B

Status: **accepted**, done · 2026-11-29

## Context

Gemma 4's assistants (`Gemma4AssistantForCausalLM`) draft with query-only layers over the target's KV. Google
released them for every size: E2B, E4B and 26B-A4B were served; 31B's (`gemma4_assistant`) and 12B's
(`gemma4_unified_assistant`, Gemma4UnifiedAssistantForCausalLM) were new, and Unsloth's repositories ship each as a
GGUF file (`MTP/mtp-*.gguf`, architecture `gemma4-assistant`). Nothing checked an assistant after an image prompt.
transformers 5.23, the reference, runs no Gemma 4 assistant: its `kv_sharing_modes` refuses a model whose every
layer reads shared KV (an assistant's layout), and a target without shared layers (26B-A4B, 31B, 12B) stores no KV
for one to read.

## Decision

- An assistant takes no image rows: it drafts from the last pair alone (a generated token and the target's state
  before it), and an image reaches it through the target's KV and that state, as in vLLM's Gemma 4 MTP, which
  embeds token ids alone.
- `gemma4_unified_assistant` loads as `gemma4_assistant` does (its text model, `gemma4_unified_text`, has
  `gemma4_text`'s layers); each kind over its own text model only.
- The assistant's sliding layers read the target's last sliding_window + 1 keys. transformers masks them so (a
  bidirectional sliding window over the target's keys, flipped), and our parity reference is transformers; our own
  attention gave the last sliding_window. The draft program declares the target's sliding slot that wide, so a slot
  that keeps its window alone (0037) keeps the extra key. vLLM's convention is likely a key fewer than ours was;
  at a window of 1,024 none of the three changes a draft measurably.
- The references (`hf_reference.patch_assistant_configs`, test-only) make transformers run one: an assistant's layers
  all reuse, and a target without shared layers stores its last layer of each kind, as its config's own comment
  says it should.

## Measured

Tiny 26B-A4B-like and 12B-like targets with tiny assistants, four image prompts: the assistant's logits at cosine 1
and its three chained drafts equal on cpu-ref and the GPU (with sliding_window keys, as before, cosine 0.58 to
0.99999 and most chained drafts different). Gemma 4 12B's assistant over its q8 pack at f16, against the original
in fp32: logits at 0.9994 to 0.99996, the drafts all equal.

Arc Pro B60, eight photos described in 256 tokens and a 6,741-token text prompt, k = 2, an i8 cache:

| | plain | with its assistant | tokens a round (photos / text) |
|---|---|---|---|
| 26B-A4B, UD-Q4_K_M with its mmproj | 63 to 66 tok/s | 84 to 102 tok/s | 2.47 / 2.63 |
| 31B, Q4_K_M with Unsloth's assistant file | 16.4 tok/s | 29 to 36 tok/s | 2.48 / 2.77 |
| 12B, q8 pack | 28 tok/s | 53 to 60 tok/s | 2.50 / 2.71 |
| 12B, Q4_K_M with Unsloth's assistant file | 37 tok/s | 70 to 81 tok/s | 2.55 / 2.74 |

The sliding layers keeping their window alone and keeping every key accept alike (2.47 and 2.48, 2.50 and 2.51, 2.55
and 2.54). At f32 with an f32 cache the output with the assistant is the plain output token for token (26B-A4B and
12B, ten prompts); at f16 with an i8 cache some depart from it at near ties (0038's measure: within 0.11 of a
log-probability in seven cases of eight).

## Consequences

- E2B's and E4B's assistants read one key more as well; their outputs are the target's either way.
- 31B Q4_K_M with its tower and assistant fits 49,152 tokens of context on a 24 GB card with an i8 cache.
