# 0038: Speculative decoding over prompts with images (Qwen3.5 family)

Status: **accepted**, done · 2026-11-28

## Context

Decision 0032 gave the Qwen3.5 family images and left two things for later: the MTP head drafted at one position a
token (the cache's) with the image token's embedding at an image's rows, where the target reads the image's encoder
rows at positions on three axes; and beside a block drafter (DFlash, DFlash 2, DSpine) the vision tower was not loaded,
so images were refused. The references disagree on the first: SGLang feeds the drafter the target's three-axis
positions, vLLM's current worker one position a token; both give it the image's encoder rows as embeddings. For block
drafters vLLM keeps the image's rows in the drafter's context (the target's hidden states of them) and reads the
cache's positions, one a token; the drafters were trained on text.

## Decision

- The engine hands a drafter what the target was fed (`spec::Fed`): each token's cache position, its rotary position
  and the row that replaced its embedding. A chain drafter keeps its own copy of a waiting pair's row (the encoder
  output need not outlive the request), and `ChainDrafting::prepare_draft` takes each pair's rotary position and row.
- The MTP head reads the target's inputs: each pair at the target's position of its row (on three axes), an image's
  token as its encoder row (`blocks::splice_media` in the draft program); chained drafts one position further on
  every axis. Its reference: hf_media_reference.py's `mtp_media_case`, built from transformers' own embeddings,
  placeholder mask and `get_rope_index`.
- Beside a block drafter the tower loads. The target's programs take each token's cache position too
  (`context_positions`, filled from `Model::prepare_positioned_inputs`'s new `start`), and the drafter's context keys
  are rotated by it, as its block's queries already were: vLLM's way.
- DSpine's later releases name their class `DSpineDraftModel` and their vocabulary `draft_vocab_size`: both are read
  (a vocabulary of the drafter's own is refused by name).

## Measured

Arc Pro B60, eight photos (food, a bee, people, cats, a receipt, a table, a street, a cartoon; at most 1,024 pixels a
side) and a text prompt, "Describe this image in detail", 256 tokens at temperature 0, thinking off.

MTP head, k = 3: drafts accepted over the photos.

| | target's inputs (this decision) | cache positions | image token's embedding | both (before) |
|---|---|---|---|---|
| Qwen3.5-4B (bf16 checkpoint at f16) | 0.552 | 0.552 | 0.552 | 0.548 |
| Qwen3.8-27B Q4_0 GGUF with its mmproj | 0.646 | 0.646 | 0.645 | 0.646 |

The outputs are the same in every column (drafts change how many tokens a verify keeps, never which). Decoding leans
on the target's hidden state of the last token far more than on what the head holds of the image, so the target's
inputs gain little over the old ones; they are kept because they are the head's inputs as trained, and the test
below holds them exactly. Prefill and decode speed are unchanged (Qwen3.5-4B, a 4,096-token prompt: 4,346 and 4,300
tok/s prefill with MTP, 120.1 and 120.3 tok/s decode, within run-to-run noise).

DFlash 2 (`z-lab/Qwen3.8-27B-DFlash2`, k = 7) over Qwen3.8-27B Q4_0 with its mmproj:

| drafter context positions | tokens a round over the photos | decode | text prompt |
|---|---|---|---|
| the cache's (this decision) | 3.26 | 39 to 62 tok/s | 2.69 a round |
| the target's first rotary axis | 1.16 | 15 to 18 tok/s | 2.69 a round |

DSpine (`tencent/Qwen3.8-27B-DSpine-b16`, k = 7) on the same file: 2.93 tokens a round over the photos, 33 to 60
tok/s, and 2.28 a round on the text prompt.

Parity against transformers fp32: on tiny dense and MoE checkpoints with the tower, the MTP head's logits after image
prompts at cosine 1 and its three chained drafts equal on cpu-ref and the GPU (the test fails with the cache's
positions, cosine 0.99982, or the token's embedding, 0.976); Qwen3.5-4B at f16 over four photos of up to 1,043 tokens:
MTP logits 0.99999, drafts equal. Tiny DFlash, DFlash 2 and DSpine drafters with image prompts: every draft the
reference's (z-lab's and DSpine's own code) on cpu-ref and the GPU; with the target's first rotary axis instead,
1 to 10 of 20.

## Consequences

- Images and `--spec dflash|dspine` work together for the Qwen3.5 family; SenseNova Loop still loads no tower.
- `Model::prepare_positioned_inputs` takes the cache position of the first token; a model reading only rotary
  positions ignores it.
- Gemma 4's assistant takes no image rows and needs none: it drafts from the last pair alone, a generated token and
  the target's hidden state of the token before, and reads the image through the target's KV (vLLM's Gemma 4 MTP
  embeds token ids alone too).
