# 0043: SmolVLA

Status: **accepted**, done · 2026-12-02

## Context

`lerobot/smolvla_base` is Hugging Face's small vision-language-action policy (LeRobot `smolvla`, 0.45 B, Apache-2.0):
SmolVLM2-500M's SigLIP tower and the first 16 of its 32 SmolLM2 layers as the prefix, and an action expert of the
same depth, 0.75 times as wide, that runs 10 flow steps over 50 action tokens. It is the second flow-matching policy
after π0.5 (docs/design-vla.md 1.2). What it needs that π0.5 did not:

- its pieces around the network are LeRobot's, as π0.5's are (the normalizer of the state and the actions, the
  processor files, the features), but its camera resize pads on the left and the top (vla_utils.py `resize_with_pad`)
  where openpi's centres, and its instruction gets a trailing newline (`smolvla_new_line_processor`);
- the tokenizer is SmolVLM2's, whose pre-tokenizer sets each digit apart (Hugging Face's `Digits`) before ByteLevel;
- the connector's pixel shuffle gathers 4 x 4 neighbouring patches into one of 64 tokens a camera;
- the attention masks are not one bidirectional block: the state's token is seen by no camera or prompt token but
  sees them all, and the action tokens are causal among themselves (`make_att_2d_masks` with an ar mask of ones);
- half the expert's layers do not attend to the action tokens at all: they cross-attend to the prefix through keys
  and values the expert projects from that layer's own (after RoPE), with the queries' positions from 0.

## Decision

- **A shared LeRobot module** (`src/models/lerobot/`): the normalizer, `read_processors` (LeRobot's own steps, a
  policy's steps through a callback), `parse_features`, `feature_order`, `fit_square` (centred and clamped for π0.5,
  left and top for SmolVLA). π0.5 moved onto it unchanged (its processor tests the same).
- **The model** (`src/models/smolvla/`): one static program per call shape, as π0.5's. The patches come in the pixel
  shuffle's order (each token's 16 consecutive) with the learned positions gathered in that order: the encoder
  treats tokens alone but for attention, which does not depend on the keys' order, so the shuffle is a reshape of the
  tower's output. The prefix runs its layers' attention twice: the cameras' and the prompt's rows with the state's key
  masked, the state's row with it visible (two key biases). The cross-attention layers' keys and values are projected
  once a call, outside the flow loop.
- **Causal step keys after a cache** (graph.h): `attention_after_cache` takes `causal`, query i seeing the cache's
  keys and the step's 0 to i. Both backends already computed causal attention with a key bias; only the graph's check
  and cpu-ref's refused the pair.
- **The VLM's dimensions** come from a table keyed by config.json's `vlm_model_name` (only SmolVLM2-500M-Video-
  Instruct, as π0.5's Gemma variants are a table), every weight's shape checked against them; the tokenizer is a
  companion file `-hf` takes from that repository.
- **Accepted as they are**: `empty_cameras` (LeRobot's masked padding images change nothing a valid token sees);
  refused by name: another attention mode, image special tokens, the ALOHA adaptations, a padded prefix, real-time
  chunking, fewer expert layers than VLM layers, another VLM.
- **Not done**: a q8 pack gains nothing (the expert's 720-wide matrices are not whole 64-value groups); the latency
  pass (TODO.md).

## Evidence

Against LeRobot 0.7.0's whole pipeline cast to fp32 (`tests/parity/policy/lerobot_reference.py`, which now takes
smolvla; the three cameras at 256 x 256, one camera, and cameras at 360 x 360 and 320 x 240), max |action
difference|: cpu-ref 1.4e-6; Arc Pro B60 2.3e-6 at f32, 8.1e-4 at f16; Arc B390 2.3e-6 and 8.2e-4; prompt ids equal.
LeRobot keeps SmolVLM2 in the checkpoint's bfloat16 unless cast: that run differs from fp32 by 0.022.

A call at f16, p50 of 20 (model_recipes.md): 1 / 2 / 3 cameras 45.8 / 59.3 / 72.5 ms on the B60, 54.3 / 71.9 /
91.7 ms on the B390. About 4,100 ops a call; the B60 spends 28 of its 62 device ms in the flow steps, launch-bound,
and the vision tower's attention (head_dim 64) runs at about 21 TFLOPS.
