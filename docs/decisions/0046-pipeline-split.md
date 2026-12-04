# 0046: A model's layers split across devices (a pipeline)

Status: **accepted** for language models; tensor parallelism still to come · 2026-12-04

## Context

The B60 machine has two Arc Pro B60 cards of 24 GB. A model whose weights do not fit one card (a 40 GB GGUF quant of
a 35B mixture of experts, Gemma 4 31B or Qwen3.8-27B at q8) did not run at all: a session runs on one device. The
cheapest way to hold such a model is a pipeline: layers [0, k) on the first card, [k, N) on the second, the hidden
state handed from one card to the next once a step. Only one card works at a time, so this buys memory, not speed
(tensor parallelism, both cards working on every layer, is a separate and larger piece of work).

The engine talks to a `Session` (backend.h): `run`, `run_segments`, `num_cached`, `reset`, `use`, `truncate`,
`save_state` / `restore_state`, `copy_prefix`, `release_scratch`, `free_device_bytes`. Its programs (the step graph,
prefill and verify, a drafter's, the batch graph) share weights by name and state slots by label.

## Decision

- **A session per device behind one Session** (`src/backend/split/`, `split::compile`), so the engine, the models and
  the backends need no change. It is backend-neutral: cpu-ref sessions stand in for the devices in the tests.
- **Every program is cut by the layer labels the model code already sets** (`Graph::Scope "layers.<i>"`,
  `split::layer_of`): a node runs where its layer does; a node before a program's first layer node with that layer
  (the embedding, Gemma 4's per-layer inputs); a node between two layers with the one before it; a node after the
  last layer on the head's device (the final norm, the output layer, what a drafter reads of the target). A program
  without layer nodes (an MTP head's, a block drafter's, an assistant's) runs whole on the device that keeps the KV
  slots it reads (`KvRead`: the assistant reads the target's KV), else on the head's. Looped layers (SenseNova Loop,
  Inkling 2) run each pass where their layer is, so a loop across a cut crosses it once a pass.
- **A run of nodes on one device is a program of its own** (`split::Stage`, built by `Graph::part`): the values
  earlier stages computed become its inputs (named `Graph::cut_input`), whatever they are (the residual stream, the
  per-layer inputs every Gemma 4 layer reads, the states a block drafter reads from several layers): found from the
  graph, not named by the model. Leaves and values of weights alone (`Graph::weight_only`) are computed again
  wherever they are read, so no static value is handed over. Each stage keeps its slots (renumbered), its segments
  and min_tokens. A device's session compiles the stages it runs and uploads only the weights they read.
- **A step runs the stages in order**, each fed the program's host inputs it reads and the values handed on; a stage
  runs when it keeps state, gives an output asked for (`only`), or hands a value to a stage that runs. A failure undoes
  the steps of the stages that ran (their last step undone whole). `run_segments` runs each stage's segments as one
  step on its device. `num_cached` is the first stateful stage's; `truncate`, `save_state` / `restore_state` (one
  snapshot: a part of counts, then each stage's parts), `copy_prefix`, `use` and `reset` go to every stateful stage
  or session (truncate's to the stages with conv or recurrent state first: they are the ones that refuse a count).
- **Refused by name**: a value of a KV cache read on another device (Gemma 4's KV-shared layers read the cache of an
  earlier layer: those layers stay on one device, and the planner names the layers a device may start at), a slot
  or buffer two devices would hold, a program reading KV slots on two devices.
- **Where it is chosen**: `--devices GPU.0,GPU.1` on serve, run, bench and perplexity (`--device` unchanged; other
  kinds of model refuse `--devices` by name). By default the cuts leave the most room on the device with the least:
  per device the weights its stages read as the device stores them plus the KV cache of its layers at `--ctx` (and
  their conv and recurrent state), against its memory (`split::plan`, a DP over the cuts). `--split 3,1` (shares of
  the layers) or `--split-layers 20` set them. The head goes where its weights already are (an output layer tied to
  the embedding stays on the first device, and so does an MTP head that reads both), else after the last layer; the
  media encoders where the most room is left. Each device's session reserves its own KV cache and step memory for
  `--ctx` at load and refuses by name the context that does not fit it (`sycl: a context of ... does not fit GPU.1`).
- **The hand-over goes through the host**: a stage's outputs come back as host tensors and are the next stage's inputs,
  as the Session interface has it. A direct copy between the cards exists (one SYCL context of both devices, a USM
  copy from one card's memory to the other's) and is faster, but the backend keeps a context per device (in one
  context of both, large allocations failed at 14 to 18 GB of a 24 GB card), and on driver 25.44 a copy enqueued on
  the reading card's queue gives stale values (only the writing card's queue is right). Measured below; not used.

## Measured

Equality. cpu-ref, two and three cpu-ref sessions as the devices, against one session: every output of every program
bit for bit through prefill chunks, decode, a drafter's runs, verifies cut back, a snapshot restored, a prefix copied
to another sequence with its snapshot, steps of two sequences' segments and a reset, over a Qwen3.5 hybrid (conv,
gated delta and KV) with its MTP head and Gemma 4 E-series (per-layer inputs, KV-shared layers) with its assistant;
an engine over the split session gives the same tokens, rounds and reused prefixes, also with a block drafter
(`tests/unit/model/split_session.cpp`). The same on two Arc Pro B60s against one, at f32 and f16: bit for bit.

Qwen3.5-4B (bf16 checkpoint), one B60 against both (layers 0-12 and the tied head on GPU.0, 13-31 on GPU.1), a prompt
of 512 tokens in chunks of 256 and greedy steps: the logits are bit-identical at f16 and f32 over 64 steps, and so
are the greedy tokens.

| Qwen3.5-4B, B60 | one card | split, head on GPU.0 | split, head on GPU.1 |
|---|---|---|---|
| f16 decode (argmax alone) | 42.1 tok/s | 39.9 tok/s (+1.3 ms a step) | 40.6 tok/s (+0.8 ms a step) |
| f16 prompt of 512 | 4507 tok/s | 4119 tok/s (+10.7 ms) | 4297 tok/s (+5.0 ms) |
| f32 decode | 21.6 tok/s | 21.1 tok/s (+1.3 ms a step) | 21.2 tok/s (+0.8 ms a step) |
| f32 prompt of 512 | 1391 tok/s | 1294 tok/s (+27 ms) | 1348 tok/s (+12 ms) |

Gemma 4 E4B (Q8_0 GGUF, 42 layers of which the last 18 share the KV cache of layers 22 and 23; output layer tied):
the planner put layers 0-16 (f32: 0-15) and the head on GPU.0; logits bit-identical at f16 and f32 over 64 steps,
greedy tokens equal; decode 49.1 against 44.3 tok/s at f16 (+2.2 ms a step: two hand-overs, and the per-layer inputs
handed on with the residual stream), the prompt of 512 tokens 2727 against 2420 tok/s.

Qwen3.8-27B Q8_0 (`unsloth/Qwen3.8-27B-GGUF:Q8_0`, a 30 GB pack: more than one card holds) on both cards, layers
0-49 on GPU.0 and 50-63 with the head on GPU.1 (`--split-layers 50`: another server held about 10 GB of GPU.1),
`--ctx 8192`: GPU.0 held 20.6 GiB of weights, GPU.1 6.7 GiB. Served through `serve` and answered; `bench` gave a
prompt of 512 tokens at 759 tok/s and decode at 13.6 tok/s (128 tokens; six chat prompts alike, 13.6 tok/s), about
390 GB/s of weights read a token, near one B60's bandwidth: a split model decodes as one card holding it would. With
its MTP head (`--spec mtp`, `--split-layers 42`: the head and the MTP head on GPU.0) 32.5 tok/s over six chat prompts,
2.82 tokens a verify.

A hand-over costs about 0.5 to 0.8 ms of a decode step (the outputs' download and the next stage's uploads from
pageable host memory, each with a wait, and the next stage's launches no longer hidden behind the last one's work), and
2.5 to 6 ms of a 256-token chunk. The transport alone (a [T, 5120] f32 value, `xfer.cpp` outside the repo):

| rows | pageable host | pinned host | direct, the writer's queue |
|---|---|---|---|
| 1 (20 KB) | 252 us | 24 us | 12 us |
| 8 | 303 us | 115 us | 63 us |
| 512 (10 MB) | 7.3 ms | 6.7 ms | 4.0 ms |

## Consequences

- One device works at a time: a split model decodes at about the speed of one card holding it, less a hand-over or
  two a step. Overlapping the devices (a later stage of one request with an earlier stage of the next) is not done.
- The planner's bill is an estimate (weights as stored, the KV cache at `--ctx`); it does not see other processes on
  a card (Level Zero's free memory reports the whole card), and neither does the backend's own check, which leaves
  1/128 of a card to the driver: a card filled to within 1.3 GiB of that count lost the device
  (`UR_RESULT_ERROR_DEVICE_LOST`, at load once and mid-run once) where the same model with four more layers on the
  other card ran. A card shared with another server, or filled by hand with `--split-layers`, wants room to spare.
- Weights read on two devices are held twice (an output layer tied to the embedding when the head goes to the last
  device, which the planner avoids; an assistant reading the target's embedding beside the target's last layers).
- The devices' sessions compile one after another.
