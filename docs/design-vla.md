# Design: one serving platform for language, vision-language, robot-policy, world and audio models

Status: **approved** 2026-11-08 · first policy implemented and measured: π0.5 (`lerobot/pi05_base`, [section 6](#6-latency-measured-then-optimized))

xpu-serve started as an LLM / VLM engine. This document makes it a platform for every kind of model people now
deploy on Intel GPUs: language and vision-language models, robot policies (vision-language-action models, VLAs),
world models and, next, audio models. Part 1 analyzes what robot policies and world models are and what serving them
needs. Part 2 is the platform architecture (section 3) and the component changes (section 4). The guiding
requirement for robotics is **latency, not batching**: one robot, one observation, the action chunk back as fast and
as predictably as the hardware allows. There is no latency target until the models run: section 6 is a log of what
was measured and what each change bought.

---

## Part 1: Analysis

## 1. What these models are

```mermaid
flowchart LR
    subgraph P["Policy (VLA): observation -> actions"]
        direction TB
        O1["cameras + robot state + instruction"] --> V1["vision encoder + VLM backbone"]
        V1 --> H1["action head<br/>flow / diffusion steps, or action tokens"]
        H1 --> A1["action chunk [H, A]<br/>e.g. 50 steps x 32 joints"]
    end
    subgraph W["World model: (state, action) -> future"]
        direction TB
        O2["frames / latents + actions (+ text)"] --> D2["predictor<br/>video DiT, latent transformer"]
        D2 --> F2["future frames or latents"]
    end
    P -. "plan or evaluate with" .-> W
```

- A **policy** maps an observation to robot actions. A **VLA** is a policy built on a pretrained vision-language
  model: the VLM reads the cameras and the instruction, and an action head turns its features into motor commands.
  The robot runs the commands at its control rate, typically 10 to 50 Hz, and asks for a new chunk before the current
  one runs out.
- A **world model** predicts what happens next: future video frames (Cosmos-Predict), future latent features
  (V-JEPA 2-AC), or an interactive stream that reacts to actions frame by frame (Matrix-Game). Robots use them to
  plan (search over candidate actions), to evaluate policies, and to generate training data.
- Newer **world-action models** do both: they predict future observations and actions jointly. At inference they
  are served as policies with extra outputs.

### 1.1 How they differ from what we serve today

| | LLM / VLM (today) | VLA policy | World model |
|---|---|---|---|
| Request | text (+ images) | 1 to 3 camera images, state vector, instruction | frames or latents, action sequence, (text) |
| Response | text tokens, streamed | one float tensor: an action chunk `[H, A]` | frames or latents |
| Inner loop | autoregressive decode, 1 token per step | 1 pass over the prefix, then **K denoising steps** of a small action expert (flow / diffusion), or a few action tokens | K denoising steps of a large DiT, or a planner's rollouts |
| State across requests | KV cache, prefix reuse | none (each observation is new); optionally the previous chunk for smooth handoff | none, or a streaming KV over past frames (interactive models) |
| Shapes | dynamic (prompt, output length) | **static**: fixed cameras, resolution, prompt budget, horizon | static per configuration |
| Metric | tokens/s, time to first token | **end-to-end latency and its jitter (p99)** | seconds per clip (offline), or frames/s (interactive) |
| Batching | helps throughput | batch 1; batching would only add latency | batches *inside* one request (CFG, planner candidates) |
| Numerics | lossy is fine if accuracy holds | small action errors move a real arm: **exact by default** | lossy usually acceptable |

### 1.2 The models

Open-weight models we want to be able to serve (status as of 2026-11; release details from the cited pages).

| Model | Params | Vision / backbone | Action head | Per call | What it needs from us |
|---|---|---|---|---|---|
| **π0.5** (Physical Intelligence; LeRobot port) | ~3.6 B | SigLIP So400m/14 + PaliGemma Gemma 2B | Gemma 300M action expert, **flow matching**, timestep through adaptive RMSNorm; state written into the prompt as 256-bin tokens | 3 cams 224², 200 text tokens, chunk 50 x 32, **10 Euler steps** | SigLIP tower, LayerNorm, joint two-stream attention, key padding mask, flow loop |
| π0 | ~3.3 B | same | same expert; timestep mixed into action tokens, continuous state token | same | as π0.5 |
| π0-FAST | ~3 B | PaliGemma | **autoregressive** FAST tokens (DCT + BPE) | ~30 to 60 decode steps | our LLM decode loop + an action detokenizer |
| SmolVLA (Hugging Face) | ~0.45 B | SmolVLM2, truncated | flow expert, interleaved cross- and self-attention | chunk 50, 10 steps | pixel shuffle, cross-attention (served: decision 0043) |
| GR00T N1.6 / N1.7 (NVIDIA) | ~3 B | Cosmos-Reason-2B VLM | 32-layer **DiT**, flow matching, AdaLN; per-embodiment state/action MLPs | ~4 steps, horizon 8 to 16 | DiT block, AdaLN, embodiment selection |
| OpenVLA | 7 B | DINOv2 + SigLIP, Llama 2 | 7 autoregressive action tokens (256 bins) | 7 decode steps | LLM decode + bin detokenizer |
| OpenVLA-OFT | 7 B | same | parallel decoding, L1-regression MLP, chunks | 1 forward | bidirectional pass, MLP head |
| **World models** | | | | | |
| Cosmos-Predict2.5 (NVIDIA) | 2 B / 14 B | video VAE + reasoning-VLM text encoder | flow-matching **video DiT**; robot action-conditioned variant | tens of steps per clip (+ CFG) | Conv3d / GroupNorm / upsample (VAE), 3-D RoPE, AdaLN, cross-attention |
| V-JEPA 2 / 2.1-AC (Meta) | 1.2 B | ViT-g video encoder | latent action-conditioned predictor; planning by sampling (CEM) | hundreds of candidate rollouts | **batch axis** for candidates, block-causal frame mask |
| Matrix-Game 2.0 / 3.0 (Skywork) | 5 B (3.0) | causal video DiT (Wan-based) | few-step autoregressive frames with a **KV cache**, action per frame | streaming, per frame | stateful streaming session, causal VAE with conv state |

Takeaways:

1. **The flow-matching VLA is the dominant pattern** (π0, π0.5, SmolVLA, GR00T): a VLM prefix computed once per
   observation, then K cheap passes of a small action network that attends to the prefix. Designing for it first
   covers most of the field.
2. The **autoregressive VLAs** (π0-FAST, OpenVLA) are LLMs with an action detokenizer: our existing engine already
   runs them; they need a thin policy wrapper, not a new runtime.
3. **World models split three ways** (video generation, latent planning, interactive streaming) with very different
   needs: convolutions and big DiTs, intra-request batching, streaming state. They come after policies.

### 1.3 Anatomy of one π0.5 call

```mermaid
flowchart TB
    subgraph host["host"]
        I["3 camera images<br/>uint8, any size"] --> RP["resize with pad to 224², scale to [-1, 1],<br/>cut into 14x14 patches"]
        S["state [32] -> normalize (quantiles) -> 256 bins"] --> TXT["prompt: 'Task: ..., State: 12 200 ...;\nAction: '<br/>tokenize (PaliGemma), pad to 200"]
        N["noise [50, 32] (seeded)"]
    end
    subgraph dev["device: one static program"]
        RP --> SIG["SigLIP So400m x 3 images<br/>27 layers, 768 tokens, width 1152"]
        SIG --> PRJ["projector 1152 -> 2048"]
        TXT --> EMB["token embeddings x sqrt(2048)"]
        PRJ --> PFX["prefix: Gemma 2B, 18 layers<br/>968 tokens, bidirectional (padding masked)"]
        EMB --> PFX
        PFX -->|"K, V of every layer (computed once)"| EXP
        N --> EXP["action expert: Gemma 300M, 18 layers, 50 tokens<br/>attends to prefix K/V + itself<br/>timestep -> adaptive RMSNorm (scale, shift, gate)"]
        EXP -->|"velocity v"| EU["x <- x + dt * v   (t: 1 -> 0, dt = -1/10)"]
        EU -->|"repeat 10 times"| EXP
    end
    EU --> UN["unnormalize (quantiles), crop to the robot's action dims"] --> OUT["action chunk [50, A]"]
```

Approximate cost per call, and the speed-of-light (SOL) time on the Intel Arc Pro B60 discrete GPU. The B60 has
456 GB/s and 160 XMX engines. Intel rates it at 197 dense int8 TOPS; the ~98 TFLOPS f16 used here is half of that, a
third-party figure.

| Stage | Work | FLOPs | Weights read (f16) | Bound | SOL on B60 |
|---|---|---|---|---|---|
| Host preprocessing | 3 resizes, patchify, tokenize | — | — | CPU | 2 to 5 ms (parallelizable) |
| SigLIP x 3 | 768 tokens x 411 M params | 0.64 T | 0.8 GB | compute | ~6.5 ms |
| Prefix (Gemma 2B) | 968 tokens x 1.98 B params | 3.97 T | 4.0 GB | compute | ~40 ms |
| Action expert x 10 | 50 tokens x 311 M params, attention over 1018 keys | 0.38 T | 0.62 GB x 10 | **memory** | ~14 ms |
| **Total** | | **~5.0 T** | | | **~61 ms** |

Two different regimes inside one call: the prefix is a large compute-bound GEMM workload (like an LLM prefill), and
the denoising loop is ten small memory-bound passes (like ten decode steps of 50 tokens). Both must be fast.
Section 6 has the measured numbers.

### 1.4 The control loop: where latency matters

```mermaid
sequenceDiagram
    participant R as Robot (50 Hz)
    participant S as xpu-serve
    Note over R,S: synchronous: the robot stops while the server thinks
    R->>S: observation t0
    S-->>R: chunk A (after latency L)
    R->>R: execute chunk A (1 s at 50 Hz, 50 actions)
    Note over R,S: asynchronous with real-time chunking (RTC)
    R->>S: observation t1 (while chunk A still runs)
    Note right of S: the first d = L x 50 Hz actions of the new chunk<br/>will execute before it arrives:<br/>they are frozen to chunk A's and the rest is inpainted
    S-->>R: chunk B, continuous with A
```

- Synchronous execution pauses the robot for the whole inference time at every chunk boundary.
- With **asynchronous execution** the client asks for the next chunk while the current one runs. Latency then
  sets how stale the observation is and how many actions are committed in advance (`d`). Physical Intelligence's
  **real-time chunking** (RTC) makes the handoff smooth by freezing the first `d` actions to the previous chunk and
  inpainting the rest during denoising. It needs no retraining. LeRobot ships two variants: "guided" (needs a
  vector-Jacobian product of the expert) and "trained" (a hard prefix).
- So the server must offer: **low and predictable latency**; an optional **previous chunk and delay** on each
  request (RTC); a **"latest observation wins"** queue (a stale observation is worse than none); and timings per
  request, so the client can measure `d`.

### 1.5 Requirements

| # | Requirement | Why |
|---|---|---|
| R1 | Observation in (named cameras, state vector, instruction), action chunk out, through one request | the robot client's contract |
| R2 | Latency first: batch 1, static shapes, no allocation or recompilation in steady state, warm-up at load | the metric is p50 / p99 latency |
| R3 | Exact by default: f16 compute with f32 accumulation matching the f32 reference (action cosine >= 0.99999 on fixed noise), deterministic run to run; anything lossy is opt-in and measured | a real arm moves on the output |
| R4 | Model-specific preprocessing in C++: resize with pad, normalization statistics (identity, mean/std, min/max, quantiles), state-in-prompt, tokenizer | a serving binary with no Python; reproducible |
| R5 | Seeded, or client-supplied, noise | reproducibility, tests, debugging a robot run |
| R6 | RTC: optional previous chunk + delay per request (hard-prefix inpainting first) | smooth asynchronous control |
| R7 | Timing per stage in every response, plus a latency benchmark (p50 / p90 / p99 / max, per-stage breakdown) | latency is the product |
| R8 | One model kind does not leak into another: the LLM path stays as it is | clean design |
| R9 | World models: big-DiT step loops, convolutional VAEs, intra-request batch (CFG, planner candidates), streaming state | later phases, but the design must leave room |

---

## Part 2: Design

## 2. Principles

1. **A model kind is a first-class concept.** xpu-serve serves *language models* (with images: VLMs), *policies*,
   *world models* and, next, *audio models*. Each kind has its own interface, its own small runtime and its own API
   surface. They share everything below that: the graph IR, the backends, weights and packs, preprocessing and the
   shared blocks.
2. **A policy call is one static program.** The model code builds a single graph for the whole call, from
   pixels to actions. The denoising loop is unrolled and the prefix K/V is just a value that every step reads. The
   result: one memory plan, no host round-trips between steps, no session state to manage, and a graph that the
   backend can record once and replay for every request. World models, whose steps are big, use host loops over a
   step graph instead.
3. **Latency over throughput.** Batch 1, fixed shapes, everything allocated and compiled at load, a warm-up run
   before the server says ready, one device thread per GPU, and the latest observation wins when requests pile up.
4. **Exact by default, opt-in to anything else**, with the same parity discipline as language models: a reference
   generator outside the binary, fixtures, stage-by-stage checks, planted-bug controls.
5. **Reuse before adding.** SigLIP, Gemma layers, attention, norms, RoPE and MLPs are `models/common` blocks
   already or become blocks. A new policy family should be mostly a config parser plus a graph built from blocks,
   like a new language model is today.

## 3. Platform architecture

### 3.1 Layers

```mermaid
flowchart TB
    subgraph EDGE["protocol adapters (src/server, src/cli)"]
        OAI["OpenAI API<br/>chat, completions, models"]
        POLAPI["policy API<br/>/v1/policy/info, /act (+ WebSocket)"]
        WAPI["world API<br/>/v1/world/*"]
        AAPI["audio API<br/>/v1/audio/transcriptions, /speech"]
        OPS["ops: /health, /ready, /metrics"]
        CLI["CLI: serve | run | bench | act | convert | info"]
    end
    subgraph SVC["services: one per loaded model (src/service)"]
        S1["queueing and admission per kind<br/>LLM: FIFO + cancellation; policy: latest-wins slot;<br/>world: job queue; audio: stream sessions"]
        S2["one device thread per model, warm-up before ready,<br/>timeouts, metrics, structured logs"]
    end
    subgraph RT["runtimes: one per kind"]
        ENG["engine/ (language)<br/>prefill, decode, sampling, KV"]
        PR["policy/<br/>programs per call shape, RTC, timings"]
        WR["world/<br/>step loops, CFG, planners, streams"]
        AR["audio/<br/>frontends, decoders, streams"]
    end
    subgraph MOD["models/: config + weights -> graphs"]
        IFACE["kind interfaces: Model, Policy, WorldModel, AudioModel"]
        ARCH["architectures: gemma4, qwen3_5, pi05, ..."]
        BLK["common/blocks: attention, MLP, MoE, norms, RoPE,<br/>vision towers, adaptive norms, DiT blocks"]
    end
    subgraph CORE["core"]
        G["graph/ IR"]
        B["backend/: sycl (GPU), cpu-ref (oracle)"]
        IO["io/ (weights, packs), image/, audio/, tokenizer/, convert/"]
    end
    EDGE --> SVC --> RT --> MOD --> CORE
    RT --> B
```

| Layer | Owns | Knows nothing about |
|---|---|---|
| Protocol adapters | HTTP / WebSocket / CLI formats, request validation, error mapping | how a model computes |
| Services | one loaded model: its device thread, queue policy, admission, warm-up, readiness, metrics | wire formats |
| Runtimes | one kind's inference loop: prefill/decode, a policy program, a world model's step loop, an audio stream | HTTP, other kinds |
| Models | config parsing (refusals by name), the graphs of an architecture, host-side pre/post-processing | devices, queues |
| Blocks | math shared by architectures | checkpoint names |
| Graph IR | static op graphs with symbolic token / KV dims, state slots | models, devices |
| Backends | compiling and running a graph on a device: memory plans, kernels, fusions | models, kinds |

A new architecture is a folder under `models/` built from blocks; a new kind is an interface, a runtime, a service
and an adapter, nothing else changes. A new device is a backend.

### 3.2 Model kinds

| Kind | Input -> output | Inner loop | State across requests | Metric | Queue policy |
|---|---|---|---|---|---|
| Language (LLM, VLM) | text (+ images) -> text tokens, streamed | prefill, then decode steps | KV cache, prefix reuse | time to first token, tokens/s | FIFO, cancel on disconnect, batching later |
| Policy (VLA) | cameras + state + instruction -> action chunk | one static program (flow steps unrolled) | none (RTC: the previous chunk) | latency p50 / p99 | one slot, latest observation wins |
| World model | frames / latents + actions -> frames / latents | host loop over step graphs (CFG, planners) | streaming KV for interactive models | seconds per clip, or frames/s | job queue (offline), session (interactive) |
| Audio (next) | speech -> text (ASR); text -> speech (TTS); speech in a chat (audio LLM) | encoder + decoder steps; codec / vocoder for TTS | streaming encoder state | real-time factor, first-audio latency | stream sessions |

`model_kind(dir)` decides from the checkpoint's config (`model_type` for Hugging Face models, `type` for LeRobot
policies, later the world and audio layouts); `serve` mounts only that kind's API.

### 3.3 Production behaviour

- **Placement.** A process serves one model on one device by default. Multi-GPU boxes run one process per model
  and device (two robots on two B60s are two processes). A later multi-model process keeps one service per model,
  each with its own device thread; models never share a device thread, so a long LLM prefill cannot delay a policy
  call on another device.
- **Readiness.** Every service compiles its programs and runs a warm-up before `/ready` reports ready: kernels are
  compiled (JIT or ahead of time), oneMKL is initialized, memory is planned. Requests never pay first-run costs.
  For policies, warm-up covers every camera subset the deployment declares (or all of them) and the prompt lengths
  its instructions take (programs are per padded prompt length, in steps of 32 tokens).
- **Admission and backpressure.** Language models queue (bounded, `429` beyond); policies keep one pending slot
  where a newer observation replaces the queued one (a stale observation is worse than none); world-model jobs queue
  with a bound; audio streams are admitted while their real-time budget holds.
- **Failure handling.** Inputs are validated at the edge and refused by name (unknown camera, wrong state length,
  unsupported feature). A device error fails the request and marks the service unready until it recovers; the
  process does not limp on with a lost device.
- **Observability.** `/metrics` (Prometheus): request counts and latency histograms per kind and stage (prepare,
  device, finish for policies; prefill, decode for language models), queue depth, device memory. Every policy
  response also carries its own stage timings. Logs are structured (one line per request with its id and timings).
- **Reproducibility.** Seeds are explicit (policies return the seed they used; noise can be passed in), programs are
  deterministic run to run, and parity suites compare every model against its reference implementation.
- **Security.** Optional API key, no pickle or other code-carrying formats on the wire, request size limits.

## 4. Component changes

### 4.1 Graph IR (`src/graph`)

The IR stays a static op graph with symbolic `kT` / `kL`. What π0.5 needs:

| Change | Used by | Notes |
|---|---|---|
| `LayerNorm` op (with bias) | SigLIP, DiTs, most vision towers | today only RMSNorm |
| `Concat` op along an axis | prefix K/V + suffix K/V in the action expert; image + text embeddings | |
| Attention: optional **key mask** input `[L]` (valid / masked) | prompt padding to a fixed 200 tokens with static shapes | queries share one key mask, so one row covers bidirectional prefix + suffix |
| Attention: any head dim that is a multiple of 8 | SigLIP So400m has head dim 72 | today 16 to 512 from a fixed list |

Adaptive RMSNorm (`rms(x) * (1 + scale) + shift`, then a gated residual), the Euler update and RTC's frozen-prefix
blend are compositions of existing ops (`Mul`, `Add`, `Scale`, `Slice`). The timestep MLP depends only on `t`, so
the model folds it into per-step constants when it builds the graph.

Later, for world models: `Conv2d` / `Conv3d`, `GroupNorm`, nearest `Upsample`, 3-D RoPE (an axial RoPE with three
axes), block-causal attention masks, and a symbolic **batch dim `kB`** for intra-request batches (CFG, planner
candidates).

### 4.2 Shared blocks (`src/models/common`)

| Block | Built from | Reused by |
|---|---|---|
| `siglip_tower(spec, parts)`: patch embedding (a matmul over host-cut patches), learned positions, pre-LN encoder layers, optional pooling head | LayerNorm, attention (non-causal), GELU MLP | π0, π0.5, SmolVLA, PaliGemma-style VLMs |
| `gemma_layer(...)`: RMSNorm(1 + w), MQA / GQA attention, GeGLU | existing `attention`, `gated_mlp`, `rms_norm_one_plus` | PaliGemma backbone, π0 / π0.5 expert |
| `adaptive_rms_norm(x, scale, shift)` + `gated_residual` | RmsNorm, Mul, Add | π0.5 expert, DiT heads (AdaLN is the LayerNorm twin) |
| `joint_attention(prefix_kv, suffix, ...)`: queries of one stream over the K/V of both | Concat, attention with key mask | every "VLM + action expert" model |
| `flow_euler(x, v, dt)` and `rtc_blend(x, frozen, mask)` | Scale, Add, Mul | every flow-matching policy |

### 4.3 Models (`src/models`)

A policy interface next to the existing `Model` (which stays the language-model interface):

```cpp
// models/policy.h (as implemented)
struct CameraSpec { std::string name; int64_t height, width; };
struct PolicySpec {                 // what a client sends and gets back (GET /v1/policy/info)
    std::string id, arch;
    std::vector<CameraSpec> cameras;
    int64_t state_dim, action_dim, horizon, noise_dim;
    int denoise_steps;
};
struct Observation {                // any non-empty subset of the cameras
    std::vector<std::pair<std::string, image::Image>> cameras;
    std::vector<float> state;
    std::string instruction;
};
class Policy {
public:
    virtual const PolicySpec& spec() const = 0;
    virtual const WeightStore& weights() const = 0;
    // One static program per call shape: these cameras (ascending spec indices), this many flow steps.
    virtual graph::Graph build(const std::vector<int>& cameras, int steps) const = 0;
    virtual std::string prompt(const Observation& obs) const = 0;   // the runtime tokenizes it
    virtual int32_t prompt_bos() const = 0;
    virtual void prepare(const Observation& obs, const std::vector<int>& cameras, std::span<const int32_t> prompt_ids,
                         const HostTensor& noise, int steps, TensorMap& inputs) const = 0;
    virtual HostTensor finish(const TensorMap& outputs) const = 0;  // [horizon, action_dim], robot units
};
ModelKind model_kind(const std::filesystem::path& dir);            // Language or Policy (later World, Audio)
std::unique_ptr<Policy> load_policy(const std::filesystem::path& dir);
```

- `models/pi05/` holds `pi05_config.cpp` (LeRobot `config.json`, `policy_preprocessor.json` /
  `policy_postprocessor.json` and their normalization stats; refusals by name), `pi05_policy.cpp` (the graph, built
  from blocks) and `pi05_inputs.cpp` (the prompt format with state bins, the patches). π0 would sit next to it and
  share most of it.
- Normalization (`identity | mean_std | min_max | quantiles` per feature, from the checkpoint's stats) is generic
  and lives in `policy/normalize.{h,cpp}`. Resize-with-pad, the torch-exact variant LeRobot uses, joins `image/`.
- **Autoregressive policies** (π0-FAST, OpenVLA) implement `Policy` on top of a language model: `build()` returns
  nothing new, the runner calls the LLM engine's prefill and decode with constrained sampling, and `finish()`
  detokenizes (bins or FAST's inverse DCT). That is a later phase; the interface allows it.

### 4.4 Policy runtime (`src/policy`, new)

```mermaid
flowchart LR
    REQ["request<br/>Observation + options"] --> Q["slot: latest wins<br/>(a newer observation replaces a queued one)"]
    Q --> T["device thread (one per GPU)"]
    T --> PRE["Policy::prepare<br/>(host, threads per camera)"]
    PRE --> RUN["Session::run(program)<br/>one static graph"]
    RUN --> FIN["Policy::finish"]
    FIN --> RES["ActionChunk + timings<br/>{preprocess, device, postprocess, total} ms"]
```

- `PolicyRunner`: owns the `Policy`, one compiled `Session` per `PolicyOptions` (usually one), the noise generator
  (Philox, seeded per request or per session) and the warm-up. `act(obs, options) -> ActionChunk`.
- `PolicyService`: a device thread and a one-slot queue with **latest-wins** (configurable to FIFO). The server
  talks to it, the same way the OpenAI server talks to `EngineService`.
- Timings come from host clocks around each stage and device timestamps inside the program. They are returned with
  every chunk.
- RTC: a request may carry `previous_actions` and `delay` (actions already committed). The runner turns them into
  the program's frozen-prefix inputs ("trained"-style hard prefix). Guided RTC needs a backward pass through the
  expert and is not planned.
- Nothing here knows about π0.5: the runtime sees `Policy`, `Session` and tensors.

### 4.5 Backends (`src/backend`)

The interface barely changes. A policy program is a stateless graph, like today's vision encoders. What changes is
how fast a static graph runs:

| Change | Expected effect | Status |
|---|---|---|
| **Record and replay**: plan once per shape, then record the program into a SYCL command graph (`sycl_ext_oneapi_graph`) and replay it per request | removes per-op host launch cost: a π0.5 program is ~5,000 ops (the expert alone is 10 steps x 18 layers), so a few µs each adds up to an estimated 15 to 25 ms | new; oneMKL calls inside a recording must be verified, with our own XMX GEMM as the fallback |
| **f16 activations** for GEMM-heavy regions (today activations are f32 and each GEMM input is converted to f16) | less memory traffic and no conversion kernels in the prefix | new backend mode, measured per model |
| GEMM shapes: M ≈ 768 to 968 (SigLIP, prefix) compute-bound; **M = 50** (expert) memory-bound | prefix near XMX peak; expert at bandwidth (split-K / weight-streaming kernel) | profile first: oneMKL, then custom kernels where it falls short |
| Fusions: QKV in one weight (concatenated at load), adaptive norm + modulation, residual + norm | fewer kernels and less activation traffic | uses the existing fusion pass |
| Attention: SigLIP head dim 72; bidirectional prefix with a key mask; expert queries over 1,018 keys | correct first, then fast | |
| Pinned host buffers for inputs and outputs, one host sync per request, optional spin-wait on completion | trims host overhead and wake-up jitter | |
| Determinism: one kernel choice per shape, ordered reductions (no atomics in split-K) | bit-identical repeats | test-enforced |

cpu-ref gets the new ops (LayerNorm, Concat, key mask, any head dim) and stays the f32 oracle.

### 4.6 Server and protocol (`src/server`)

| Endpoint | Body | Notes |
|---|---|---|
| `GET /v1/policy/info` | — | the `PolicySpec`: cameras (names, sizes), state and action dims, horizon, steps |
| `POST /v1/policy/act` | JSON (images base64 PNG / JPEG, or raw uint8 arrays) **or** msgpack with raw tensors (`Content-Type: application/msgpack`) | returns `{actions: [[...]], timing: {...}, seed}`; msgpack avoids base64 for 3 x 150 KB of pixels |
| `GET /v1/policy/ws` (proposed) | WebSocket, msgpack frames, **openpi policy-server protocol** | existing openpi clients and robot drivers connect unchanged; keeps one connection per robot |

Example request (JSON form):

```json
{
  "cameras": {"base_0_rgb": "<base64 PNG>", "left_wrist_0_rgb": "...", "right_wrist_0_rgb": "..."},
  "state": [0.12, -0.40, "...32 values"],
  "instruction": "pick up the red cup",
  "seed": 7,
  "previous_actions": [["...", "..."]], "delay": 5
}
```

Request validation fails by name: an unknown camera, a wrong state length, a missing instruction. LeRobot's async
inference speaks gRPC with pickled objects; we will not accept pickle (it executes code). The JSON or msgpack forms
cover its use, and a small client adapter can live outside the repo.

### 4.7 CLI (`src/cli`)

- `xpu-serve serve <policy-dir>` mounts the policy API, warms up, then prints ready.
- `xpu-serve bench <policy-dir> --steps 10` reports latency over N runs on synthetic or recorded observations:
  p50 / p90 / p99 / max, jitter, and the per-stage breakdown. This is the number for the first π0.5 milestone (3
  cameras 224², 10 steps, f16).
- `xpu-serve act <policy-dir> --image base=a.png,... --state ... --instruction ...` runs one call and prints the
  chunk, for debugging.

### 4.8 Convert and packs

LeRobot checkpoints are f32 (π0.5 base: 14.5 GB). They load as they are, and the backend uploads f16. `convert`
gains `--dtype f16` (no quantization) to write a 7 GB policy pack: faster loads, half the disk. The pack also carries
the policy's processor configs and stats. Quantized policies (q8 first) are opt-in and gated on action error, never
the default.

### 4.9 Tests

| Test | Against | Gate |
|---|---|---|
| Op tests: LayerNorm, Concat, attention key mask, head dim 72 (cpu-ref + device) | fp64 references | existing tolerances, planted-bug controls |
| Policy parity, stage by stage: patches, SigLIP output, prefix hidden states (layers 0 / 9 / 17), the velocity at each step, final actions | `tests/parity/policy/lerobot_reference.py`: LeRobot in f32 on CPU, fixed observation and noise, run outside the binary | cpu-ref ~1e-5; device f16 action cosine >= 0.99999 |
| Preprocessing: resize-with-pad, quantile normalization, prompt string and token ids | LeRobot's processors on the same inputs | exact |
| Determinism: the same request twice | itself | bit-identical actions |
| RTC: frozen actions come back as given; the rest are continuous with them | analytic | exact on the frozen part |
| Server: `/info`, `/act` (JSON and msgpack), refusals by name, latest-wins | fake `PolicyService` | |
| Latency: `bench` numbers in the PR and the decision record | — | reported (not asserted in CI) |

### 4.10 What does not change

The language-model engine, scheduler, chat, tokenizer and OpenAI server stay as they are. The graph IR keeps its
model: no control flow, no dynamic dispatch. The backend interface (`compile`, `run`) stays. Packs keep their
format.

## 5. Project structure after the change

```
src/
  graph/            + LayerNorm, Concat, attention key mask, any head dim (later: conv, group norm, kB)
  backend/          + record / replay, f16 activations, GEMM paths for the policy shapes
  models/
    model.h         language models (unchanged)
    policy.h        Policy, PolicySpec, Observation          (new)
    registry.cpp    load_model / load_policy: one place that knows every architecture
    common/         + siglip_tower, gemma_layer, adaptive_rms_norm, joint_attention, flow_euler, rtc_blend
    gemma4/ qwen3_5/
    pi05/           config, graph, inputs                     (new)
  policy/           PolicyRunner, PolicyService, normalize    (new)
  world/            world-model runtime: step loops, planners, streams   (later)
  audio/            audio decoding, resampling, log-mel; audio runtime   (later)
  engine/           LLM runtime (unchanged)
  image/            + resize_with_pad
  server/           + policy_handlers, msgpack codec (+ WebSocket)
  cli/              + act; bench and serve understand policies
tests/
  unit/model/policy_parity.cpp, unit/policy/*, unit/server/policy_*
  parity/policy/lerobot_reference.py
docs/decisions/0011-policy-runtime.md (after review)
```

## 6. Latency: measured, then optimized

No target was set in advance: the first measurement sets the baseline, a profile says where the time goes, and each
change is kept only if it pays and leaves the parity gates green. Setting: π0.5 base, 224x224 cameras, 10 flow steps,
f16, Intel Panther Lake (Arc B390 iGPU), steady state after warm-up (`xpu-serve bench`, 10 runs, p50; p90 within
1 % of p50 in every run so far).

| Change | 3 cameras | 2 cameras | 1 camera | Accuracy vs LeRobot f32 (max action error, 3 / 1 cameras) |
|---|---|---|---|---|
| First correct version (oneMKL GEMMs, per-op launches) | 428.5 ms | 325.9 ms | 253.7 ms | 1.1e-3 / 5.1e-4 |
| f16 GEMM inputs written by their producers; norm + shift and gated-residual fusions; no attention unpack with one KV head | 380.3 ms | | 227.1 ms | 1.1e-3 / 5.7e-4 |
| Attention operands in f16 (projections and RoPE write f16; the attention GEMMs run on the matrix engines instead of in f32) | 343.1 ms | | 213.7 ms | 5.4e-4 / 5.8e-4 |
| GeGLU gate / up in f16; bias folded into GELU and into residual adds; SigLIP attention batched across cameras | 326.3 ms | 253.5 ms | 202.8 ms | 1.8e-3 / 7.5e-4 |
| Fused flash attention on the matrix engines (head_dim up to 128: SigLIP); Concat as one copy kernel | 311.9 ms | 244.8 ms | 196.8 ms | parity gates green |
| SigLIP attention per camera on row views (no transposes; the fused kernel is faster per camera than batched) | 302.2 ms | 237.1 ms | 197.0 ms | 5.2e-6 / 1.5e-6 cpu-ref f32; gates green |
| GELU (tanh) through the hardware exponential instead of `sycl::tanh` (the GeGLU product is a large pass) | 298.8 ms | 233.0 ms | 194.0 ms | gates green |
| The prompt padded to the next multiple of 32 tokens instead of 200 (pads are masked and never read: the same actions) | 285.3 ms | 226.3 ms | 189.4 ms | 5.2e-6 / 1.5e-6 cpu-ref f32 (prompt of 137 tokens); gates green |
| GEMM-path attention reads q in place with one KV head (the pack was a copy: the prefix and the expert are MQA) | 279.9 ms | 222.0 ms | 185.3 ms | gates green |
| No queue barriers around oneMKL calls (the in-order queue orders them; a barrier between busy kernels stalls the GPU ~50 us) | 243.9 ms | 191.2 ms | 158.8 ms | gates green; device suites 3x on both GPUs |

Opt-in, lossy: `xpu-serve convert --quant q8` quantizes the weights of bandwidth-bound matmuls (one rule for every
model; for π0.5 it picks the action expert's, 50 rows per flow step): 230.6 ms (3 cameras) and 149.6 ms (1 camera)
against 245.0 and 159.1 for f16 in the same session, actions within cosine 0.99999 of LeRobot (max error 9.5e-3).
q4 runs at 227.3 ms but misses the 0.999 gate (cosine 0.9975 to 0.9985).

Where the time goes now (per-op profile, ops run one at a time, which overstates small ops): the prefix MLP GEMMs
(~85 ms: gate / up near 50 TFLOPS, down near 30), the expert's GEMMs (~80 ms; they re-read ~620 MB of f16 weights
per flow step, a memory floor near 60 ms), attention (~45 ms: SigLIP ~5 ms in the fused kernel, the prefix and the
expert on oneMKL GEMMs) and the remaining elementwise passes (residual adds, the GeGLU product, RoPE, the expert's
K / V concat: bandwidth-bound).

The fused attention kernel keeps scores in registers and reads K and V tiles with 2D block loads. At head_dim 256
(the prefix and the expert) a sub-group's accumulators for 8 query rows fill its registers, so each K / V tile it
loads feeds one matrix instruction: load-bound, it only matched oneMKL end to end, and those shapes stay on GEMMs.
Next steps: a device-timestamp profile, the down projection's GEMM, the expert's K / V in place, gate and up in one
GEMM, record / replay of the program; a quantized-weight GEMM that reaches the weight's bandwidth at 50 rows (q8 is
opt-in today and gains 6 %, below).

Missing cameras cost nothing: the program for a camera subset contains only those cameras, and its result equals
LeRobot's padded, masked cameras (the 1-camera parity case checks it). Prompt padding costs little: LeRobot pads every
prompt to 200 tokens, which are masked out as keys and never read; a program reads the prompt padded to the next
multiple of 32 instead (the same actions), so prompts of nearby lengths share a program.

Two GPUs in one box serve two robots, one per GPU. Splitting one call across two GPUs (tensor-parallel prefix) is out
of scope until the single-GPU path is tuned: PCIe all-reduces at every layer would eat most of the gain.

### 6.1 Second pass (2026-11-11)

Experiments on the Arc Pro B60, then measured on another Arc B390 laptop than the first pass's (there the first
pass's code takes 227.4 ms at 3 cameras); `bench`, 12 to 20 runs, p50, medians of three to five launches. On the
laptop a pause of 40 s separates the runs (see "Sustained load" below). The Arc Pro B60 drifts about 1 ms between
sessions, so its column gives each change against the step before in one session, and the first and last rows the
absolute times. No change alters the model: the actions match LeRobot as before (cpu-ref f32 max error 4.9e-6; GPU
f16 6.4e-4 on the Arc B390, 1.1e-3 on the Arc Pro B60).

| Change | Arc B390, 3 cameras | Arc Pro B60, 3 cameras |
|---|---|---|
| Start: the first pass and its fusions | 227.4 ms | 124.0 ms |
| The last prefix layer stops at its keys and values (its attention and output projection fed nothing); a single KV head takes oneMKL's plain GEMM instead of a batch of one | 225.4 | -3.3 |
| On an integrated GPU the GEMM-path attention runs in chunks of queries whose scores and probabilities fit 4 MiB, so they stay in the GPU's cache between the three launches (41 MB a prefix layer went through system memory) | 221.3 | (one chunk) |
| SigLIP's biases where they cost no pass over the tokens: the key bias dropped (the softmax cancels it), the value bias folded into the output projection's (W_o b_v), the residual stream's biases added by the layer norms, so each residual update is one GEMM into the stream | 219.2 | -2.8 |
| RoPE computes an angle's cosine and sine once per token and pair (it did per element and head, behind 64-bit divisions) | (with the next row) | -2.8 |
| The cameras attend in one launch (attention within blocks of tokens; the fused kernel's sub-groups walk their keys in sequence, so one camera took as long as three) | **215.2** | -2.0: **114.7 ms** |

With the q8 action expert (`convert --quant q8`), on the same machines:

| Change | Arc B390 | Arc Pro B60 |
|---|---|---|
| Start | 216.9 ms | 131.2 ms (dequantize + GEMM at 50 rows) |
| quant_gemm (9 to 64 rows) loads 64 bytes of codes a lane and 32 rows of x a load, builds B a slice at a time, and takes one feature tile past 32 rows (q4 spilled at 7 row tiles); used up to 64 rows on discrete cards too | 212.8 | 123.1 |
| The lossless changes above, down to the vision biases | 207.0 | 120.3 |
| Quantized matmuls of one x share a launch (q, k and v; gate and up): 7 launches a layer and flow step become 4 | 203.7 | 117.5 |
| RoPE and the cameras' one launch | **198.0** | **113.1** |

2 and 1 cameras, f16 / q8: 174.0 / 157.6 and 146.0 / 130.9 ms on the Arc B390, 100.6 / 99.3 and 77.1 / 75.7 ms on the
Arc Pro B60.

Where the time goes on the Arc B390 (f16, 3 cameras, at 225 ms): vision and prefix 64 %, the action expert 36 %
(8.1 ms a flow step). The machine is bound by what moves through its memory: a call's time is close to bytes moved /
105 GB/s plus flops / 61 TFLOPS, and the f16 weights alone are 10.7 GB a call (102 ms). The expert's GEMMs already
run at that floor, which is why its q8 weights pay there (half the bytes) and hardly on the Arc Pro B60, where a
launch's fixed cost is what counts.

Tried and dropped: the prefix's gated MLP in column blocks (gate, up, product and down per 2,048 to 8,192 of the
16,384 intermediate columns, so the intermediates would stay in the cache: 5.5 ms slower on the Arc B390, the
mid-size GEMMs lose more than the cached products save); the expert's keys and values made in place in one buffer
with the prefix's (two GEMM launches fewer per attention, within noise on both GPUs); the few-row kernel's scales
loaded eight groups at a time (no gain, and two feature tiles then spilled at 7 row tiles) and its small-register
variant (half the fixed launch cost alone, nothing end to end).

Sustained load. The laptop's long-term power limit sets in after about 40 s of back-to-back calls (package power
45 W to 25 W, GPU clock 2.5 to 1.55 GHz). Past it, over the last 150 of 700 calls, a call takes 264.5 ms at f16
(274.3 before this pass) and 267.0 ms with the q8 expert (277.9): at the lower clock the q8 kernels' arithmetic
costs what their smaller weights save. The numbers above are the state before the limit, which a robot calling with
pauses stays in; a duty cycle near 100 % does not, on this laptop's power settings.

Next: the prefix MLP's intermediates (gate and up each write 30 MB that the product reads back: a GEMM that
multiplies them in registers would save about a fifth of the prefix), the down projection (30 TFLOPS against 49 for
gate and up), attention at head_dim 256 without scores in memory, and the fixed cost of a few-row launch.

### 6.3 Third pass (2026-11-30)

On the first pass's laptop (ptl-86), pi05_libero_finetuned_v044 (the same network as π0.5 base, a 47-token prompt
padded to 64), f16, 3 cameras, 10 flow steps; `bench`, p50 of 10 runs after a cool-down, GPU at 2.5 GHz throughout.
The ops are timed on the device with `XS_SYCL_TIMELINE` (`tools/sycl_timeline.py`), the action expert's share by the
slope of 1, 5 and 10 flow steps. Every change keeps the device suites and the parity gates green.

| Change | 3 cameras |
|---|---|
| Start: compute runtime 26.44 (IGC 2.43.9), installed on 2026-11-24 | 271.3 ms |
| The flash kernel's loops over its tiles unrolled in the source: IGC 2.43 had left its arrays of accumulators in private memory where the loops stayed rolled (MT = 2, SigLIP's head_dim 72: its attention 6.6 ms a call became 57.9). On 26.35 the same binary already took 219.8 | 219.6 |
| Attention of one KV head at head_dim 256 (the prefix and the expert: eight query heads share it) as one kernel over all T * 8 query rows (`mqa_attention`): K tiles the A operand of S^T = K Q^T, Q staged once in local memory, each sub-group a quarter of the head's columns so a V tile feeds four DPAS; with the expert's 50 rows the keys are split between work-groups. The prefix's attention 0.64 to 0.27 ms a layer, the expert's about 55 to 25 us | 208.2 |
| The prefix MLP's gate and up as one GEMM pair whose epilogue writes gelu_tanh(gate) * up (`geglu_gemm`, weights packed once in the DPAS B order, gate and up tiles side by side): 3.10 to 2.11 ms a layer, 54 TFLOPS against oneMKL's 46 and the product pass | 192.4 |
| Attention writes f16 where those kernels run and a GEMM reads it: the output projection's conversions go | 190.8 |
| SigLIP's attention (blocks of 256 tokens, 16 heads of 72) in its own kernel (`block_attention_d72`): a work-group per image and head stages the image's K and V in local memory in one burst, its 16 sub-groups then read every tile from there (the flash kernel's sub-groups waited out each K / V load in turn): 194 to 40 us a layer with its inputs in the cache, 246 to about 110 from memory | 186.6 |
| Packed GEMMs (`packed_gemm`): weights packed once in the DPAS B order, 48-row sub-group tiles streaming them through L1, the epilogue fused (a bias, GELU, the residual add) and q, k, v of one x in one launch. SigLIP's q, k, v 228 to 156 us a layer, fc1 with its GELU 264 to 178, the output projection 80 to 50; the prefix's q, k, v 264 to 176. Only shapes that need no K split (the same sums in the same order every run): the prefix's down projection, SigLIP's fc2 and the prefix's output projection stay on oneMKL | 179.3 |
| The expert's 50-row matmuls on few-row kernels (`few_gemm_*`) over weights packed in their streaming order: q, k, v in one launch (each output its own dtype), the output and down projections with the gated residual h + g * acc in the epilogue, gate and up with the GeGLU: a layer 10 launches to 4, 363 to 332 us | 174.7 |

With the q8 expert (`convert --quant q8`): 160.0 ms. 2 and 1 cameras at f16: 151.2 and 130.0 ms. On the Arc Pro B60
the same changes take a 3-camera call from 116.7 to 101.3 ms (2 cameras 95.6 to 83.8, 1 camera 74.4 to 66.3; q8
101.6): its matmuls of few rows cost what a launch costs there, so the few-row kernels change little.

Where the time goes now: vision about 30 ms (floor 13.5), the prefix about 71 (65.6), the expert 7.3 ms a flow step
(5.5 of it streaming its weights). Held back: a K split for the shapes left on oneMKL that stays deterministic (each
range adds its partial sums in K order, waiting on a per-tile counter for its turn): about 1.2 ms (SigLIP fc2 220 to
184 us), not worth work-groups that wait on each other. Tried and dropped: the down projection's GEMM writing f16 and the residual added
apart (the same time); quant_gemm's few-row kernel over f16 weights for the expert (6.5 ms slower: it streams 91 GB/s
where oneMKL's GEMMs reach 103, faster only on the down projection); recording the call as a command graph (a launch
costs about 1 us here, and the host submits a call in 21 ms of the device's 190).

## 7. World models (later phases)

They plug into the same structure as a third kind: `models/world_model.h` (interface), `world/` (runtime) and
`/v1/world/*` (API).

| Class | Example | Runtime shape | New pieces |
|---|---|---|---|
| Video generation | Cosmos-Predict2.5 (2 B / 14 B), action-conditioned variant | encode context (VAE encoder, text encoder), host loop of K DiT steps (+ CFG), VAE decode | Conv2d / Conv3d, GroupNorm, Upsample, 3-D RoPE, AdaLN; a host step loop; seconds per clip, so throughput and memory matter more than latency |
| Latent planning | V-JEPA 2-AC | encoder once; planner (CEM) runs the predictor on N candidate action sequences per iteration | **batch dim `kB`** (candidates are one batched call), block-causal frame masks; the planner loop on the host |
| Interactive streaming | Matrix-Game 2.0 / 3.0 | a stateful session: each action yields the next frame chunk (few denoise steps over a KV cache of past frames), causal VAE decode with conv state | maps onto today's KV slots and conv-state slots; a streaming API (WebSocket); per-frame latency, the policy runtime's discipline |

I propose V-JEPA 2-AC or Matrix-Game as the first world model. Both are latency-shaped and reuse most of the
policy work. Cosmos-Predict needs the most new ops (the VAE) and is an offline workload.

### 7.1 Audio models (next)

| Class | Examples (open weights) | Runtime shape | New pieces |
|---|---|---|---|
| Speech recognition | Whisper-style encoder-decoders, Parakeet / Canary-style CTC / transducer models | log-mel frontend, conv + transformer encoder once per window, a decoder loop (the language engine's) | `audio/` (decode, resample, log-mel on the host), Conv1d, streaming encoder state for live audio |
| Speech synthesis | codec-token TTS (text -> discrete audio tokens -> codec decoder) | an LLM-style token loop, then a convolutional codec / vocoder | codec decoders (ConvTranspose1d, Snake / GELU blocks), streaming output (first audio before the last token) |
| Audio in a chat | omni models (an audio encoder in front of an LLM) | the VLM pattern with audio instead of images | an audio encoder graph, placeholder tokens like images |

Audio is a kind of its own (`AudioModel`, `audio/`, `/v1/audio/*`), with the language runtime reused for the token
loops. The metric is real time: first audio out and the real-time factor of a stream.

## 8. Decisions (reviewed 2026-11-08)

| # | Question | Outcome |
|---|---|---|
| 1 | Model kinds with their own interface, runtime and API, sharing graph, backends and blocks | approved; audio added as a fifth kind |
| 2 | One static program per policy call (flow steps unrolled, prefix K/V as a value) | approved; implemented |
| 3 | Prompt padded to the fixed 200 tokens with an attention key bias | approved; implemented (static shapes for every program) |
| 4 | Accuracy: f16 compute against the f32 reference on fixed noise; quantization opt-in only | approved; f16 matches LeRobot to 1e-3 on the actions |
| 5 | Protocol: HTTP JSON + msgpack first, an openpi-compatible WebSocket second | approved; not implemented yet |
| 6 | Tokenizer for `pi05_base` (PaliGemma's, a gated repository) | resolved: openpi's public SentencePiece model, converted; token ids match LeRobot's |
| 7 | First world model | open |
| 8 | Panther Lake as a target | measured there first (section 6); the B60 follows |
| — | Latency target | none until measured (reviewer); section 6 logs measurements instead |

## 9. References

- π0.5 in LeRobot: `lerobot/pi05_base` (config, processors), `src/lerobot/policies/pi05/` (modeling, processor).
- Physical Intelligence, *Real-Time Execution of Action Chunking Flow Policies* (arXiv 2506.07339) and the RTC blog post.
- SmolVLA (Hugging Face blog, arXiv 2506.01844); GR00T N1.6 model card and Isaac-GR00T repository.
- Cosmos-Predict2.5 (NVIDIA Cosmos repository and model page); V-JEPA 2 / 2.1 (Meta); Matrix-Game 2.0 (arXiv
  2508.13009) and Matrix-Game 3.0 (Skywork).
- Intel Arc Pro B60 datasheet (456 GB/s, 160 XMX engines, 197 int8 TOPS).
