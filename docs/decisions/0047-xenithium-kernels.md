# 0047: Kernels adopted from Xenithium

Status: **accepted** for decode and prefill attention at head_dim 256 (2026-12-07), Qwen4's gated residual
(2026-12-08), the mixture-of-experts block (2026-12-08), the quantized decode GEMV of 2 to 32 rows with a gated
MLP's gate | up in one launch (2026-12-08), and the Gated DeltaNet layer: its conv with the q / k norms in one launch,
the chunked scan at prefill and a speculative step's cut replayed at the next step (2026-12-09), and in a second round
the host side of a step: Qwen4's n-gram rows read on one thread, a step's inputs and outputs through pinned host
memory (2026-12-09), and Qwen4's sparse attention at decode and verify: the selection in their layout and select over
our exact intervals, a decode attention kernel (2026-12-09), and a Gated DeltaNet layer's short steps in one launch,
their decode core (2026-12-09), the head of a step: sampling on the device from a row's candidates, a q8 head's
argmax in two stages (2026-12-10), and block drafters: multi-row head_dim <= 128 attention on the flash kernel,
DFlash 2 selector and DSpine pairwise dot fused, and a one-bit head shortlist with XMX sign_matmul and fused
gather_dot (2026-12-10); the other families to follow, each with its own measurement. Round 2's host leftovers are
ours (2026-12-10): a parallel call wakes only the pool's workers it uses, the n-gram table is mapped at
load only where the host's memory can keep it, timelines run over the legacy Level Zero adapter, segment tables go up
from pinned memory. The MTP drafter's rows handed over on the device (their engine's design, 2026-12-10) are
accepted: per-row exact session buffers (`BufferScatter` / `BufferGather`) keep every target and chained-draft hidden
row on the device across prefill, verify and draft steps.

## Context

[Xenithium](https://github.com/Niluthon/Xenithium) (Copyright 2026 Niluthon, Apache License 2.0) is an LLM engine for
Intel Arc Pro GPUs whose kernels are written in ESIMD. Its kernels were compared with ours op by op, at the shapes of
Qwen4-35B-A3B and Qwen3.8-27B, on an Arc Pro B60 and an Arc B390 (commit ab8e45b against our 6b8b504). Theirs won most
decode and prefill kernels, by the most in decode attention: at Qwen3.8-27B's shape (24 query heads, 4 KV heads of
256) on the B60 ours took 1.75 to 2.1 times their time at one row and 2.3 to 5.6 times at three (an MTP verify); 2.1
to 7.5 times over an int8 cache. Their kernel reads the KV cache at 93 % of the bandwidth, ours at 44 %: our per-row
kernel walks one key at a time a sub-group (a 16-lane reduction a row, the softmax update, then V), theirs loads
64-token pages with 2D block loads and runs every query head of every row of a KV head as DPAS rows.

The decision: where their kernel is faster, use it, adapted to our interfaces and credited; keep ours where it is
faster or theirs does not apply.

## Decision

**Credit.** A file adapted from Xenithium starts with a header naming the Xenithium files, the commit, the copyright
and the licence, and lists what was changed; it stays under the Apache License 2.0 (the rest of the repository is
MIT). `third_party/xenithium/` keeps their `LICENSE` and `NOTICE` and a table of the adapted files; README.md's
Credits section names them; the commits that port code carry the ported files' authors as co-authors (CLAUDE.md).

### Decode attention at head_dim 256: adopted

`src/backend/sycl/attention/sycl_paged_attention.cpp` is their grouped decode kernel (`gqa_seg.hpp`, `attn_seg`) and
its merge (`gqa.cpp`, `merge_d`), with their structure: a work-group of 16 threads per (group of rows, KV head, split
of the context) holding every query head of its rows as DPAS rows; each thread a quarter of the head dims and a
quarter of a tile's 16 tokens, K and V by 2D block loads, q.k on DPAS, the four quarters' partial scores summed in
local memory by the thread that owns the head, which runs its online softmax; P.V on DPAS with P as two parts; the
quarters' sums at the end; the splits' rows merged in split order. A row's split of the context is its own, so its
bits do not depend on the other rows of its launch.

What it serves (`AttentionPath::Auto`, or `--backend-opt attention=paged`; `paged_attention_shape_fits`):

- causal attention of 1 to 16 query rows a sequence (decode, a speculative verify, a block drafter's block), or of each
  segment of a step of several sequences (`attention_segments`);
- head_dim 256 with 4, 6 or 8 query heads a KV head: the Qwen3.5 family (Qwen3.5-4B 16 / 4, Qwen3.8-27B 24 / 4,
  Qwen3.6-35B-A3B 16 / 2), Qwen4-35B-A3B's MTP head and its sparse attention's steps of up to 16 queries below the
  budget (2,051 keys at the most: there every query keeps every group, graph.h, so it is causal attention; the group
  keys such a step leaves are made by the first step past the budget);
- an f16 cache, or int8 keys and values (`--kv-dtype i8`);
- sessions at f16 precision (q enters the matrix engines in f16, the precision of the cache it is read against).

Ours stays for everything else: a sliding window (Gemma 4's local layers), head dims other than 256, a softcap, key
bias, sink, groups, reach or blocks, TurboQuant values, f32 precision, an f32 cache, and more than 16 rows (the GEMM
path or the flash kernel).

Changes from theirs:

- **Our cache layout.** Their KV is paged (64-token pages behind a page table); ours is a sequence's contiguous slot
  `[N, Hkv, 256]` (f16; int8 codes with an f32 scale per (token, KV head) row). A tile is 64 consecutive tokens of the
  slot, each tile its own 2D-block surface whose height stops at the group's last token, so rows past the step's are
  never read (theirs zeroed unwritten slots' V rows by a mask). The int8 scales of a tile are gathered (every
  Hkv-th).
- **Numerics.** f16 DPAS in place of bf16: q rounded to f16 (theirs bf16); P split into two f16 parts exactly, hi =
  P with its 13 low mantissa bits cleared and lo = P - hi (a Veltkamp split by arithmetic, `t - (t - x)`, was folded
  to x by the compiler and left lo 0). An int8 cache's values enter as codes times their scales in f16, the values an
  f16 cache would hold; theirs folds the V scale into P, whose f16 parts then leave f16's normal range when the values
  are small (values of a hundredth took the error from 2e-4 to 1.4 to 3.6e-3, as the first version of
  this kernel did). f32 accumulation, f32 softmax and merge. The softmax scale is an argument (theirs 1/16 fixed).
- **4, 6 or 8 query heads a KV head** (theirs 6 or 12 at head_dim 256). Groups of rows: one row alone; two rows at 8
  heads (16 DPAS rows), and at 6 heads up to 4 rows below 64K keys; else four (16 or 24 DPAS rows). Where a
  sequence's rows take several groups, the first prefetches the next tile into L2 for the others.
- **The split of the context** is chosen for the launch by the device's resident work-groups (two of 16 threads an
  Xe core at 256 registers): the count that finishes soonest, the waves of work-groups times a work-group's tiles
  plus a fixed part worth 2.5 tiles (measured), at most 64 (theirs: 64 splits whenever a row has 64 tiles). Their
  fixed 64 cost us 1.3 to 2.5 times at 16 rows, where the partial rows outweigh the keys. With one split a row the
  kernel writes the output itself and the merge does not run (the merge of one split gives the same bits).
- **Steps of several sequences** through our segment table (`AttentionSegment`) in place of their records; the merge
  finds a row's segment in the table.
- **The output** is our f32 `[T, Hq, 256]`; the gate stays where it was, an elementwise program after attention
  (theirs applies it in the merge).
- Left out: the page table, ring and window, page selection, trees (side rows), int8-v4 values, int8 q.k on the codes
  (their int8-fast) and P in one part (their fast).

### Prefill attention at head_dim 256: adopted

At head_dim 256 our prefill attention took the GEMM path (oneMKL GEMMs over f32 scores, a softmax pass, f16
probabilities), 3.2 times their flash body on the B60 at 2,048 rows over 16K keys. `sycl_flash256_attention.cpp` is
that body (`gqa_fa.cpp`, `attn_fa` with its tail split and merge): a work-group of up to 32 threads per (block of rows,
KV head); each thread owns 8 rows of one query head and all 256 dims of their o (128 registers of accumulators); each
64-token tile of the KV head is staged once into local memory as DPAS operands (K dword-transposed, V token-paired) for
every thread; q.k, the online softmax and P.V per thread on the matrix engines; the o rescale skipped where no row's
running max moved; the last partial wave of work-groups split into units over contiguous ranges of a block's tiles
(every work-group for a call shorter than a wave), their partial rows merged in unit order.

What it serves: causal attention at head_dim 256 with 4, 6 or 8 query heads a KV head over an f16 or int8 cache (read
in place: key codes widened in local memory with their scales applied to the scores, values staged as codes times
their scales in f16) in f16 sessions, for steps past
the paged kernel's 16 rows (Auto; `--backend-opt attention=flash` forces it for any rows); Qwen4's sparse attention
below its budget for those steps too (QSA's prefill took 3.4 ms of a 512-token step's ten layers, this 1.4; a
1,024-token step over 2K keys 20.9 against 5.9). 9 to 16 rows stay on the paged kernel or the GEMM path, which are
as fast or faster there (the flash body's blocks are 32 to 64 rows). The GEMM path stays for windows, other head
dims, keys in two parts and f32.

Changes from theirs: our contiguous slot read as 64-token tiles, each its own 2D-block surface whose height stops at the
block's last row (no page table, ring, window, sinks, page selection, trained plans, int8-v4, int8 q.k); f16 DPAS;
q and P in f16 (their "fast" numerics: P in one part; P as two parts, measured, was 10 to 15 % slower and is not
needed, below); 64, 40 or 32 rows a work-group at 4, 6 or 8 heads a KV head (32 threads at the most); the blocks
dispatched the longest first (the latest rows walk the most tiles); the tail split planned from the device's Xe cores
(compute units / 8) with its partial rows in the caller's scratch; int8 values times their scales in f16 (theirs folds
the V scale into P); f32 output, the gate where it was. The flash body serves the prefill half of their
`--prefill-attn`; their oneDNN SDPA is out of scope (we do not link oneDNN).

**The register file.** Their 2-16-row kernels need 256 registers a thread, which they build into a second library
with `-doubleGRF` because the `grf_size<256>` kernel property does not reach ESIMD kernels compiled ahead of time.
That is still so with oneAPI 2026.2 (b60) and 2025.3 (ptl-86): an ESIMD kernel with the property got 128 registers
and spilled (IGC's vISA dump), while a JIT build honoured it. Passing `-options -doubleGRF` to each target's device
link puts every ESIMD kernel at 256 registers and leaves the SIMT kernels' register files as their properties set
them (checked in the same dumps), so `src/CMakeLists.txt` adds it for every `XS_SYCL_TARGETS` target, and the kernels
carry the property for JIT builds. Our ESIMD kernels are the decode and prefill ones only, so a 128-register 1-row
instance as theirs is not available ahead of time; at 256 registers ours is as fast as theirs at one row (below). The
device link prints one more toolchain message than before (VC linking its math builtins into the module; the build's
own compile stays warning-free).

### Qwen4's gated residual: adopted

Qwen4-35B-A3B keeps 4 residual streams of 2048 and reads and writes them around each of its 80 branches a token (an
attention and an MLP a layer): the previous branch's output added into each stream by its gate, the streams' RMS norms,
the down (rank 256) and inject (4) matmuls of the normed streams, silu(down / 4), the up matmul [8192 x 256] and the
streams' mean weighted by sigmoid gates (graph.h GatedStreamWrite, RmsNorm, MatMul, Scale, Silu, GatedStreamRead;
models/qwen3_5/qwen4_layers.cpp). Each graph op was a launch (6 a branch, 8 from 2 rows on the matrix-engine GEMV),
the streams f32, the gates [T, 8192] written by the up matmul and read back. On the B60 that branch took 1.69 to 1.97
times Xenithium's mixer at 1 to 8 rows (their `hc_mixer`, path `three`) and 2.6 to 4.2 times at 512 to 2,048 rows
(`hc_mixer_rows`): about 1 ms of a Qwen4 token and 0.14 s of a 2,048-token chunk.

`src/backend/sycl/residual/sycl_gated_residual.cpp` takes their structure (`hc_fused.cpp`, `hc.cpp`), three kernels a
branch where theirs has three:

- `gated_write_norm` (their `hc_combine_norm_fast`): the write and the four streams' norms in one pass, a work-group
  per stream of a row;
- `gated_up_mix` (their `hc_up_mix` at 1 to 8 rows, `hc_up_mix_rows` past them): silu(down / 4) as the up GEMM's A
  operand, the up GEMM on the matrix engines with each lane dequantizing its own output feature's codes, and the gated
  mean of the streams in its epilogue, so the gates never reach memory. At 1 to 8 rows a work-group per 16 columns of
  the hidden width, a sub-group per stream and half of K, silu formed in the prologue from the down GEMM's f32 output;
  past 8 rows silu's output goes to f16 by a small launch first and a work-group takes 64 rows (a sub-group per
  stream and 32 rows), as theirs;
- `gated_down` past 8 rows (their `hc_mixer_rows`' down GEMM split over K and `hc_sum_silu`'s in-order sum): the down
  matmul (and siblings in its format), a work-group per 64 rows and part of K, the rows of the normed streams staged
  once in local memory as f16 for all 16 tiles of outputs, the parts of K added in order by a second launch; the
  inject, which Qwen4's q4 pack keeps in f16 ([4, 8192] is too small for convert to quantize), by a small launch of
  its own over the same x (in the quantized launch its sub-group's code cost every sub-group a fifth more time).
  Up to 8 rows the down and the inject stay on our GEMVs.

**How it runs: a planning pass, not new graph ops.** `plan_gated_residual` (sycl_backend.cpp, beside plan_geglu and
plan_packed) finds the ops in a program: RmsNorm(GatedStreamWrite(...), w) with a constant weight a stream runs at the
write (the norm's memory live from there); GatedStreamRead(Reshape(MatMul(Silu(Scale(d)), up)), normed), its
intermediates read by nothing else, runs at the read with the three ops before it skipped; d's MatMul, its quantized
siblings and an f16 matmul of the same x of at most 16 outputs (the inject) run in gated_down past 8 rows. The graph
stays as Qwen4's model code builds it: `convert` and GPTQ's calibration find the up and down weights as matmul weights,
cpu-ref (the oracle) runs every op as before, and no other model has these patterns. New graph ops would have had to
carry the matmuls' weights inside them, which `convert`'s formats and GPTQ's taps do not see.

**The normed streams in f16 past 8 rows** (`plan_half_normed`): when the fused kernels alone read them (the down and
inject launches and the read), the norm writes them in f16 at a step of more than 8 rows, as the GEMMs would round
them for their matrix engines anyway; the decode GEMVs keep reading f32. Half the bytes of three passes over
[T, 8192]: 2,048 rows 1,576 to 1,314 us a branch on the B60.

What it serves: f16 sessions on a device with the matrix engines, the up weight a pack's q4 (affine or symmetric) or q8
with groups of 32, 64 or 128 and no AWQ input scales, or a GGUF format the session reads as one (Q4_0, Q4_1, Q8_0), rank
a multiple of 128 up to 512, 4 streams; past 8 rows the down the same, the inject so too or in f16. The write and the
norm run as one kernel at f32 precision too (f32 arithmetic, the two kernels' bits but for the sum's order). Anything
else runs the graph's ops as before.

Changes from theirs: f32 residual streams and outputs (theirs bf16), the normed streams f32 at decode and f16 past it;
our pack's q4 / q8 weights in their stored layout, each lane dequantizing its row's codes (scale and bias per group)
into its f16 DPAS operand, in place of their int8 dense packing; f16 DPAS in place of bf16; SIMT kernels on IGC's
builtins in place of ESIMD; the combine and norm in our rms_norm's structure, a work-item's eight values as two runs
of four so a sub-group's stores are contiguous (runs of eight streamed the B60's f32 writes at two thirds of the
rate); one K split for the decode up GEMM (theirs 1, 2 or 4); the sigmoid and silu by the hardware's exponential and
reciprocal; the down GEMM's x staged in local memory per work-group (each sub-group loading its own tiles, 17 of them
read x 17 times through the caches and took longer) and 64 rows a work-group (32 took 1.25 times as long); no silu
in the down's sum (the up kernel forms it); no cards, owner sums, row parts or W8A8.

### The mixture-of-experts block: adopted (structure); our expert GEMV body kept

Qwen4-35B-A3B's MoE (256 experts of 512, top 8, a shared expert of 512 weighed by sigmoid(x . w), hidden 2048, 40
layers) was our largest decode cost. blocks::moe ran it as the graph's ops: the router's MatMul, Softmax, TopK, the
renormalizing ReduceSum and Div, the gate|up ExpertMatMul, the GLU over its two slices, the down ExpertMatMul, the
weights' Mul and the ReduceSum over k, then the shared expert's own gate and up GEMV, its GLU, its down GEMV, its gate's
GEMV and an elementwise program: 15 to 16 launches at decode, every (token, expert) pair reading its expert itself.
Xenithium's decode block (`moe.cpp`, `moe_decode`) is five: the router, one route launch (top k, the softmax over the
picks, the step's experts listed once with the rows that picked them), gate_up and down over the listed experts with
the shared expert as one more slot, and a weighted combine. On one B60 ours took 1.45 to 1.81 times theirs at 1 to 8
rows; at prefill 1.32 to 1.42 times their W4A16 block (`moe_rows.cpp`, `moe_rows_gu.cpp`).

`src/backend/sycl/moe/sycl_moe_block.cpp` (`moe_block`) takes their structure:

- **One route launch** (their `route`): a sub-group a row ranks the softmax probabilities (ties to the lower id, as
  TopK(Softmax) does: f32 values, a maximum then a minimum over the lanes that hold it, where theirs ranks bf16 logits
  in one 32-bit key) and renormalizes the picks; the step's experts are listed once in ascending id with the rows that
  picked them (their presence bitmap and popcounts), the shared expert as the last slot. Further work-groups of the
  launch make the shared gate logit's parts (its dot product with x by 256 columns), which down adds up in order.
- **The shared expert as one more expert**: its gate, up and down weights (a pack's q4 / q8 of the banks' format) are
  read where they are for the slot whose expert id is E; no copy, no change to the pack. Its gate row is not appended
  to the router: the router stays the graph's MatMul (and its convert and GPTQ taps), the shared logit a dot product.
- **gate_up and down over the listed experts**: a work-group per (slot, block of features), every row that picked the
  slot read with each chunk of the expert's codes, so an expert two rows share is read once; silu(gate) * up in
  gate_up's epilogue (a sub-group makes two features from their gate and up rows); the routed weights and the shared
  gate in down's epilogue, so the combine adds each row's slots in its pick order, the shared expert last.
- **Past 8 rows** (prefill, a long verify): the route by rows writes each row's picks with the shared expert as expert
  E; our grouped GEMM (`sycl_expert_gemm.cpp`, `moe_gemm`) takes the (row, pick) pairs grouped by one work-group in
  local memory, the shared expert's rows as one more expert, gate and up in one launch with the GLU in its epilogue (h
  in f16 with its group sums, as `gather_x` writes x's), h and y left in the grouped order between the two GEMMs (no
  scatter back and gather again), and a combine by rows that reads each row's pairs where the grouping put them (the
  ideas of their `moe_rows_gu.cpp` `gate_up_both` and `moe_rows.cpp`; the code is ours).

**Their gate_up and down bodies were not ported, by measurement.** They read 1 KB W4 tiles laid out for them, a
lane per output feature (the DPAS B operand). Ported to our layout (a pack's row-major q4 / q8, every lane its own
feature's codes as DPAS operands, x and h in f16 by a lane layout), the gate_up launch took 40 us at 1 row and 266 us at
8 rows even with the arithmetic removed (the loads alone): a lane reads 128 bytes of its row a step, 16 rows 1 KB apart,
which streams our banks at 220 to 300 GB/s. Our GEMV body (`sycl_gemv_rows.h`, the expert GEMVs' own: lanes along K,
256 contiguous bytes of a row a load) streams them at 340 GB/s and more, and over every row of a slot it reads each
chunk of codes once. So the slots run on it, in f32 (x and h as the graph's ExpertMatMul has them: the same numerics as
before at decode). A repack of the banks into tiles at upload (theirs) would serve both bodies, and the prefill GEMM
reads the row-major layout too; left for later.

How it runs: `plan_moe` (sycl_backend.cpp, beside plan_gated_residual) finds blocks::moe's ops in a program, from
TopK(Softmax(logits)) to the block's output (the Add of the shared expert, or the routed ReduceSum), every intermediate
read by nothing else; those ops are skipped and the output node runs moe_block (reads_: x and the logits). The graph
stays as the model builds it: convert's formats and GPTQ's taps see the banks, cpu-ref runs every op. What it serves:
f16 sessions on a device with the matrix engines, by default a discrete card (`--backend-opt moe=auto|block|ops`);
banks fused gate|up (gate rows first) with a softmax router renormalized over its top k (up to 16 of up to 512 experts),
SwiGLU experts, the shared expert (or none) in the banks' format; a pack's q4 (affine or symmetric) or q8 with groups of
32, 64 or 128, no AWQ input scales; H and I multiples of 256. Qwen4-35B-A3B and Qwen3.6-35B-A3B have it; GGUF
block-format banks, Inkling 2 (a selection bias, interleaved rows), Gemma 4 (its router input, per-expert scales,
GeGLU) and f32 sessions keep the graph's ops. On the Arc B390 the graph's ops stay by default: its caches serve an
expert two rows share, and its expert GEMVs were faster than Xenithium's at one row; `moe=block` there is unmeasured.

Changes from theirs: see the file's header and third_party/xenithium/README.md (f32 ranking of the probabilities, the
shared logit outside the router, our GEMV body over our layout in f32, the weights in down's epilogue, SIMT in place
of ESIMD; no cards, CPU path, rotation, W4A8, row packs or hit counts; W4A8 at prefill is a numerics change left for
later).

### The quantized decode GEMV at 2 to 32 rows and a gated MLP's gate | up: adopted (their structure, our layout)

On one B60, at the same bytes (q4 symmetric g128), our quantized matmul took 1.0 to 1.19 times Xenithium's decode W4
GEMM (`w4a16_gemm_rows`) at one row, 1.21 to 1.22 times at 2 to 8 rows and 1.67 to 1.95 times at 12 to 32 rows
(17408 x 5120; on 2048 x 2048 2.6 to 3.4 times at 2 to 8). Theirs reads each 1 KB tile of W4 codes once, widens it
once and feeds it to up to four 8-row DPAS chains (their C16 / C32), so its time hardly grows from 1 to 32 rows. Ours
ran `gemv_quant_xmx` up to 8 rows behind an `xmx_prep` launch whose work-item walked a group's columns one by one (10
to 15 us at g128), split K only while a slice kept 1,024 columns (narrow matrices got few sub-groups), and handed 9 to
64 rows to `quant_gemm`, which streamed at 41 to 45 % of the bandwidth. Their gate | up GEMM writes SwiGLU in its
epilogue; ours wrote gate and up and ran `act_mul` after them.

Two ways were open: their kernel on their layout (the q4 weights repacked at upload into 1 KB tiles, which every
reader of a weight would then have to read: the GEMV, this GEMV, `quant_gemm`, `quant_gemm_tiled`, `dequantize`, the
gated residual's and the MoE block's kernels, GPTQ's taps, with one copy of each weight on the device) or their ideas
on our row-major layout. T6 had measured their body on our layout at 220 to 300 GB/s over small expert banks, and
their own kernel on our layout ("kn") costs them 5 to 26 % on the B60 (1.4 to 1.8 times on 2048 x 2048, section 4 of
the comparison); the repack would touch every q4 path for that part of the gap. Their ideas on our layout came first;
the repack is left for when the rest is measured.

`src/backend/sycl/gemm/sycl_xmx_gemv.cpp` (`gemv_quant_xmx`, `gemv_quant_xmx_glu`; the old kernel moved out of
`sycl_quant_gemm.cpp`):

- **One launch from 1 to 32 rows**: each lane widens its own feature's codes (128 bytes a step) into the f16 B operand
  once, and one 2D block load of 8, 16 or 32 rows of x gives one, two or four A operands, each a DPAS chain over the
  same B (their C16 / C32 on our operands). The group's scale and bias apply to the chains' group sums as before (1 +
  q / 1024 exact in f16, x's sums per group). Past 8 rows it replaces `quant_gemm` (q8: past 16; `--backend-opt
  xmx_rows=N` sets the bound, 8 keeps `quant_gemm` there), past 16 rows only on large weights (at g128 from 8M weight
  elements, at g32 and g64 from 16M with K of 2,560 or more: on the B60 2048 x 2048 to 8192 x 2048 at g32 took 1.0 to
  1.2 times `quant_gemm`'s time there). A row's result does not depend on the others of its launch.
- **`xmx_prep` in parallel**: a sub-group per row and 256 columns, the group sums added over the sub-group (4 to 5 us
  a launch on the B60, any K and group, against 10 to 15 at g128 before). It writes x's columns in the order the
  widening pairs them (`perm_column`: columns 4 apart for q4, 2 apart for q8, so a dword of codes becomes four B words
  by a shift, a mask and an OR each; a DPAS sums over K in any order both operands agree on).
- **128 registers a thread up to 8 rows (16 at q4), by size**: on the B60 the first kernel at 256 registers after one
  at 128 costs about 5 us of device time (an empty kernel: 5.6 us at 256 against 1.0 at 128 behind a 128-register
  kernel; a second 256-register kernel right after the first, 1 us), and a decode step alternates norms and
  elementwise passes (128) with its matmuls. It also doubles the threads in flight. Above 16 rows (q8: 8) the chains
  need 256. A launch's weights of 32M elements or more run at 256 up to 8 rows on a discrete card (the pack's g32 on
  the B60: 17408 x 5120, 5120 x 17408, 9216 x 5120, the q4 lm_head and Qwen3.5-4B's gate | up 0.94 to 0.99 of the
  128-register time, 6144 x 5120 and smaller 1.05 to 1.3 times it), every weight on an integrated GPU (the Arc B390:
  as fast or faster at every shape); `--backend-opt xmx_wide=N` sets the bound.
- **Where each launch is compiled**: IGC's code for the same kernel differs with the file it is compiled in, the
  difference in its register allocation; the cause in IGC was not found, so each launch sits where it measured
  fastest on the B60. One chain at 256 registers, and q8's two, are compiled in `sycl_quant_gemm.cpp` beside
  `quant_gemm`'s kernels: in a file of their own one chain was about 10 % slower (17408 x 5120 at 2 rows: 160
  against 144 us; the same with `-fsycl-device-code-split=per_kernel` or with `quant_gemm`'s kernel taken out of the
  file, while taking `quant_gemm_tiled` out changed nothing), q8's two chains 3 to 6 %. Four chains are compiled in
  `sycl_xmx_gemv.cpp` with the 128-register launches: beside `quant_gemm` they took 1.2 times as long (9216 x 2560 at
  32 rows: 90 against 74 us; 17408 x 5120 270 against 226). `quant_gemm`'s own speed moves with what shares its file
  as well (q8 at 24 and 32 rows, where both run it: 1.0 to 1.24 times main's speed across the arrangements tried).
  The kernel and its launch are a header, `sycl_xmx_gemv_kernel.h`, that both files include.
- **The split of K**: at 128 registers the fewest slices (powers of two, at most 8) that give 4 sub-groups per
  compute unit and slices of at most 10 steps (their rule aims at 1,024 threads): 2048 x 2048 now runs 8 slices of
  one step (1,024 sub-groups) where the 1,024-column rule left 2. At 256 the rule the GEMV had before (32 sub-groups a
  compute unit, slices of at least 4 steps; with four chains on fewer than 256 work-groups at least 8: 2560 x 9216 at
  32 rows 85 us in 4 slices, 97 in 8), as fast or faster there but at K = 4096, where the 8 steps leave 2 slices and
  4 ran 1.2 times faster (2048 x 4096 at g128 and 24 / 32 rows: 38.3 / 39.3 against 32.2 / 33.6 us).
- **Gate | up with act(gate) * up in one launch**: `gemv_quant_xmx_glu` gives each work-group both weights' slices of
  the same 16 features and writes act(gate) * up (SiLU, GeLU-tanh or a sigmoid gate, `act_mul`'s arithmetic, the
  hardware exponential; theirs: a table of 65,536 silu values for an ESIMD exp) in its epilogue, from 2 rows (q8: 3);
  at 1 row (and 2 at q8) `gemv_quant_glu` (sycl_gemv.cpp) has a sub-group read a feature's gate and up rows as the
  parts launch reads two rows, so the product is the parts launch's bits and act_mul's, one launch and no gate or up in
  memory. The session finds the pattern (`plan_glu`, beside `plan_geglu`): Mul(act(MatMul(x, Wg)), MatMul(x, Wu)) as
  act_mul_ runs it, quantized weights of one format and shape read by those matmuls alone, the matmuls' outputs read
  by the Mul alone and nothing else in their sibling launch. Where a step's rows take a GLU launch, the later matmul (x
  is live there) writes the product into the Mul's memory, which the plan makes live from there; the other matmul and
  the Mul do not launch. At other steps (past 32 rows, an f32 session past 8, weights in two formats) the matmuls and
  `act_mul` run as before. The graph keeps both matmuls: convert's formats and GPTQ's taps see them, and cpu-ref runs
  the ops. Qwen3.5's and Qwen3.8's dense MLPs (and Gemma's GeGLU over q4) take it; Qwen4's shared expert is in its MoE
  block.

Changes from theirs: see the file's header and third_party/xenithium/README.md (our pack's row-major q4 / q8 with a
scale and a bias per 32, 64 or 128 columns read in place, f16 DPAS on 1 + q / 1024 with the group sums, x prepared in
f16 by a small launch, SIMT on IGC's builtins, two weights in place of one [gate | up] matrix, act by the hardware's
exponential, no W4A8).

**Numerics.** 1 row: as before, bit for bit (the GEMV; the GLU's product is the bits of the parts launch and
`act_mul`). 2 to 8 rows: as before but for the order of two sums (the group sums over the sub-group, the slices of K
at their new split): x in f16, the codes exact, f32 sums (relerr 1e-5 against an fp64 reference over the stored
weights with x in f16). 9 to 32 rows: the same arithmetic as 2 to 8, so closer than `quant_gemm`'s, which rounded
each dequantized weight to f16 (relerr 1.5 to 2e-4 before, 1e-5 after).

What was tried and left out:

- The scale in the B operand past 8 rows (q scale in f16 by one packed FMA a pair, the biases against x's group sums
  in a DPAS of their own, no per-group epilogue: at 32 rows the epilogue's two FMAs a row and group cost as much as the
  widening). In the kernel the packed f16 arithmetic on the operand gave wrong results (relerr 0.9 to 300; the same
  arithmetic was right in a small kernel), and the f32 form was right but 25 to 30 % slower than the epilogue. Left
  out.
- 256 registers up to 8 rows on every weight of a discrete card: 26 % slower on 6144 x 5120 and slower on every
  2048-wide matrix (kept for weights of 32M elements and more, above).
- The 1 KB tile layout (option one above): not built.

### Gated DeltaNet: the prep in one launch, the chunked scan at prefill, a cut replayed at the next step: adopted

A Gated DeltaNet layer (the Qwen3.5 family, Qwen3.6, Qwen3.8, Qwen4, SenseNova Loop) ran as the graph's ops between its
projections: the causal conv with its SiLU, three slice copies of q, k and v, beta's sigmoid, the decay's elementwise
program, GatedDelta (our lanes kernel: a sub-group per value head and 16 state columns, rows in order, the q / k norms
inside), RmsNorm and act_mul. On one B60 at 2,048 rows that was 4.8 ms a layer at Qwen4's shape (16 key heads, 32
value heads of 128) against Xenithium's 1.9 ms: our conv (1.1 ms: a work-item per row and channel, each input read
four times), the slices (0.38), the norm and gate (0.52), and the row-serial recurrence (2.8 ms) against their chunked
scan (1.3). At a speculative verify ours kept each step's inputs (a copy launch a slot) and a cut inside the step ran
the kept rows again from the state before (a launch and a second pass over the state, 11 to 19 us a layer), where
their pending log runs a cut's rows at the start of the next step.

Three parts, each found by a planning pass of the SYCL session (`plan_gdn`, `plan_norm_gate` in sycl_backend.cpp); the
graph stays as qwen3_5_decoder.cpp builds it, so cpu-ref, convert's formats and GPTQ's taps see the same ops:

- **The prep in one launch** (`sycl_gdn_prep.cpp`, from their `gdn_rows.cpp`): the CausalConv node runs
  `gdn_conv_prep`, the conv over the window and the step's rows with the taps and the window in registers (a sub-group
  per 16 rows and a head's 128 channels; 4 rows in a step of up to 64, one in a step of up to 8), its SiLU, q's and k's
  l2 norms (a sum over the sub-group) and q's scale, writing q, k and v side by side in the conv's own rows; the
  slices are skipped and the recurrence reads its rows at their stride. The gates' ops (the decay's Add, Softplus and
  Mul, beta's Sigmoid) are skipped too: the recurrence forms decay and beta from the raw a and b as those ops do, 16
  rows at a time (a lane a row, the values broadcast; each lane forming every row cost the lanes kernel a fifth of its
  time). Their prep wrote the gates in the same launch; ours cannot, as a and b come from matmuls after the conv.
- **The gated norm in one pass** (`rms_norm_gated` in sycl_norm.cpp): Mul(RmsNorm(o, w), act(z)) as act_mul_ runs it
  becomes one launch at the Mul (the bits of rms_norm then act_mul at f32).
- **The chunked scan** (`sycl_gdn_scan.cpp`, from their `gdn_scan.cpp`): from 128 rows, at f16 on the matrix engines
  with Dk = Dv = 128, the whole 64-row chunks at positions that are multiples of 64 run in chunked form: a pre launch
  per (chunk, value head) forms T = I + strict_lower(diag(b) (G o K K^T)) and its inverse by forward substitution in
  f32, Uv, Wk, Qg, Kt and M (grams and products on DPAS with hi / lo f16 operands), then a scan launch per value head
  walks the chunks with the state in f32 registers (X | Y = [Wk; Qg] S0^T, U = Uv - X, O = Y + M U, S = e^g S + U^T
  Kt); the rows before the first chunk and after the last stay on the lanes kernel. A prompt cut at multiples of 64
  gives the same bits as one step.
- **A cut replayed at the next step** (their pending log, as an idea; our code): a step of at most rewind_tokens rows
  keeps its rows in its slots' logs (the conv's input rows, the conv's output rows and the raw a and b; the kernels
  write them as they read them, so there is no keep launch) and writes the state before them; the next step, whatever
  its size, runs the rows still wanted first, in the same launches. A truncate inside such a step is host bookkeeping
  (`SharedFixed::pending`); undoing a step whole still works (the state it did not write, and the rows the step before
  left pending); a snapshot (save_state) runs the pending rows into its copy and leaves the slot as it was; an op off
  the fused path that reads a slot with pending rows runs them into it first. The Session contract is unchanged: cpu-ref
  replays at the truncate, the SYCL session at the next step, with the same results.

What it serves: every layer of that pattern with Dk = Dv of 32, 64 or 128 and 4 taps, at f16 and f32, one sequence or
the segments of a step of several, including a GGUF checkpoint's tiled value heads (the decoder's swaps around the
recurrence are skipped and the kernels read v, a, b and the gates' leaves at the source head; the output's swap back
is read through by the gated norm). The chunked scan needs an f16 session on the matrix engines and 128-wide heads; on
an integrated GPU it runs for layers of at most 32 value heads (below). `--backend-opt gdn=auto|scan|rows`: scan from
64 rows on any heads, or never.

Changes from theirs: see the files' headers and third_party/xenithium/README.md. In short: SIMT prep, f32 throughout
(theirs rounds the conv's inputs and outputs, o and y to bf16); f16 DPAS operands in place of bf16 in the scan (the
operands they keep in one part, Wk, Qg, M and S0, with an error eight times smaller: 3.5e-4 against fp64 on random
heads where bf16 gave 2.8e-3, by a numpy model of the chunk form before the port, and 3.2 to 5.5e-4 measured on the
B60); our state layout and slots; no folded norm in the scan, accept word, snapshots inside a call or trees.

### The host side of a step (round 2): their table reader on one thread, their pinned host buffers: adopted (ideas)

Their engine reads a step's PLE rows on one thread, each row widened by a plain loop, and every copy between the host
and a card goes through pinned host memory (`Fabric::alloc_host`). No code was taken; the changes are ours. Ours, at
main aa741c7, measured inside the engine on the B60 (round 2's table below):

- Qwen4's 16 n-gram rows a token were read through `parallel_ranges`, whose fan-out wakes every worker of the pool:
  1.7 ms a decode token on a host of 192 threads, where reading the rows takes 4 us; and submitting the step's
  launches took 4.9 ms, 2.7 once the workers stayed asleep.
- Every input and output of a run went through pageable host memory, and a copy from the device into pageable memory
  costs the B60 a fixed fraction of a millisecond however small it is: a decode step's 4-byte argmax took 0.9 ms
  after the device was done, an MTP verify's argmax and hidden rows 1.4 ms, each draft's outputs 1.2 ms.
- The n-gram table is mapped from the pack (21.8 GB at q8), and a step's rows fall on its pages at random: each page
  read for the first time was a page fault (a verify's 48 rows took 95 us on average over chat text, 287 at the 90th
  percentile; a 1,024-token chunk's 3.2 ms).

What changed:

- **The n-gram rows** (`NgramTable::rows`) are read on the calling thread up to 1,024 rows (a decode step's 16, a
  3-row verify's 48), past them on up to 32 threads of the pool, 64 rows each at least (a prefill chunk's). Reading
  random rows of the mapped table costs about 0.3 us a row on one thread, the pool's fan-out 0.35 to 0.5 ms, so the
  pool pays from about 1,200 rows. `quant::dequantize_rows`, which every `read_rows` of a pack's q8 or q4 weight goes
  through, widens a group at a time with its scale (and bias) converted once, so its loop vectorizes; each value is
  the one expression it was, bit for bit (a unit test checks every value of q8 and q4 at groups of 32, 64 and 128,
  with and without AWQ's column scales).
- **The table's pages are mapped at load** (`populate`: `madvise(MADV_POPULATE_READ)` over the table's codes and
  scales). Qwen4's table (20,752 MiB in the pack) took 0.4 to 0.8 s when the page cache held it; otherwise load reads
  it from disk once, in order, where decoding would have read it a page at a time.
- **Pinned staging** (`HostStaging`, the SYCL session's): a run's inputs of up to 64 KiB and outputs of up to 4 MiB
  are copied through pinned host memory the session owns, at its offsets in a step's layout (inputs, then outputs);
  larger ones go from and to their host tensors as before. On the B60 a large transfer gains nothing from pinned
  memory once the copy into or out of it on the host is counted (16 MiB up: 4.9 ms pageable, 4.7 pinned plus 2.1 to
  fill it; 1 MiB down: 0.81 ms pageable, 0.37 pinned plus 0.15). On an integrated GPU pinned memory wins at every size
  (Arc B390: 16 MiB up 1.09 ms pageable, 0.18 pinned plus 0.54; down 0.96 against 0.22 plus 0.54), so there every
  transfer up to 64 MiB is staged. The staging is sized at load with the reservation (the most any step of up to each
  program's reserved tokens takes) and named in the reservation's log line (pinned host memory, not the device's: 5.0
  MiB for Qwen4 with its MTP head); a session that reserves nothing grows it before a larger run, as the arena. A run
  writes it only once the run before has waited for its copies, which every run does before it returns (for its
  outputs, or for the queue when it fails): a host buffer reused while an asynchronous copy still read it is how
  weights were once corrupted on another engine. A float input narrower than the device's f32 is widened straight
  into the staging. No input is f16 on the device today (the n-gram rows feed matmuls that read them in f32), so
  nothing goes up in f16.

The rest the measurement showed, each above 50 us a step or a chunk, and why it stays (the pool, the segment tables
and the two cards' uploads were taken up later in round 2, the host side's leftovers below; the hidden rows'
hand-off is proposed there):

- An MTP prefill sends every row's hidden streams to the host for the drafter's pairs and back up into the draft
  program: 32 MiB each way a 1,024-token Qwen4 chunk, 18.5 ms down and 3.9 ms up of the 360 ms it takes. A hand-off that
  stays on the device (a buffer the drafter reads) is a change to the graphs and the engine, not to the host side.
- The pool's fan-out wakes every worker for any parallel call (0.35 to 0.5 ms on 192 threads); no decode step calls it
  now, a prefill chunk's n-gram rows once (about 0.1 % of the chunk).
- A step of several sequences copies its segment tables up from pageable vectors (three small copies, part of 56 us
  of checks and tables before a two-sequence step's uploads): about 0.2 % of the step.
- On two cards each stage's uploads take about 150 us a decode step, staged or not (three small inputs; one card's
  take 11): not found; 0.4 % of a Qwen3.8-27B step.
- A sampled step reads its whole logits row (1 MiB of a 248,320-token vocabulary): staged now, its download took 0.43
  ms against 0.95, most of it the link's bandwidth. A shortlist drawn on the device (the comparison's item B11) would
  leave the row there.

### Qwen4's sparse attention at decode and verify (round 2): their layout and select over our intervals (ideas)

Past 2,051 tokens Qwen4's ten full-attention layers run sparse attention (decision 0045): each query's 512 best
groups of 4 tokens by the indexer, then attention over them. At decode main took 161 us a layer at 16K on the B60
(1.6 ms of a 10.7 ms token, `XS_SYCL_PROFILE`), 2.5 to 2.9 times their native QSA's. The kernels alone (a bench
outside the repo over our entry points, L2 flushed by reads before each call): the score 51 us, the resolve 57 (89 at
64K), the attention 38 and its combine 12. Both selection kernels ran on a few percent of the device: the score cut
the groups into chunks of at least 256 (16 sub-groups at 16K, 64 at 64K), one work-group a row resolved the chunks'
candidates. No code was taken; their layout and their select are the ideas (`qsa.cpp`'s score, a thread per 64
blocks writing every block's score; `topk_wg.hpp`'s `topk_long_wg`, a floor from its items' maxima, the keys above it
compacted in order into local memory, a histogram select on them), here over our exact selection's intervals. For
calls of up to 8 queries (decode, a speculative verify); prefill keeps its paths:

- **The score writes every group's interval** (the dense layout, lo and hi each [T][G]): a sub-group per (pair of
  tokens, 32 groups), 128 sub-groups at 16K, 512 at 64K; the bound as before (q in two f16 parts, |q| . |k| on the
  matrix engines). The pair's q is prepared once a work-group in local memory (its rows' largest |q|, the A operands)
  where every sub-group prepared all of it (5 us of the kernel), and a sub-group's 32 group keys are loaded first, on
  their way meanwhile.
- **The resolve: one work-group of 512 a row**, each item a run of consecutive groups' intervals in registers. A floor
  from their histogram: the 256-th largest of the items' second largest lo (256 items reach it with two groups each, so
  it is at most the row's 512-th largest lo); every group that can be chosen has hi at or above it. Those are counted
  with a 2,048-bin histogram of their lo beside, staged in local memory in group order, and the histogram's bin holding
  the 512-th largest lo brackets theta_lo (a bin of more than 16 groups is split again over 11 more bits; at 4K, where
  every group is a candidate, the first bins are a quarter of an octave). The bracket stands in for the exact theta_lo
  (main's three radix passes): theta_hi from its top, the band from its bottom, so the bin's few groups join the band (4
  to 14 members on random keys), which is rescored in fp64 in the reference's order as before, now a sub-group a member
  (lane l: blocks 2 (l % 4) and 2 (l % 4) + 1 of head l / 4, the 8 block sums then added in order across lanes) where a
  work-item per (member, head) took 8 to 19 us. Rows whose candidates (past 4,096) or band (past 256) do not fit local
  memory, mass ties, set a flag and a fallback launch runs the generic path for them from global memory over every
  group; it returns at once for the others (under 1.5 us). In the decode kernel the generic path was a stack call that
  cost 12 us whether it ran or not.
- **Attention on a decode kernel** (`AttnDecodeKernel`, up to 3 queries on a discrete card): our block body, with 4
  sub-groups a block (64 dims each) and 2 blocks side by side in a work-group, each block's V loaded with its K (not
  after its softmax), the later blocks of the work-group's run prefetched, the two blocks' states merged in local
  memory at the end; 32 work-groups a (token, KV head) at one query, 11 at three, so a work-group walks 2 or 3 rounds
  where the per-unit kernel walked 5 blocks. From 4 queries the per-unit kernel is faster (an MTP verify of 3 ties),
  and on the Arc B390 at every count (`AttentionPlan::qsa_decode_rows`, 0 on an integrated GPU). Up to 8 queries the
  partial rows merge in a combine that computes the splits' weights side by side and keeps 8 splits' loads in flight
  (3 to 4 us where a loop of dependent loads took 7 to 12).

Kept: the selection is exact against fp64 as before (the bench's `select` cases: 1 to 8 rows at 100 to 65,536 tokens,
ties, mass zeros, duplicated keys, and the fallbacks forced by small caps; the device suite's new cases: steps of 1 to
8 queries, and keys that tie bit for bit, past 1,280 groups a band beyond local memory) and deterministic (repeats bit
for bit); the attention at f32 accuracy against fp64 (row-relative error under 3e-6), its sums in a fixed order (the
decode kernel's split differs from the per-unit kernel's, so its rounding does); prefill unchanged (its select is
the same or faster: the multi-split resolve shares the band's new rescoring; its attention kernel is main's, a struct
of its own: compiled beside the decode kernel's template, the shared version cost prefill 7 to 13 %). Not done:
the combine folded into the attention's last work-group (it needs a counter the work-groups of a unit share, zeroed
before each call: state the scratch does not keep), the score's q prepared once a call (a launch), and the
fallback's flag read by the attention (it must run before).

### Gated DeltaNet's short steps in one launch (round 2): their decode core, adopted

At decode a Gated DeltaNet layer ran four launches between its projections and its output matmul: the prep
(`gdn_conv_prep`), the recurrence (`gated_delta_rows`, 256 registers: a lane holds a value column over every key row),
the gated norm (`rms_norm_gated`), and before them a and b, two GEMVs over f16 weights [Hv, hidden] (the pack keeps
them in f16). In a Qwen4 decode step on the B60 the three GDN launches took 23 us a layer (the bench) where their
core takes 16.9, and the recurrence was the step's only 256-register kernel between 128-register ones besides
attention: about 5 us of device time each time the register file changes (Consequences).

`sycl_gdn_core.cpp` (`gdn_decode_core`, from their `gdn_core.hpp`) runs the layer's step of up to 8 rows in one
launch at 128 registers, their structure in SIMT: a work-group per value head; the head's state loaded first, a
16-lane sub-group per (16 value columns, a quarter of the key rows), a lane's column of 32 rows in registers; the conv
of the head's q, k and v channels, an item a channel, the norms of q and k by sub-group sums met in local memory, the
gates; then each row's recurrence, the four quarters' k . S met in local memory (one barrier a row, two buffers so a
row's writes wait for no second barrier), o's parts likewise; then each row's gated RMSNorm over its 128 values, 4 rows
at a time. Where a work-group of quarters per value head does not fit the device's threads at once (Qwen3.8-27B's 48
heads: 1,536 threads where the B60 runs 1,280 at 128 registers) a sub-group holds a half of the key rows (64 a lane):
48 heads in one wave, the rows twice as long each, so there the core takes steps of up to 4 rows (`gdn_core_rows`).
On an integrated GPU it takes steps of up to 2 rows (Arc B390: 1.02 to 1.05 times the three launches' speed at 1 and
2 rows, 0.95 to 0.98 from 3; `kGdnCoreRowsIgpu`); `--backend-opt gdn_core=N` sets the bound.

How it runs (`plan_gdn_core`, after `plan_gdn` and `plan_norm_gate`): the GDN layer whose recurrence's output only
its gated norm reads runs at the norm's Mul at a step of one sequence of up to 8 rows (4) after up to 16 pending
rows: the conv and the GatedDelta nodes do not launch (`Plan::skip`), the conv's input rows and the raw gates live
until the Mul (the plan's extra reads at that step), and the core writes the Mul's memory. Where a and b are MatMuls of
one x over f16 weights read by the gates alone (Qwen4's and Qwen3.5's packs), the core makes them too, a work-group
its head's two dot products, and their launches go as well. A step of several sequences (`run_segments`) has a plan
of its own (`Step::segmented`) and keeps the three launches; so do longer steps. The logs are the ones the three
launches read and write (the conv's input rows, its output rows with q and k normed, the raw a and b), so a step on
either path follows a held step of the other; the replay at the next step is unchanged. `--backend-opt gdn_core=off`
keeps the three launches everywhere.

Changes from theirs: see the file's header and third_party/xenithium/README.md (SIMT, the parts of k . S in local
memory, f32 throughout where they round to bf16, our layout, slots and logs, f16 projection weights; no trees,
segments or streaming state stores). Numerics: the bits of the three launches but for the order of f32 sums (the
conv's norms, k . S and o by quarters, the gated norm's sum, a and b's dot products).

### A residual's add and its RMSNorm in one pass (round 2): their rmsnorm, an idea

A dense decoder (the Qwen3.5 family, Qwen3.8) adds each branch's output into its residual stream and norms the sum:
two launches at decode, an Add and an RmsNorm, where their `rms_norm` is one (the comparison's item B10: ours 2.44 to
2.65 times theirs at decode); and at prefill our norm alone streamed at 59 % of the B60's bandwidth against their 88 %
(f32 against their bf16, the same bytes counted). `plan_add_norm` finds RmsNorm(Add(a, b), w) over a row of `width`
(f32, a row of weights) and runs `add_rms_norm` at the Add: the sum written where the Add's memory is (the next Add
reads it), the norm into the norm's memory (live from the Add, `norm_at_`), the norm not launched; at every step's
rows. The bandwidth was the layout: a lane's 8 values contiguous made each of a sub-group's loads and stores 16 runs of
32 bytes, which the B60 streamed at two thirds of the rate (as the gated residual's write found, above). Rows of a
multiple of 128 (every hidden size here) now have a lane's 8 values as two runs of 4 interleaved across the sub-group
(`run_at`), so each load and store of a sub-group is 256 contiguous bytes; `rms_norm` and `rms_norm_gated` take the
same layout. No code of theirs: their work-group a row with a thread's columns from load to store is our layout's
structure already. Numerics: the sum's bits are the Add's; the norms' bits but for the order of the sum of squares.

### The Arc B390's tiled GEMM for long K (round 2): from the comparison (item C3)

On an integrated GPU a quantized matmul past quant_gemm's rows runs `quant_gemm_tiled` up to 512 rows and dequantize +
oneMKL past them. The comparison measured the tiled kernel still ahead at 1,024 rows where K is long (Arc B390:
17408 x 5120 6.1 against 6.8 ms, 2048 x 4096 0.90 against 1.07; at K = 2,048 the GEMM wins), and a prefill chunk is
1,024 tokens by default: `QuantMatmulPlan::tiled_rows_long_k` takes it up to 1,024 rows for K of 4,096 or more
(`kTiledLongKRows`; `--backend-opt tiled_rows=N` sets both bounds). A discrete card is unchanged.

### The head of a step (round 2): sampling on the device, a q8 head's argmax in two stages (ideas)

After the decode launches a greedy Qwen4 q4 token was 9.6 ms on one Arc Pro B60, but most requests sample. Measured
inside the engine first (round 2's table below): a sampled row came back whole, 248,320 logits (1 MiB), in 0.43 ms
once the device was done, and the host's Sampler took 0.17 ms over it at top-k 40 and 1.0 ms at temperature 1 over
the whole row or with top-p (an exp pass in f64); log-probabilities another 0.8 to 1.0 ms (an exp pass and a heap). A
sampled Qwen4 token was 10.1 to 11.8 ms where a greedy one was 9.6. Their engine keeps that work on the card
(`head_cand_tiles`: the 32 best 16-column tiles' values; `logprob_stats`: a record of the max, the sum of exp and the
top 20). No code was taken; their observation that a row's k best lie in its k best tiles, and records in place of
rows, are the ideas.

**Candidates** (a graph op, `graph.h`): a row's k largest logits (TopK's, ties to the lower index), its sums of
exp(l - max) and exp((l - max) / t) in f64, and a draw from the whole row in index order (a uniform the Sampler drew
ahead, `t` its temperature, one token left out: a residual draw of rejection sampling). blocks::head_outputs gives a
target program these outputs beside logits and argmax (`LoadOptions::candidates`, the service's `--candidates`, 256:
over Qwen4's chat text at temperature 1 the top-p 0.95 nucleus held at most 128 tokens, at 0.7 at most 16), reading
an input `draws` the engine fills. The engine asks a run for what its rows' requests read (`RowRead`: the argmax,
the candidates, or the logits for penalties and constraints). The Sampler reads a row's candidates wherever they tell
its token and gives the token the whole row gives:

- top-k up to their count, with any top-p and min-p: the same candidates in the same order, their weights summed in
  the same order: the same bits (the sort by logit now breaks ties by id, as the candidates do; the order of equal
  logits was the sort's before);
- top-p over the whole row when its cut falls among them (the row's sum at the temperature from the device, in f64 in
  chunk order where the host summed in its sort's order); min-p over the whole row when the last candidate is below it;
- the whole row at a temperature (vLLM's default): the device's draw, which walks the chunks' sums and then the chunk's
  weights in f64 with the uniform the Sampler takes next; in a verify, each row's residual draw leaving its draft out
  with the uniform after the accept test's (`Sampler::candidate_draw` peeks the stream, its uniforms consumed in order
  whichever path uses them, so a row read whole after all draws from the same stream);
- log-probabilities from the sum at 1 and the candidates (up to 20 the API asks for; the drawn token's logit and the
  draft's come with the draw).

Where the candidates do not tell (a cut past them), the run's logits come back after it: `Session::fetch`, an output
the run computed but did not bring back, in the arena until the workspace's next use (cpu-ref and the default
`run_segments` keep theirs). The sums' order is not the host's, so a draw or a cut within f64 rounding of a boundary
(about 1e-13 of the sum) could take a neighbour; the gates' seeded text never did.

On the SYCL backend (`head/sycl_candidates.cpp`) two launches: a work-group a (row, chunk of 2,048 columns) keeps each
16-column tile's best as a 64-bit key (the value's order-preserving bits over the inverted index) and the chunk's
largest logit and sums of exp in f64 (an f64 exp over a row: about 10 us on the B60); then a work-group a row: its
sums in chunk order, a histogram of the tiles' bests below the row's largest (bins of log2(1 + 8 d)) whose first bin
reaching k tiles is an edge every one of the row's k best lies above, those tiles' elements above it gathered into
local memory and sorted (bitonic; values tied over many tiles: the k-th key by a radix select instead), and the draw:
the chunk by the chunks' sums, its token by an exclusive scan of its weights in f64. Integer atomics count and place,
the sort orders: the same bits every run. 0.09 to 0.11 ms a row. TopK of rows of 16,384 or more with 8 or more picks
takes the same selection: an MTP head's shortlist (64 of 248,320 sketch scores) took 0.31 ms a draft and takes 0.06.

**A q8 head's argmax in two stages** (theirs: `head_select_tiles`, `dense_gemm_tiles`, `--lm-head int4-rescore`;
the design without their code): Qwen4's q4 pack already holds its head in q4, so this is for q8 heads: Qwen3.5-4B's
q4 pack (its tied embedding at q8: 675 MB, 1.53 ms a step on the B60) and Qwen3.8-27B's Q8_0 GGUF. At load the
backend makes a q4 copy on the device (round to nearest against f16 scales and biases, group 32; 399 MiB for the 4B),
each group's largest error in 255ths of its row's, and each row's largest error and weight. Where a run asks for the
argmax alone at 1 or 2 rows (decode; where the q8 head runs on gemv_quant_t) the head's MatMul does not launch and its
TopK runs: a bounded q4 GEMV (gemv_quant_t's row loop over the copy, each column's logit plus a bound: the copy's
errors times each group's |x|, and the rounding of both products), the 1,024 largest bounds (`topk_select`), the first
1,023 columns rescored by the q8 GEMV's own row loop (the bits the q8 head gives them), and their best is the argmax
when it lies above the 1,024th bound: every other column's q8 logit is below its bound. A row it cannot certify runs
the q8 head after the step (its x kept to the step's end; the outputs come back again). Exact: the pick is always the
q8 head's. Over Qwen3.5-4B's chat text 95.5 % of rows were certified (1,312 of 1,374); an offline study of 400 rows
with a per-row or a whole-head bound certified none: the bound has to be per group. The copy is made by default
where it leaves 1 GiB of the device beside the session's reservation (backend option `two_stage_head=auto|on|off`):
contexts are reserved first and never shrink for it. Not taken: a verify of 3 or more rows (the q8 head on the
matrix-engine GEMV, whose rounding the rescore would have to follow), Qwen4's q4 head (nothing to rescore).

### The MTP drafter's rows handed over on the device (round 2): adopted (design)

Their engine keeps the target's rows on the device for its MTP head. Ours sent them to the host and back: the prefill
and verify programs emitted `hidden` (a row a token: Qwen4's four streams, 32 KiB), `ChainDrafter` buffered them in
host memory, and `prepare_draft` copied them into a new `HostTensor` to upload back to the draft program; each chained
draft's own `hidden` also bounced through the host. On a 1,024-token Qwen4 chunk that moved 32 MiB down (18.5 to 19.6
ms), copied 64 MiB on the host, and uploaded 32 MiB back (3.9 to 5.3 ms plus async overlap into the draft's wait):
~60 ms of a ~360 ms chunk.

Implemented with **row-indexed session buffers** (`BufferScatter` and `BufferGather` in `src/graph/graph.h`):

- **Graph IR:** `buffer_scatter(label, shape, x [R, ...], rows [R] i32)` writes row `r` of `x` into buffer row
  `rows[r]` (`rows[r] < 0` dropped); `buffer_gather(label, shape, rows [R] i32)` returns `[R, ...] f32`. `R` may be
  `kT` or positive static; because each row is independent, both are allowed in graphs of segments when `R` is `kT`
  (batched verify and batched draft). A label is either slice-addressed (`BufferWrite`/`BufferRead`) or row-indexed
  (`BufferScatter`/`BufferGather`), never both.
- **Exact storage, lifetime and billing:** row-indexed buffers keep exact device `f32` (never narrowed to `f16` at
  `f16` precision) so the drafter reads the exact same bits as before; they survive `Session::release_scratch`, are
  session-wide across `use(sequence)` in `cpu-ref` and `sycl`, and are billed and allocated up front in
  `SyclSession::reserve` (`Need::buffers`) and `split::plan` / `split::bills` so no allocation happens in a step and
  `--ctx` honesty holds. On SYCL (`sycl_copy.cpp`), vectorized `float4` 2D kernels (`buffer_scatter_rows`,
  `buffer_gather_rows`) run on the in-order queue with zero extra waits, and an unread `BufferScatter` skips its
  dummy `[1] i32` memset.
- **Pipeline splits (`backend/split`):** `BufferScatter` / `BufferGather` stay on one device when writer and reader
  share it (MTP heads sit on `plan.head` alongside the target's `hidden`: zero cross-device traffic). Where a reader
  sits on another device (Gemma 4's assistant reads the target's KV on the KV layers' device while the tied head sits
  on device 0), `place` attaches `BufferMirror` descriptors and `split::compile` adds a helper scatter program on the
  reader's device; `SplitSession` forwards only rows with `rows[r] >= 0` (1 row per prefill chunk for a stateless
  assistant).
- **Models and engine:** `LoadOptions` carries `sequences` and `prefill_chunk` (passed from `EngineService`);
  `chain_draft_ring` sizes each sequence's ring to `max(chunk + 1, drafts + 2, 16) + 2` for stateful drafters (1,027
  rows = 32.1 MiB for Qwen4 at chunk 1,024; 515 rows = 16.1 MiB at chunk 512) and `max(drafts + 2, 16) + 2` for
  stateless ones (18 rows = 0.3 MiB for Gemma 4 26B). Each sequence `s` owns `[s * ring, (s + 1) * ring)`: positions
  map to `s * ring + (pos % (ring - 2))`, and the last two slots ping-pong chained drafts so read and write never alias.
  `ChainDrafting` (implemented by `Qwen35Model`, `Gemma4Model` and `TinySpecModel`) takes row indices (`hidden_at`,
  `next_at`) instead of host float rows; `Drafter::target_inputs` fills `"hidden_at"` for prefill and verify (dropping
  all but the last row on stateless prefill, and auto-flushing complete pairs if repeated `k = 0` steps would wrap the
  ring); `ChainDrafter::target_outputs()` is empty. No code was taken from Xenithium; the design follows theirs.

### The host side's leftovers (round 2): the pool's wake, the n-gram table at load, timelines, segment tables: ours

What round 2's host measurement left (above), measured again and fixed where it was cheap. No idea or code of theirs.

- **The pool** (`util/parallel.cpp`): its workers slept on one condition variable and every parallel call woke all of
  them (`notify_all`), however few it used: on the B60 host's 192 threads a call on 2 threads took 200 to 270 us, on
  all of them 435. Each worker now sleeps on a semaphore of its own and a call wakes the ones it uses (participant i
  is worker i): 16.5 us on 2 threads, 60 on 32, 290 on all 192. Waking them as a tree (each woken worker waking two
  more) was slower up to 32 threads, each level a wake-up's latency, and is not kept. No decode step calls the pool;
  a Qwen4 prefill chunk's n-gram rows (32 threads) and an image's resize do.
- **The n-gram table at load**: `populate` reads Qwen4's 21.8 GB table into the page cache at load, of no use where
  the cache cannot keep it. It now runs only when the table is at most half the host's memory (`host_memory_bytes`:
  the physical memory, or the memory cgroup's limit when smaller); otherwise the rows fault in as steps read them,
  as before round 2, and the load says so. The B60 host (499 GiB) populates; ptl-86 (30 GiB) would not. Populating a
  part of it was not chosen: the rows fall at random, so a part spares the rest none of their faults.
- **Timelines** (`XS_SYCL_TIMELINE`): no growing event list and no host step quadratic in the run: a launch on a timed
  queue costs 22 us to submit against 4 untimed, flat over 64,000 launches with an event taken for each
  (`ext_oneapi_get_last_event`). The hang was a lost device. Qwen3.8-27B Q8_0 on two B60s lost it
  (UR_RESULT_ERROR_DEVICE_LOST) within the first few timed decode steps in every run at main (7 of 7, with or without
  `XS_SYCL_SYNC`, either card first), the kernel driver resetting the engine of the card that ran the first stage.
  The process then tore its sessions down and spun in the driver's free of its pinned memory (`zeMemFree` waiting on
  a lost device: the 100 % CPU), and the error never showed: the engine's reset of the failed sequence threw as well
  and took its place. Over the legacy Level Zero adapter (`SYCL_UR_USE_LEVEL_ZERO_V2=0`) the same runs complete, so
  the backend selects it when a timeline is asked for, unless the environment names an adapter; and the engine now
  logs a failed generation's error first and forgets the sequence's cache when its reset fails too. (Qwen3.5-4B on one
  card had hung once in eleven timed runs at main, at teardown.)
- **Segment tables** (`segment_tables`): a step of several sequences copied its three tables up from pageable vectors;
  now one copy from pinned memory the program owns, reused once the run before has waited.
- **Two cards' uploads** (about 150 us a stage of a Qwen3.8-27B decode step, one card's 11): the time is the first
  copy a run submits, whichever input it is (the rest take 4 us), and it is the card waking: a card idles while the
  other runs its stage (about 35 ms), and after 20 ms or more of idle the first command a queue takes costs 150 to 200
  us to submit, against 7 to 13 us after 5 ms (a two-context microbenchmark of a stage's copies and kernels, with the
  host waiting between runs). No change: nothing in the session makes the card idle, and keeping it busy would cost
  more than it saves.

### Block drafters (round 2): multi-row head_dim <= 128 flash attention, fused selector, one-bit head shortlist

In the comparison (section 35) DFlash 2 and DSpine (head_dim 128, 32 q / 8 KV heads, sliding window 2,048, 8 rows at
k = 7 or 16 rows at k = 15) hit three gaps on our SYCL backend:

- **8-row block attention on the per-row kernel.** `rows_path` sent steps of up to `kAttentionRowsMax` = 8 rows to
  `attention_rows` whenever `attention_rows_head_dim` covered the head dim (128 is). DFlash 2 at k = 7 runs 8 rows,
  so it took 472 us a layer on the B60 (460 us on the B390; 5 layers = 2.63 ms of a 9.49 ms block pass at 2K context),
  where our existing `flash_attention` (XMX 8-row tiles) takes 67 us (B60) / 107 us (B390). A sweep of head_dim 64 and
  128 across 1, 2, 4, 6, 8, 12 and 16 rows (causal and non-causal, window 2,048 and no window at 2K / 16K, f16 and
  int8 KV, plus Inkling 2's relative bias and sink) showed `flash_attention` beats `attention_rows` on both GPUs from
  2 queries over an f16 cache (2 to 10x on the B60, 1.1 to 6.2x on the B390) and from 8 queries over a quantized cache
  (1.4 to 3.0x even after decoding visible keys), while 1 query stays faster on `attention_rows`.
  `sycl_attention_paths.cpp` (`flash_replaces_rows`) now routes those shapes to `flash_attention` in `Auto` when XMX
  and `flash_attention_fits` hold, with `attention_matrix_path`, `attention_segments_fit`, `attention_half_out_shape`,
  `attention_scratch_bytes` and `attention_quantized_scratch_bytes` updated in lockstep so scratch billing matches
  dispatch. No code was taken from Xenithium's `df_attn`.
- **DFlash 2 selector and DSpine pairwise dot fused (idea from Xenithium's `df_select`).** `Drafter::selector_outputs`
  built 8 launches (concat, two codebook gathers, two broadcast products materializing `[n, 16, 16, 256]` f32 = 1.8 to
  3.9 MB, reduce_sum, add): 58 to 110 us on the B60 and 93 to 179 us on the B390. `sycl_be::dflash_selector`
  (`head/sycl_selector.cpp`, planned by `plan_dflash_selector` in `sycl_backend.cpp`) computes `scores [n, k, k]` in
  one launch (one work-group per draft row, `k` sub-groups loading the predecessor and hidden-scaled successor rows
  into local memory from f32, f16, q8 or q4 codebooks, then computing all `k x k` dot products plus unary logits in
  parallel): 18.3 us (q8) / 11.2 us (f16) at both 8 and 16 rows on the B60, 20 to 24 us (q8) / 13.8 us (f16) on the
  B390, faster than Xenithium's serial-walk `df_select` (22.5 to 47.2 us B60, 28.8 to 58.0 us B390). A companion
  `sycl_be::pair_dot` (`plan_pair_dot`) fuses DSpine's `ReduceSum(Mul(Reshape(a), Reshape(b)), 3)` into one launch
  (7.5 us B60, 8.5 to 10.4 us B390). The graph IR, `cpu-ref`, `convert` and output tensors (`candidates`, `scores`)
  stay unchanged. K1's pinned host staging already cut the host copy and walk from 699 to 726 us down to 47 to 54 us
  on the B60 (11 to 12 us on the B390), against 24 to 25 us for a single tiny pinned copy (what a device walk would
  still pay); walking on the device would save ~25 us at the cost of changing the `BlockDrafting` output contract, so
  the host walk stays.
- **Block head over a one-bit shortlist.** Reading the 248,320 x 5,120 `lm_head` over 7 draft rows took 3.30 ms on
  Qwen3.8-27B Q8_0 (1.68 ms on q4; 6.18 / 11.83 ms on the B390). Our existing `SignSketch` shortlist
  (`blocks::shortlist_head_rows`, 151 MiB one-bit sketch covering the full vocabulary) was extended to block drafters
  (`dflash::Drafter::build_block`, `--draft-shortlist`: default 256 for block drafters, 64 unchanged for MTP, 0 reads
  the full head). Two SYCL kernels make it fast at 7 to 15 rows:
  1. `sycl_be::sign_matmul` (`gemm/sycl_sign_matmul.cpp`) now has an XMX f16 DPAS path for `m >= 2` (K a multiple of
     512) that normalizes each row by its peak, permutes 16-column blocks and unpacks 1-bit signs to +-1.0f16 in 3
     bit-ops per pair, reading the 151 MiB sketch once per up to 16 rows instead of running scalar integer popcounts
     per row (1,691 to 632 us at 7 rows and 3,628 to 847 us at 15 rows on the B60; 2,789 to 1,493 us and 5,699 to
     1,565 us on the B390). Single-row MTP stays on the bandwidth-bound popcount path.
  2. `sycl_be::gather_dot` (`head/sycl_selector.cpp`, planned by `plan_gather_dot`) fuses
     `ReduceSum(Mul(Reshape(x, [T, 1, K]), Gather(W, ids)), 2)` over f32, f16, q8, q4 and Q8_0/Q4_0/Q4_1 weights
     using `quant_rows_dot` without materializing `[T, S, K]` f32 (7 x 256 candidates: 1,289 to 14 us on the B60,
     2,140 to 49 us on the B390).
  Measured acceptance on Qwen3.8-27B Q8_0 + DFlash 2 q4 across 24 prompts (2,719 generated tokens, 4,857 drafts):
  full head 2,017 / 4,857 (3.83 tok/verify), S = 64 dropped to 2,011 / 4,892 (3.80), S = 128 matched exactly at
  2,017 / 4,857 (3.83), and S = 256 matched exactly at 2,017 / 4,857 (3.83; 508 / 1,209 on the 6 prompts). S = 256
  costs only 20 us more than S = 128 with twice the recall headroom, so 256 is the block drafter default. Total
  7-row head + topk drops from 3.17 ms (q8) / 1.77 ms (q4) to 0.78 ms on the B60, and from 11.95 ms (q8) / 6.30 ms
  (q4) to 1.69 to 1.73 ms on the B390, matching or beating Xenithium's lossy 98,304-token `--draft-vocab` (1.33 ms q8
  / 0.79 ms q4 on the B60, 4.78 / 2.51 ms on the B390) without dropping high-ID tokens. Extending `TwoStageHead`'s q4
  copy to 7-15 rows was not taken: it costs 797 MiB (vs 151 MiB), does not help q4 target packs whose head is already
  q4, and certifying top-16 bounds is much tighter than top-1.

## Measured

### End to end, rounds 1 and 2 together (2026-12-10)

One Arc Pro B60 (two-card models: both, the pipeline split), the b60 container, `xpu-serve bench` through the same
script (`e2e.sh`, kept outside the repo) in one session: baseline main 6b8b504 (before the family folders), round-1
end 39f88fe, and round-2 end 1e237d7 (run twice as r2, base, r1, r2; each r2 cell the mean of the two runs, each run
the mean of warm runs 1 and 2 of 3). prefill tok/s / decode tok/s:

| case | baseline 6b8b504 | round 1 (39f88fe) | round 2 (1e237d7) | prefill vs base | decode vs base |
|---|---|---|---|---|---|
| Qwen4-35B-A3B q4, prompt 512 (ctx 4096, 128 gen) | 2,252 / 69.2 | 3,204 / 78.6 | 3,298 / 104.5 | +46 % | +51 % |
| Qwen4-35B-A3B q4, prompt 2,048 | 2,403 / 68.8 | 3,692 / 71.8 | 3,783 / 97.9 | +57 % | +42 % |
| Qwen4-35B-A3B q4, prompt 16,384 | 2,309 / 65.3 | 3,377 / 76.2 | 3,446 / 97.1 | +49 % | +49 % |
| Qwen4-35B-A3B q4, six chat prompts, plain | 927 / 70.5 | 956 / 79.6 | 1,091 / 104.7 | +18 % | +49 % |
| Qwen4-35B-A3B q4, six chat prompts, MTP k = 2 | 830 / 91.6 | 910 / 109.2 | 1,044 / 141.2 | +26 % | +54 % |
| Qwen4-35B-A3B q4, three 16K prompts, MTP k = 2 | 1,885 / 83.8 | 2,600 / 97.3 | 3,095 / 134.4 | +64 % | +60 % |
| Qwen3.5-4B q4, prompt 512 | 4,219 / 92.9 | 5,024 / 105.1 | 5,116 / 122.2 | +21 % | +32 % |
| Qwen3.5-4B q4, prompt 2,048 | 4,537 / 94.8 | 5,642 / 103.0 | 5,783 / 120.4 | +27 % | +27 % |
| Qwen3.5-4B q4, prompt 16,384 | 3,607 / 76.7 | 4,975 / 92.0 | 5,084 / 106.5 | +41 % | +39 % |
| Qwen3.5-4B q4, six chat prompts, plain | 1,553 / 100.0 | 1,688 / 104.0 | 1,771 / 121.7 | +14 % | +22 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 512 | 757 / 13.6 | 835 / 13.9 | 844 / 14.3 | +11 % | +5 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 2,048 | 887 / 13.5 | 1,005 / 13.9 | 1,030 / 14.3 | +16 % | +6 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 16,384 | 770 / 12.6 | 931 / 13.4 | 947 / 13.9 | +23 % | +10 % |

Additional formats and drafters in the same session (baseline 6b8b504 against round-2 end 1e237d7; two-card runs
with `SYCL_UR_USE_LEVEL_ZERO_V2=0`):

| case | baseline 6b8b504 | round 2 (1e237d7) | prefill vs base | decode vs base |
|---|---|---|---|---|
| Qwen4-35B-A3B q4, chat T=1 plain / MTP k = 2 (seed 7) | (no flag) | 1,093 / 103.9 ; 1,043 / 137.5 | | greedy speed |
| Qwen4-35B-A3B q4, chat T=0.8 top-k 40 MTP k = 2 | (no flag) | 1,041 / 136.8 | | |
| Qwen4-35B-A3B UD-IQ4_XS GGUF, 1xB60, prompt 2,048 | 1,822 / 55.0 | 2,233 / 68.7 | +23 % | +25 % |
| Qwen4-35B-A3B UD-IQ4_XS GGUF, 1xB60, chat plain / MTP | 523 / 56.8 ; 488 / 77.5 | 554 / 71.8 ; 538 / 102.8 | +6 / +10 % | +26 / +33 % |
| Qwen4-35B-A3B q8 pack, 2xB60, prompt 2,048 | 2,127 / 45.6 | 3,140 / 72.2 | +48 % | +58 % |
| Qwen4-35B-A3B q8 pack, 2xB60, chat plain / MTP k = 2 | 765 / 45.3 ; 645 / 64.9 | 880 / 75.5 ; 785 / 106.8 | +15 / +22 % | +67 / +65 % |
| Qwen4-35B-A3B Q8_0 GGUF, 2xB60, prompt 2,048 | 2,026 / 50.0 | 2,788 / 70.0 | +38 % | +40 % |
| Qwen4-35B-A3B Q8_0 GGUF, 2xB60, chat plain / MTP k = 2 | 703 / 40.7 ; 618 / 58.1 | 806 / 73.0 ; 762 / 103.8 | +15 / +23 % | +79 / +79 % |
| Qwen3.8-27B Q8_0 + DFlash 2 q4, 2xB60, six chat prompts | 252 / 41.2 (3.92/ver) | 266 / 48.6 (3.92/ver) | +6 % | +18 % |
| Qwen3.8-27B Q8_0 + DFlash 2 q4, 2xB60, prompt 2,048 | 824 / 77.7 (7.94/ver) | 949 / 97.2 (7.94/ver) | +15 % | +25 % |

Final gates of main 1e237d7 on the B60: CPU suite 842 / 842; device suites 157 / 157 at f16 and 157 / 157 at f32;
KL of Qwen4 q4 from fp32 (`perplexity --kl-base`, wiki512) 0.10094 +- 0.00498 (perplexity 6.929, same top token
86.76 %) against baseline 0.09893 +- 0.00477 (perplexity 6.954, same top token 86.76 %), within noise.


### End to end, the six adoptions together (2026-12-09)

One Arc Pro B60 (Qwen3.8-27B: both, the pipeline split), the b60 container, `xpu-serve bench` through the same
script before and after (`e2e.sh`, kept outside the repo): the baseline main 6b8b504 (before the family folders)
against main 39f88fe, run in one session as base, final, base, final; each cell the mean of the two runs, each run the
median of its warm runs 1 and 2 (of 3). prefill tok/s / decode tok/s:

| case | before | after | prefill | decode |
|---|---|---|---|---|
| Qwen4-35B-A3B q4, prompt 512 (ctx 4096, 128 generated) | 2,238 / 69.4 | 3,211 / 80.3 | +43 % | +16 % |
| Qwen4-35B-A3B q4, prompt 2,048 | 2,377 / 65.4 | 3,704 / 73.6 | +56 % | +13 % |
| Qwen4-35B-A3B q4, prompt 16,384 | 2,307 / 65.7 | 3,386 / 73.8 | +47 % | +12 % |
| Qwen4-35B-A3B q4, six chat prompts, plain | 928 / 71.3 | 1,027 / 79.7 | +11 % | +12 % |
| Qwen4-35B-A3B q4, six chat prompts, MTP k = 2 | 837 / 91.6 | 938 / 111.0 | +12 % | +21 % |
| Qwen4-35B-A3B q4, three 16K prompts, MTP k = 2 | 1,884 / 84.5 | 2,562 / 94.9 | +36 % | +12 % |
| Qwen3.5-4B q4, prompt 512 | 4,221 / 93.5 | 5,003 / 103.4 | +19 % | +11 % |
| Qwen3.5-4B q4, prompt 2,048 | 4,524 / 94.9 | 5,644 / 103.1 | +25 % | +9 % |
| Qwen3.5-4B q4, prompt 16,384 | 3,610 / 76.9 | 4,976 / 92.9 | +38 % | +21 % |
| Qwen3.5-4B q4, six chat prompts, plain | 1,566 / 101.9 | 1,692 / 104.1 | +8 % | +2 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 512 | 758 / 13.6 | 833 / 13.9 | +10 % | +2 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 2,048 | 886 / 13.5 | 1,000 / 13.8 | +13 % | +2 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 16,384 | 769 / 12.6 | 932 / 13.4 | +21 % | +6 % |

Where it comes from, per adoption (the same script after each merge; noisier, one session each): decode attention
Qwen3.5-4B decode +8 to +19 %; prefill attention 16K prefill +18 % (4B) and +9 % (27B); the gated residual Qwen4
prefill +15 to +16 %, decode +3 to +12 %; the MoE block Qwen4 prefill +8 to +13 %, decode +0 to +7 %; the decode GEMV
multi-row steps (Qwen3.5-4B 16 rows 17.4 to 14.0 ms, 32 rows 20.1 to 17.2 ms), plain decode unchanged; Gated DeltaNet
prefill +9 to +19 % on all three. Qwen3.8-27B's decode is its Q8_0 weights' reads over two cards, which no adoption
changed. Gates of main 39f88fe on the B60: device suites 144 / 144 at f16 and at f32; KL from fp32 (`perplexity
--kl-base`, wiki): Qwen4 q4 0.10008 +- 0.005 (before 0.09893; perplexity 6.935 against 6.954, the same top token 86.6
against 86.8 %), Qwen3.5-4B q4 0.03362 (0.03360): within the noise of rebuilt packs.


Kernel, one Arc Pro B60, device time of the attention launches and the gate's elementwise program (theirs: their
attention and merge, the gate in it), median of 40 calls over rotated cache copies, us (`bench` outside the repo:
our `attention` entry points with the session's plan, `paged` off = before):

Qwen3.8-27B's shape (24 query heads, 4 KV heads), before / after (theirs, exact numerics: bf16 or int8 cache, P in
two parts):

| rows | f16, 2K | f16, 16K | f16, 64K | int8, 2K | int8, 16K | int8, 64K |
|---|---|---|---|---|---|---|
| 1 | 67 / 34 (38) | 385 / 168 (201) | 1369 / 612 (649) | 66 / 27 (33) | 366 / 101 (140) | 1310 / 349 (423) |
| 3 | 155 / 42 (68) | 1119 / 181 (281) | 4340 / 634 (769) | 155 / 40 (64) | 1072 / 185 (234) | 4208 / 544 (728) |
| 8 | 455 / 63 (127) | 3881 / 260 (454) | 15449 / 904 (1186) | 454 / 65 (126) | 3722 / 300 (469) | 15179 / 1091 (1292) |
| 16 | 91 (kept) | 545 / 458 | 2412 / 1666 | 178 / 113 | 1307 / 565 | 5362 / 2077 |

Theirs runs up to 8 rows. At 1 to 8 rows ours takes 0.50 to 0.94 of their exact time. Their fast numerics (P in one
part; over int8, q.k on the codes) change little over an f16 cache (within 5 %) and are up to 27 % faster over int8 at
64K (380 / 562 / 945 us at 1 / 3 / 8 rows), where ours (exact) takes 0.92 / 0.97 / 1.15 of theirs. The int8 columns
are with the values scaled before f16 (below); folding the scale into P, as first written, was up to 10 % faster at 8
rows.

Qwen4-35B-A3B's and Qwen3.6-35B-A3B's shape (16 / 2), f16: 1 row 139 to 24, 391 to 95, 1311 to 319 us at 2K, 16K,
64K; 3 rows 237 to 32, 956 to 108, 3634 to 353; 8 rows 346 to 40, 2345 to 159, 9314 to 558; int8 alike (1 row 136 to
22, 382 to 63, 1288 to 194). Qwen3.5-4B's (16 / 4), f16: 1 row 139 to 32, 428 to 166, 1332 to 610; 3 rows 240 to 39,
986 to 176, 3681 to 620; 8 rows 346 to 49, 2374 to 200, 9277 to 695. At 64K one row reads the f16 cache at 420 GB/s
(92 % of the card's 456), ours before at 190.

Where ours stays: 9 to 16 rows over an f16 cache below 8,192 keys, where the GEMM path takes 0.89 to 1.15 of the paged
kernel's time (`kPagedManyRowsKeys`); over an int8 cache the paged kernel wins there too (1.25 to 3.65 times: the GEMM
path decodes the cache first). Over a cache of 20 keys at Qwen3.8-27B's shape the per-row kernel is 1 to 8 us faster
(one tile; kept on the paged kernel for one path).

Precision (relerr: max |out - ref| / max |ref| against a double reference over the stored keys and values): q in
f16 costs 1.9 to 2.5e-4 (ours before: 2 to 5e-7); with q as the kernel reads it the rest is 1.4 to 4e-7 over an f16
cache, and over an int8 one the values' rounding to f16 (1.8 to 2.4e-4, whatever their size; with the V scale folded
into P, as first written, 1 to 3e-5 for values near 1 and 1.4 to 3.6e-3 for values near 0.01). Every launch was
bit-identical to the one before it.

On the Arc B390 (ptl-86, oneAPI 2025.3, the kernel alone without the gate; ours before and theirs with it, from the
same comparison), Qwen3.8-27B's shape, before / after (theirs exact): f16 1 row 131 / 83 (101), 831 / 602 (646),
4446 / 2411 (2502) us at 2K, 16K, 64K; 3 rows 211 / 92 (121), 2090 / 659 (698), 8808 / 2505 (3016); int8 1 row 124 /
48 (62), 561 / 317 (332), 2599 / 1235 (1229); 3 rows 206 / 59 (101), 1625 / 339 (419), 7074 / 1306 (1352). The same
results bit for bit run to run, the same error against the double reference.

End to end on one B60 (Qwen3.8-27B Q8_0 on both, a pipeline), main (96241cd) against this, decode tok/s, the median
of the warm runs of `bench` (128 tokens after a prompt; six chat prompts with 256 tokens each; three prompts of 16K):

| case | before | after |
|---|---|---|
| Qwen3.5-4B q4, prompt 512 / 2,048 / 16K | 94.1 / 95.0 / 77.2 | 104.6 / 102.5 / 92.2 |
| Qwen3.5-4B q4, chat; with n-gram drafts | 101.9; 102.7 | 104.1; 105.0 |
| Qwen4-35B-A3B q4, prompt 512 / 2,048 / 16K | 70.1 / 64.8 / 65.6 | 69.5 / 67.3 / 65.9 |
| Qwen4-35B-A3B q4, chat; with MTP (k = 2) | 72.4; 90.2 | 72.3; 91.2 |
| Qwen4-35B-A3B q4, 16K prompts with MTP (k = 2) | 85.7 | 88.0 |
| Qwen3.8-27B Q8_0, two B60s, prompt 512 / 2,048 / 16K | 13.6 / 13.5 / 12.6 | 13.6 / 13.6 / 13.2 |
| Qwen3.8-27B Q8_0, two B60s, chat with MTP (k = 2) | 30.4 | 30.2 |

Prefill is unchanged (its steps take the GEMM paths and Qwen4's sparse attention as before). Qwen4 at 512, three
alternated runs each: 67.0, 67.3, 70.5 before against 74.1, 69.0, 73.0 (its sparse attention op of a decode step
0.44 to 0.10 ms; the step's device time 11.3 to 10.9 ms); its run-to-run spread on this shared box is a few per cent.
Qwen3.8-27B at short contexts spends under 1 % of its 73 ms step in attention. Greedy text over four prompts (96
tokens): Qwen3.5-4B and Qwen3.8-27B as before; Qwen4 (f16 and int8 caches) two of four as before, the others take a
near-tied synonym after 43 to 330 characters (its attention below the budget was QSA's, with q and P in two f16 parts:
f32 accuracy). Model parity against Hugging Face: Qwen3.5-4B's (image and text prompts, the MTP head) passes as
before, its text logits closer (max |diff| 0.0149 to 0.0100); Qwen4's q4 pack the same as before on every prompt but
two of under 16 tokens (cosine 0.981716 to 0.981708), the same greedy matches.

Prefill, the same bench (attention and the gate program; theirs with the gate in its finish), ms, Qwen3.8-27B's
shape: GEMM path / flash256 (theirs exact / fast):

| rows @ keys | f16 | int8 |
|---|---|---|
| 512 @ 2K | 1.70 / 0.92 (0.96 / 0.84) | 1.80 / 1.02 (1.00 / 0.62 int8-fast) |
| 2,048 @ 2K | 6.33 / 2.27 (2.10 / 1.86) | 6.43 / 2.48 (2.19 / 1.44) |
| 512 @ 16K | 17.6 / 6.73 (7.72 / 6.72) | 18.4 / 7.66 (8.02 / 4.76) |
| 2,048 @ 16K | 71.3 / 22.5 (25.7 / 22.4) | 72.1 / 25.6 (26.6 / 15.8) |
| 512 @ 64K | 63.5 / 26.6 (30.9 / 26.9) | 66.4 / 30.5 (32.0 / 18.9) |
| 2,048 @ 64K | 245.8 / 92.0 (106.8 / 92.8) | 248.4 / 105.7 (110.7 / 65.4) |

1.8 to 3.2 times the GEMM path at this shape, 1.7 to 4.4 times at Qwen4's (16 / 2) and Qwen3.5-4B's (16 / 4): 2,048
rows over 64K keys 238.2 to 54.9 ms (39 TFLOPS). Against theirs: as fast as their fast numerics from 16K, and at 2K
once the gate is counted (our gate program takes 0.6 ms at 2,048 rows: without it 1.68 against their 1.86 ms); their
int8-fast (q in int8, q.k on the codes) is 1.6 times faster over int8, a numerics change left out.

Numerics: relerr against a double reference over the stored keys and values (three rows, two heads a case) 3e-5 to
4.2e-4 against the GEMM path's 3.4e-5 to 7.5e-4 (both: q and P in f16, an int8 cache's values in f16), at or below it
in all 36 cases but four, which are within 3 %; with P in two parts 3e-5 to 4e-4: P in one part meets the GEMM path's
bar. An int8 cache's values enter as codes times their scales in f16, as in the decode kernel (theirs folds the V
scale into P: with values of a hundredth that took the error to 3 to 7e-3). KL against
the checkpoint (`xpu-serve perplexity --kl-base`): Qwen4's q4 pack over wiki at 512 (/xs/q4/base/wiki512.base) 0.09893
before, 0.09872 after (0.09822 with P in two parts; +- 0.0047); Qwen3.5-4B's q4 pack against main's run of the
checkpoint (2,048-token chunks in steps of 512) 0.03353 before, 0.03354 after; the checkpoint itself against main's run:
KL under 5e-6, the same top token at 100 % of 4,092 rows. Bit-identical run to run.

End to end on one B60 (Qwen3.8-27B Q8_0 on both), prefill tok/s, main (96241cd) / with the decode kernel (81f3caa) /
with this:

| case | main | decode kernel | prefill kernel |
|---|---|---|---|
| Qwen3.5-4B q4, prompt 512 / 2,048 / 16K | 4222 / 4513 / 3611 | 4214 / 4535 / 3611 | 4325 / 4724 / 4245 |
| Qwen4-35B-A3B q4, prompt 512 / 2,048 / 16K | 2238 / 2364 / 2309 | 2237 / 2412 / 2330 | 2265 / 2472 / 2325 |
| Qwen3.8-27B Q8_0, two B60s, prompt 512 / 2,048 / 16K | 758 / 886 / 769 | 757 / 887 / 770 | 767 / 903 / 840 |

Prefill gains where attention is a large part of a step (+18 % for Qwen3.5-4B at 16K, +9 % for Qwen3.8-27B; Qwen4 past
its budget keeps its sparse attention). Decode is unchanged: a Qwen4 verify over 16K-token prompts with its MTP head
takes 21.0 ms with either binary; its acceptance moved from 2.20 to 2.16 tokens a verify over those three prompts (the
prompts' numerics changed with the kernel), and its decode rate with it (85.4 to 84.2 tok/s, two runs each).
Qwen3.5-4B's image and text parity against Hugging Face passes as before (logits cosine 0.999997, the same greedy text);
Qwen4's q4 pack matches as before with an f16 cache, and with an int8 one one prompt of 1,703 tokens moved in cosine
against the fp32 release (0.824 to 0.771, the same greedy tokens) while the KL over wiki stayed (0.09974 to 0.09946 at
512, 0.08056 to 0.08063 at 4,096).

Qwen4's gated residual, one branch on one Arc Pro B60 (4 streams of 2048, rank 256, the down and up weights at the
q4 pack's g32 and the inject in f16 as the pack has them; bench outside the repo: our `sycl_be` calls as the session
makes them, before and after; theirs: Xenithium's own `hc_mixer` path `three` and `hc_mixer_rows` on their int8
weights, the same session), us, the median of three alternated rounds (rounds within 19 %). Decode: the device span
of the branch behind a backlog, median of 40; prefill: back to back.

| rows | before | after | theirs | q8 before / after |
|---|---|---|---|---|
| 1 | 33.2 | 16.7 | 17.4 | 35.4 / 17.8 |
| 2 | 38.8 | 20.1 | | 38.1 / 20.9 |
| 3 | 42.4 | 24.6 | 18.2 | 45.9 / 25.7 |
| 8 | 49.4 | 36.4 | 23.1 | 51.9 / 35.3 |
| 16 | 95 | 73 | | 90 / 72 |
| 64 | 116 | 71 | | 118 / 77 |
| 512 | 723 | 347 | 168 | 728 / 439 |
| 2,048 | 2,805 | 1,314 | 935 | 2,809 / 1,507 |

By kernel at 1 row: write + norm 2.2 us (the write and the norm 2.8 + 2.2 before), down + inject 11.8 (their two
GEMVs, unchanged), silu + up + read 8.8 (2.0 + 11.3 + 5.3). At 2,048 rows: write + norm 472 us (561 + 511),
down + inject 452 (988: dequantize and oneMKL for the down, x to f16 and oneMKL for the inject), silu + up + read 400
(17 + 288 + 425); theirs 251, about 280 and 377. Ours is faster than theirs at 1 row and 1.35 / 1.57 times it at 3 /
8 rows, where the down and the inject stay on our GEMVs (17 / 22 us against their 7.8 / 9.1: two launches, and
section 1's `xmx_prep`); 2.1 times at 512 rows and 1.4 times at 2,048: the f32 streams are twice the bytes of theirs,
and each lane dequantizing its codes costs more than their int8 widening. Every branch gives the same bits run to
run. Against the before path the read's output differs by 0.7 to 1.2e-4 at 1 to 8 rows (max |diff| / max |value|;
silu's output and the up weight in f16), 3.4 to 4.1e-4 past them (the normed streams too); the inject logits by
1e-5 past 8 rows (x in f16), by 1e-7 up to 8 (the same GEMVs over the norm's other rounding).

End to end on one B60 (`xpu-serve bench`, the Qwen4 q4 pack, the median of the warm runs; main at aca022c against
this branch, two runs of the whole table: they agree within the box's spread but for decode, below):

| case | main prefill / decode | after (run 1) | after (run 2) |
|---|---|---|---|
| prompt 512 | 2,265 / 70.7 | 2,474 / 78.0 | 2,618 / 73.6 |
| prompt 2,048 | 2,472 / 64.6 | 2,709 / 72.3 | 2,862 / 70.2 |
| prompt 16K | 2,325 / 67.5 | 2,564 / 70.0 | 2,681 / 71.0 |
| six chat prompts | 919 / 72.3 | 949 / 75.8 | 972 / 74.7 |
| the same, MTP k = 2 | 816 / 89.2 (2.19 a verify) | 868 / 97.5 (2.21) | 877 / 96.9 (2.20) |
| three 16K prompts, MTP k = 2 | 1,896 / 83.8 (2.16) | 2,064 / 92.4 (2.20) | 2,125 / 86.2 (2.12) |

Run 1 was before the inject joined the down launch (and with it the normed streams in f16), run 2 after: prefill 1.15 to
1.16 times main (1.09 to 1.10 in run 1; short chat prompts 1.06), decode 1.03 to 1.12 times in either. A decode step's
device time (`XS_SYCL_PROFILE`, 2,048-token prompt) is 12.12 ms on main and 11.01 ms with either (its gated residual
2.79 to 1.81 ms), so decode's spread between the runs is the box's, and with MTP the acceptance's (the prompts' numerics
changed). A 1,024-token prefill step, op by op: 433 to 357 ms. Qwen3.5-4B and Qwen3.8-27B (two B60s) as on main within
1.5 %, decode and prefill.

Numerics of the model: KL of the Qwen4 q4 pack from the fp32 base over wiki at 512 (`/xs/q4/base/wiki512.base`)
0.09893 +- 0.00477 on main, 0.09992 +- 0.00489 after (0.09788 before the normed streams went f16); the same top token
86.76 % and 86.57 %. Greedy text over four chat prompts (128 tokens) departs at near-tied words ("## Implementation"
/ "## The Function", "the moment" / "when") after 30 to 150 characters, the replies alike in content and form. The
tiny Qwen4 against transformers on the GPU: at f32 as on main (passes); at f16 the same case fails as on main
(chat_short's greedy 4 of 8 tokens); the sparse one runs on cpu-ref alone (the GPU's sparse attention is built for
Qwen4-35B-A3B's shapes), as on main. The device suites pass at f16 and f32.

The MoE block, Qwen4-35B-A3B's shapes (256 experts of 512, top 8, a shared expert of 512, hidden 2048) on one Arc
Pro B60 (bench outside the repo: the lt-kernel comparison's routing and hashed weights; before = the graph's ops as
main's session runs them, the same `sycl_be` calls; after = the router's MatMul and moe_block; the device span of the
block behind a busy kernel and a pass that evicts the caches, median of 21 calls (7 past 8 rows), three alternated
rounds within 2 %), us; theirs from the comparison (their own events, a harness of theirs, at their bytes):

| rows | q4 g32 (the pack's) before | after | q4 symmetric g128 (their bytes) before | after | theirs (W4A16) |
|---|---|---|---|---|---|
| 1 | 89.6 | 70.8 | 85.0 | 65.6 | 51.7 |
| 3 | 174.2 | 141.4 | 175.6 | 130.5 | 94.0 |
| 8 | 340.0 | 313.4 | 323.0 | 287.5 | 186.4 |
| 512 | 2,684 | 2,230 | 2,560 | 1,977 | 1,840 |
| 2,048 | 7,385 | 5,759 | 7,430 | 5,393 | 5,650 |

1.08 to 1.28 times faster at the pack's format, 1.12 to 1.38 at their bytes; past their W4A16 block at 2,048 rows, 1.07
times it at 512, 1.27 / 1.39 / 1.54 times it at 1 / 3 / 8 rows. By launch at 1 / 3 / 8 rows (device time of each
launch alone, g32): route 7.5 / 8.6 / 8.3, gate_up 33 / 85 / 171, down 22 / 52 / 121, combine 3 / 4 / 4.5 (the
router's GEMV 3.6 beside them); theirs route 12.3, gate_up 22.6 / 51 / 109, down 12.2 / 28 / 58, combine 1.8. At 2,048
rows: route 0.05 ms, grouping 0.03, x gathered 0.55, gate_up with the GLU 3.06, down 1.52, combine 0.45. The decode
outputs match an fp64 reference to 5 to 9e-7 (x and h in f32; before: 8.6e-7 at 1 row, 1.7e-4 from 3 rows, where the
shared expert's GEMV took x in f16), prefill to 1.7 to 2.4e-4 (as before); every call the same bits run to run.

What was tried and left out: their body ported as a lane per feature over our row-major banks (DPAS, x and h in f16 by
a lane layout): gate_up 42 us at 1 row and 280 to 400 at 8 rows, 40 and 266 with its arithmetic removed (the loads
alone); down 21 / 150 to 200. A lane per output feature for down's short K with h staged in local memory: 16 us
more at 1 row. Eight rows a down sub-group: spilled. The routing's dot product for the shared gate in the route's single
work-group: 15 us (32 serial loads); in the prep work-groups beside it: none.

End to end on one B60 (`xpu-serve bench`, the Qwen4 q4 pack, the median of the warm runs; main at 39032bb run in the
same session, mia-main, against this branch, prefill / decode tok/s):

| case | main | after |
|---|---|---|
| prompt 512 | 2,622 / 78.0 | 2,836 / 78.2 |
| prompt 2,048 | 2,853 / 70.3 | 3,216 / 75.3 |
| prompt 16K | 2,689 / 71.9 | 2,971 / 75.6 |
| six chat prompts | 976 / 75.6 | 999 / 78.5 |
| the same, MTP k = 2 | 893 / 98.6 (2.20 a verify) | 879 / 96.4 (2.15) |
| three 16K prompts, MTP k = 2 | 2,154 / 87.6 (2.12) | 2,338 / 97.2 (2.20) |

Prefill 1.08 to 1.13 times main; decode 1.00 to 1.07 (a decode step's device time, `XS_SYCL_PROFILE` after a
512-token prompt: 9.91 to 9.20 ms, the MoE 3.4 to 2.9 ms of it; a 512-token prefill step 200.5 to 180.7 ms). With MTP
the acceptance moved with the numerics (2.20 to 2.15 over the chat prompts, 2.12 to 2.20 over 16K ones), and the rate
with it. Qwen3.5-4B and Qwen3.8-27B (two B60s) as on main within 1 %.

Numerics of the model: KL of the Qwen4 q4 pack from the fp32 base over wiki at 512 (`/xs/q4/base/wiki512.base`) 0.09992
+- 0.00484 (main 0.09992); the same chunks in steps of 8 / 3 / 1 rows (the decode path, `perplexity --step`): main
0.10036 / 0.10076 / 0.09719, after 0.10068 / 0.10046 / 0.09809 (+- 0.005). The q8 pack on two B60s: 0.02298 to 0.02180,
in steps of 3 rows 0.02257 to 0.02309. Greedy text over four chat prompts departs at near ties (' provide' -0.843 /
' write' -0.865 becomes -0.861 / -0.855; ' He' -0.755 / ' The' -0.765 becomes -0.760 / -0.759), one prompt as before.
The tiny Qwen4 against transformers as on main (dense f32 passes; f16 and the sparse one as main, which the GPU's
shapes do not take). The device suites pass at f16 and f32 (139 each).

The quantized decode GEMV, one Arc Pro B60, us a call: the device span of the call's launches behind a busy kernel
after a pass that evicts the caches, the median of 15 calls, the median of four rounds run shape by shape, main and
this back to back (bench outside the repo: `matmul_quant` along the session's paths; before = main eb08b65, after =
this; theirs = Xenithium's `w4a16_gemm_rows` at their bytes, q4 symmetric g128 in their 1 KB tiles, timed the same
way). The pack's format (q4 affine g32), before / after:

| shape (N x K) | 2 | 3 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|
| 17408 x 5120 (Qwen3.8-27B gate, up) | 144 / 143 | 145 / 144 | 151 / 149 | 261 / 176 | 266 / 180 | 292 / 214 | 313 / 237 |
| 5120 x 17408 (its down) | 153 / 150 | 156 / 151 | 165 / 159 | 315 / 191 | 302 / 195 | 341 / 291 | 377 / 318 |
| 6144 x 5120 | 64.0 / 60.5 | 65.1 / 61.5 | 68.2 / 63.2 | 110 / 73.1 | 112 / 75.8 | 125 / 96.2 | 134 / 99.4 |
| 9216 x 2560 (Qwen3.5-4B gate, up) | 50.8 / 49.8 | 51.2 / 50.0 | 52.1 / 51.1 | 84.7 / 55.0 | 85.6 / 56.6 | 91.2 / 72.1 | 94.8 / 74.1 |
| 2560 x 9216 (its down) | 53.8 / 49.5 | 55.0 / 49.6 | 61.4 / 50.7 | 82.2 / 56.9 | 84.3 / 58.3 | 96.4 / 72.9 | 108 / 80.5 |
| 8192 x 2048 (Qwen4 GDN qkv) | 41.6 / 38.9 | 42.5 / 39.3 | 48.1 / 40.2 | 61.3 / 43.2 | 61.3 / 44.2 | 65.3 / 65.4 | 66.7 / 66.9 |
| 2048 x 4096 (Qwen4 out, o) | 27.9 / 24.9 | 29.8 / 24.6 | 40.0 / 24.4 | 38.5 / 27.5 | 38.8 / 28.1 | 42.3 / 42.3 | 44.8 / 44.7 |
| 2048 x 2048 | 20.1 / 15.9 | 20.5 / 15.7 | 25.5 / 15.4 | 23.8 / 17.0 | 23.8 / 17.4 | 25.0 / 25.0 | 25.8 / 25.8 |
| 248,320 x 2048 (Qwen4 lm_head) | 740 / 739 | 748 / 746 | 783 / 775 | 1308 / 868 | 1334 / 891 | | |

At 1 row both run the GEMV, unchanged: over ten alternated processes the fewest 137.4 / 137.7 us on 17408 x 5120
(each process's weight lands at 137 to 141 us or at 152 to 172, before and after alike), 41.8 / 42.0 on 9216 x 2560,
17.6 / 17.7 on 2048 x 4096.

At their bytes (q4 symmetric g128), before / after (theirs):

| shape | 2 | 8 | 16 | 32 |
|---|---|---|---|---|
| 17408 x 5120 | 131 / 124 (106) | 136 / 127 (108) | 228 / 147 (114) | 251 / 187 (138) |
| 9216 x 2560 | 50.7 / 42.5 (30.3) | 53.0 / 43.3 (31.4) | 83.0 / 46.2 (36.7) | 88.5 / 64.6 (45.0) |
| 8192 x 2048 | 43.8 / 34.3 (22.4) | 46.1 / 35.1 (23.2) | 61.1 / 38.0 (27.3) | 64.0 / 58.1 (35.8) |
| 2048 x 4096 | 30.7 / 22.7 (12.3) | 38.2 / 22.2 (12.8) | 37.8 / 24.8 (16.9) | 40.6 / 39.4 (20.6) |
| 2048 x 2048 | 25.3 / 14.7 (7.3) | 27.6 / 14.3 (7.9) | 23.3 / 15.9 (10.1) | 25.2 / 25.2 (12.2) |

After against before over 11 shapes (the above, 8192 x 2560, 4096 x 2048): q4 affine g32 1.00 to 1.66 times as fast
at 2 to 8 rows, 1.36 to 1.65 at 9 to 16, 1.00 to 1.37 at 17 to 32; q4 symmetric g128 1.06 to 1.93, 1.43 to 1.92,
1.00 to 1.41; q8 g64 1.00 to 1.54, 1.03 to 1.28, 0.98 to 1.00 (q8 keeps `quant_gemm` past 16 rows, as do the g32 and
g64 weights under the many-row bound). No shape and row count from 2 rows on takes longer than before by more than
2.2 %, and those are q8 at 32 rows, where both run `quant_gemm`. Around the register-file bound, at 256 registers
(from 32M elements) against before at 2 / 3 / 4 / 8 rows: 7168 x 5120 1.02 / 0.99 / 0.99 / 0.97, 8192 x 5120 1.01 /
0.98 / 0.98 / 0.97, 9216 x 5120 1.03 / 0.99 / 0.99 / 0.98 (medians of five rounds; at 2 rows the rounds spread 5 to
17 % and their fewest are equal); at 128 registers 9216 x 5120 took 1.02 to 1.09 times before's time, which put the
bound at 32M rather than the 48M first chosen. Ours against theirs at their bytes: 1.15 to 1.20 at 2 to 8 rows on the
big shapes (1.23 to 1.37 before), 1.22 to 1.36 at 12 to 16 (1.88 to 2.00), 1.31 to 1.78 at 24 to 32 (1.54 to 2.04);
on Qwen4's 2048-wide matrices 1.51 to 2.02 at 2 to 8 rows (1.95 to 3.48 before).

The first version of this change (22d5949) lost to main on the pack's g32 at 2 to 8 rows on the biggest matrices (1.03
to 1.09 times main's time: 17408 x 5120, 5120 x 17408, the q4 lm_head, 45 us of a 3-row Qwen4 verify) and at 24 to
32 rows on 2048 x 2048 and 4096 x 2048 (1.05 to 1.10): the first went to 256 registers by size, the second to
`quant_gemm` by the many-row bound. Compiling four chains beside `quant_gemm`, as first tried for the 256-register
launches, lost a fifth of their 24- to 32-row gain (a Qwen3.5-4B step of 32 rows, one session: 19.3 ms beside
`quant_gemm`, 17.4 for the first version, which compiled them in `sycl_xmx_gemv.cpp` as this does, 20.0 on main).

A gated MLP's gate | up with its product, us (before: the parts launch and `act_mul`; after: the GLU launch):

| gate, up (q4 affine g32) | 1 | 2 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| 2 x 9216 x 2560 (Qwen3.5-4B) | 77.5 / 72.0 | 87.0 / 85.4 | 89.5 / 88.3 | 157 / 102 | 178 / 135 |
| 2 x 17408 x 5120 (Qwen3.8-27B) | 272 / 256 | 271 / 270 | 283 / 274 | 521 / 334 | 647 / 445 |
| 2 x 512 x 2048 | 9.2 / 7.1 | 18.9 / 12.4 | 24.2 / 12.4 | 20.9 / 14.0 | 22.2 / 22.3 |

At one row the GLU is 1.04 to 1.31 times as fast as the parts launch and `act_mul` in every format (the same bits:
the outputs compared equal); from 2 rows 1.00 to 2.0 times (q4 affine g32 1.01 to 1.95 at 2 to 8 rows, 1.50 to 1.56
at 9 to 16, 1.00 to 1.51 at 17 to 32; past 16 rows the small ones take the parts launch on `quant_gemm`). Qwen3.5-4B's
gate | up (47M elements) runs at 256 registers up to 8 rows: at 128 it took 1.02 to 1.035 times before's time. At
their bytes (q4 symmetric g128) on 2 x 9216 x 2560: ours 61.7 / 74.3 / 75.9 / 81.5 us at 1 / 2 / 8 / 16 rows (before
70.3 / 82.6 / 85.7 / 151.2), theirs 58.2 / 58.9 / 60.4 / 67.2.

On the Arc B390 (ptl-86, oneAPI 2025.3, a box shared with other jobs: the fewest of eight rounds run shape by shape,
main and this back to back), with an integrated GPU's defaults (every weight at 256 registers up to 8 rows, the
matrix-engine GEMV up to 32 rows), the pack's g32, before / after:

| shape (N x K) | 2 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|
| 17408 x 5120 | 496 / 495 | 501 / 497 | 605 / 532 | 629 / 533 | 717 / 527 | 755 / 541 |
| 5120 x 17408 | 499 / 494 | 516 / 500 | 647 / 552 | 675 / 577 | 876 / 561 | 1016 / 609 |
| 9216 x 2560 | 140 / 139 | 143 / 140 | 187 / 151 | 190 / 152 | 230 / 165 | 238 / 169 |
| 2560 x 9216 | 146 / 141 | 156 / 144 | 182 / 151 | 186 / 150 | 282 / 165 | 302 / 178 |
| 8192 x 2048 | 104 / 104 | 111 / 105 | 123 / 111 | 124 / 112 | 131 / 134 | 141 / 142 |
| 2048 x 4096 | 60.3 / 57.6 | 72.9 / 59.2 | 81.7 / 65.1 | 84.2 / 66.5 | 99.8 / 99.1 | 106 / 105 |
| 2048 x 2048 | 32.7 / 32.3 | 38.2 / 33.0 | 44.0 / 36.6 | 44.6 / 37.6 | 48.8 / 48.6 | 51.8 / 51.8 |
| 248,320 x 2048 | 2863 / 2870 | 2883 / 2892 | 2982 / 2916 | 3014 / 2946 | | |

Over the 11 shapes: q4 affine g32 0.99 to 1.23 times as fast at 2 to 8 rows, 1.02 to 1.31 at 9 to 16, 0.98 to 1.71
at 17 to 32; q4 symmetric g128 1.01 to 1.31, 1.05 to 1.42, 0.99 to 1.47; q8 g64 0.99 to 1.16, 1.01 to 1.27, 0.98 to
1.03; the GLU (q4 affine g32) 1.00 to 1.29, 1.08 to 1.19, 1.00 to 1.45. No shape and row count takes longer than
before by more than 2.5 %, and those run the same kernel in both (the 1-row GEMV, `quant_gemm`). At 128 registers,
the B60's choice for smaller weights, the B390 took up to 1.12 times main's time (5120 x 17408 q8 at 8 rows; the g32
1.03 to 1.06 at 2 rows on 17408 x 5120, 5120 x 17408 and 2048 x 2048), so it runs every weight at 256; and past 8
rows, where it kept `quant_gemm` until measured, the matrix-engine GEMV is as fast or faster at every shape, so it
takes them. Its device suites pass at f16 and f32 (140 each: the case that reserves the most memory the driver
reports free cannot get it on this shared box, which holds 31 GB for the system and the GPU; it does not touch the
quantized matmuls).

One step of N rows end to end (`xpu-serve bench`, a prompt of N tokens: one step from an empty cache, the median of
the warm runs, two alternated rounds, ms), main / this:

| rows | 3 | 8 | 16 | 32 |
|---|---|---|---|---|
| Qwen3.5-4B q4, B60 | 11.4 / 11.1 | 12.6 / 11.6 | 17.4 / 14.0 | 20.1 / 17.2 |
| Qwen4-35B-A3B q4, B60 | 16.7 / 16.0 | 24.4 / 23.5 | 33.0 / 31.6 | 41.5 / 41.6 |
| Qwen3.5-4B q4, B390 | 29.7 / 29.1 | 30.7 / 29.6 | 36.7 / 32.5 | 46.4 / 36.2 |

`XS_SYCL_PROFILE` of the Qwen3.5-4B steps on the B60 (host-timed ops, with the first version, whose step times this
matches): 16 rows 21.0 to 17.3 ms, 32 rows 24.6 to 20.8 ms; the MLP front at 16 rows 5.41 (two matmuls) + `act_mul`
to 3.78 ms (the GLU). Qwen4's steps past 8 rows are
mostly its MoE block. End to end on one B60 (`e2e.sh`, Qwen4 and Qwen3.5-4B, main run in the same session): decode
and prefill as main within its spread (Qwen4 p512 / 2,048 / 16K decode 84.4 / 77.8 / 74.0 main, 83.0 / 77.9 / 75.3
this; chat with MTP 101.2 main, 104.9 this at 2.15 / 2.17 tokens a verify; Qwen3.5-4B 92.2 to 105.2 on both, its
short chat prompts' prefill 1,561 to 1,640 tok/s). On the B390 Qwen3.5-4B decodes as main (35.4 / 35.5 tok/s after a
512-token prompt, 36.4 / 36.4 over six chat prompts with n-gram drafts), and those prompts' prefill goes from 620 to
669 tok/s. Qwen3.8-27B Q8_0 on two B60s, whose block formats share only the prep (measured with the first version):
767 / 13.7, 905 / 13.7 and 845 / 13.3 prefill / decode tok/s at 512, 2,048 and 16K against 765 / 13.6, 904 / 13.6
and 841 / 13.2 after the MoE block.

Numerics: relerr against fp64 over the stored weights with x in f16: 1e-5 at 2 to 32 rows (`quant_gemm` before:
1.5 to 2.2e-4 past 8 rows); the 1-row GEMV and the GEMV's GLU give the bits they gave. KL from the fp32 base,
`xpu-serve perplexity --kl-base`, main / this (chunks run in steps of 512, 1, 3, 8, 16 and 32 rows: prefill, the GEMV,
the matrix-engine GEMV at one, two and four chains): Qwen4 q4 pack (wiki512.base) 0.09992 / 0.09992, 0.09809 /
0.09809, 0.10046 / 0.09864, - / 0.10068, 0.10145 / 0.09885, 0.09995 / 0.09995 (+- 0.005); Qwen3.5-4B q4 pack against
main's run of the checkpoint (4 chunks of 2,048) 0.03361 / 0.03361, 0.03358 / 0.03358, 0.03360 / 0.03359, - /
0.03360, 0.03358 / 0.03359, 0.03360 / 0.03365 (+- 0.0049). Model parity as main (the tiny Qwen3.5 VL at f32 and f16,
the Qwen3.5-4B MTP head pass; the tiny Qwen4 and the Qwen4 q4 pack fail as on main with the same numbers but the two
shortest Qwen4 prompts, cosine 0.981714 to 0.981688 and 0.964493 to 0.966433, the same greedy matches). The device
suites pass at f16 and f32 on the B60 (141 each: two new cases, every row count from 1 to 32 at six formats under
both register files, and the GLU), and the CPU tests (822).

The Gated DeltaNet layer between its projections, one Arc Pro B60, us (bench outside the repo: the layer's ops as the
session runs them, main ab1ef36 built against its own tree; the device span behind a busy kernel at 1 to 8 rows,
median of 40; back to back at 512 and 2,048 rows; the median of three alternated rounds); theirs from the comparison
(their core launch, their prefill stages). q4: Qwen4-35B-A3B's and Qwen3.5-4B's shape (16 key heads, 32 value heads
of 128); q38: Qwen3.8-27B's (16, 48). A step at 1 to 8 rows: conv to gated norm; a speculative round: the step and
the replay of a cut (main: keep and a replay launch at the truncate; now: the step holds its rows and the next one
runs them first):

| case | q4 main | q4 now | q4 theirs | q38 main | q38 now | q38 theirs |
|---|---|---|---|---|---|---|
| decode, 1 row | 25.4 | 23.4 | 16.9 | 30.7 | 28.8 | 29.6 |
| verify of 3 rows, 1 kept | 43.4 | 26.0 | 21.4 | 50.3 | 32.2 | 39.8 |
| verify of 3 rows, all kept | 33.2 | 27.1 | 24.9 | 38.3 | 32.8 | 46.7 |
| verify of 8 rows, 1 kept | 51.3 | 31.0 | 36.8 | 59.7 | 38.5 | 76.3 |
| verify of 8 rows, all kept | 40.3 | 36.0 | 46.4 | 47.7 | 42.9 | 94.7 |
| prefill 512 rows | 1,098 | 458 | 574 | 1,283 | 665 | 727 |
| prefill 2,048 rows | 4,784 | 1,705 | 1,887 | 5,348 | 2,429 | 2,603 |

At 2,048 rows (q4): the conv, slices and gates 1,105 + 378 + 8 us became the prep's 372; the recurrence 2,776 the
scan's 991 (the lanes kernel over prepared rows 1,960); the norm and gate 518 the one pass's 343. Theirs: prep 556,
scan 1,298, norm 32 (their norm folded into the scan's output). The scan pays from 64 rows on the q4 shape (45 against
55 us) and from 128 on the q38 one (112 against 134); the bound is 128 rows for both. At one row the prep (3.6 us)
does what the conv and the gates did (5.5), the recurrence takes what it took; theirs, one fused core, is 1.4 times
faster there on the B60, ours faster from 3 rows held whole.

On the Arc B390 (ptl-86, the same bench, three rounds), main / now (theirs): q4 decode 1 row 35.3 / 32.0 (51.7);
verify of 3 rows with 1 kept 61.1 / 37.1, of 8 rows 71.8 / 46.1 (56.7 and 97.3); prefill 512 rows 1,697 / 1,151
(1,182), 2,048 rows 7,417 / 4,429 (4,198). The scan there: q4 at 2,048 rows 2,395 against the lanes kernel's 2,973
us, but q38 3,269 against 3,078 (the pre's 104 KB a chunk and head written and read again weigh more on 115 GB/s),
so an integrated GPU runs it for 32 value heads or fewer.

End to end on one B60 (`e2e.sh`, the median of the warm runs; main at ab1ef36 run in the same session; Qwen3.8-27B
Q8_0 on two B60s, a GGUF file: its tiled heads), prefill / decode tok/s:

| case | main | now |
|---|---|---|
| Qwen4-35B-A3B q4, prompt 512 / 2,048 / 16K | 2,846 / 3,184 / 2,970; 78.0 / 74.1 / 74.5 | 3,229 / 3,689 / 3,381; 86.1 / 71.7 / 73.3 |
| Qwen4 q4, six chat prompts; with MTP (k = 2) | 1,001 / 78.4; 916 / 103.2 (2.17 a verify) | 1,041 / 82.9; 945 / 109.2 (2.24) |
| Qwen4 q4, three 16K prompts with MTP (k = 2) | 2,299 / 96.8 (2.22) | 2,551 / 97.7 (2.14) |
| Qwen3.5-4B q4, prompt 512 / 2,048 / 16K | 4,322 / 4,725 / 4,248; 104.1 / 102.6 / 92.0 | 5,006 / 5,641 / 4,972; 104.4 / 104.3 / 92.2 |
| Qwen3.5-4B q4, chat; with n-gram drafts | 1,642 / 104.1; 1,639 / 105.1 | 1,687 / 103.8; 1,687 / 105.9 |
| Qwen3.8-27B Q8_0, two B60s, prompt 512 / 2,048 / 16K | 765 / 906 / 846; 13.8 / 13.7 / 13.3 | 833 / 1,004 / 930; 13.9 / 13.9 / 13.4 |

Prefill 1.13 to 1.16 times main for Qwen4, 1.16 to 1.19 for Qwen3.5-4B, 1.09 to 1.11 for the 27B. Decode is as main:
a Qwen4 decode step's device time (`XS_SYCL_PROFILE`, after a 2,048-token prompt) is 10.32 ms on main and 10.24
with this, and three more alternated rounds of Qwen4's decode after 2,048 and 16K tokens gave 71 to 80 tok/s for
both (the box's spread). With MTP a round takes 20.9 to 21.2 ms on main and 20.4 to 20.5 ms now over the chat prompts
(22.8 to 23.0 and 21.8 to 22.0 over the 16K ones), while the acceptance moved with the numerics (2.17 to 2.24 and
2.22 to 2.14 tokens a verify). On the Arc B390 (Qwen3.5-4B's checkpoint, f16, two rounds): prefill 2,520 to 2,650
tok/s at 512 tokens and 2,621 to 2,824 at 2,048; decode (12.6 to 12.7), a step of 3 or 8 rows and chat with n-gram
drafts as main.

Numerics: the prep and the lanes kernel are f32 as before (relerr 1e-7 to 4e-7 against a double recurrence over the
same rows); the scan 3.2 to 5.5e-4 (f16 DPAS operands; bf16 as theirs would give about 3e-3). KL of the q4 packs from
the checkpoint (`perplexity --kl-base`, chunks in steps of 512 rows: the scan; 3 and 1: the verify's and the decode
path), main / now (main's 1-row figures from the decode GEMV's measurements, the others from this session): Qwen4
(wiki512.base) 0.09992 / 0.10008, 0.09864 / 0.10014, 0.09809 / 0.09874 (+- 0.005); Qwen3.5-4B (a base of main's run
of the checkpoint) 0.03361 / 0.03362, 0.03359 / 0.03360, 0.03358 / 0.03358.
Greedy text over four chat prompts (128 tokens): Qwen3.5-4B q4 as main on all four; Qwen4 q4 on one, the others take
a near synonym after 153 to 270 characters ("known as" / "called"). Model parity as main (the tiny Qwen3.5 VL at f32
and f16 and the Qwen3.5-4B MTP head pass, the same numbers to 1e-4; the tiny Qwen4 dense at f32 passes; the tiny Qwen4
at f16, the sparse one and the Qwen4 q4 pack fail as on main, the q4 pack's greedy matches as main's on six of seven
prompts, chat_short 5 of 17 tokens where main matched 17). The device suites: 144 of 144 at f16 and f32 on the B60
(141 on main and three new cases), 143 of 143 on the B390 (the case that reserves the most memory the driver reports
free left out, as before: the shared box cannot give it).

### Round 2: the host side of a step (2026-12-09)

Host time inside the engine on one Arc Pro B60 (the Qwen4-35B-A3B q4 pack unless named), `bench` with timers around
each part of a step and a wait for the device before the downloads, so that a download is its copy alone; medians
over the steps, us, main aa741c7 / now. A sampled step: temperature 0.8, top-k 40; two sequences: `--sequences 2`
over the chat prompts; Qwen3.8-27B Q8_0 on two B60s: each card's run (its stage):

| step | n-gram rows | uploads | downloads, the device done | the step |
|---|---|---|---|---|
| Qwen4 decode, a token | 1,730 / 4 | 43 / 11 | 909 / 9 | 13,984 / 11,196 |
| Qwen4 decode, a sampled token | 780 / 8 | 36 / 16 | 951 / 429 | 12,058 / 10,650 |
| Qwen4 MTP verify, 3 rows | 1,630 / 25 | 47 / 12 | 1,371 / 62 | 17,224 / 14,306 |
| Qwen4 MTP draft, a chained one | - | 36 / 8 | 1,211 / 25 | 2,069 / 846 |
| Qwen4 MTP round of 2 drafts | 1,630 / 25 | | | 21,908 / 16,153 |
| Qwen4 two sequences, a decode step | | 38 / 10 | 871 / 9 | |
| Qwen4 prefill chunk, 1,024 tokens | 2,717 / 1,000 | 2,486 / 1,331 | 990 / 15 | 268,833 / 267,012 |
| Qwen4 prefill chunk, 2,048 tokens | 2,949 / 3,223 | 2,153 / 2,793 | 489 / 26 | 509,716 / 509,234 |
| Qwen4 MTP prefill chunk, 1,024 tokens: its hidden rows | | 5,271 / 3,887 | 19,588 / 18,462 | |
| Qwen3.5-4B q4 decode, a token | - | 10 / 6 | 492 / 8 | 9,798 / 9,233 |
| Qwen3.8-27B Q8_0 decode, a token: card 0, card 1 | - | 154, 154 / 150, 149 | 494, 438 / 20, 9 | 71,988 / 71,404 |

The prefill chunks' rows are medians of three chunks (2,048 tokens: 2.0 to 12.6 ms at main, 1.1 to 12.0 now, the
first run's the slowest); a chunk's rows are a fraction of a percent of it either way. Submitting a Qwen4 decode
step's launches took 4.9 ms at main and 2.7 now, overlapped with the device.

End to end on one B60 (Qwen3.8-27B: both), `bench` through the script of round 1 (`e2e.sh`, kept outside the repo):
main aa741c7 against this branch, run in one session as main, this, main, this; each cell the mean of the two runs,
each run the median of its warm runs 1 and 2 (of 3). prefill tok/s / decode tok/s:

| case | main | now | prefill | decode |
|---|---|---|---|---|
| Qwen4-35B-A3B q4, prompt 512 (ctx 4096, 128 generated) | 3,226 / 82.1 | 3,258 / 99.2 | +1 % | +21 % |
| Qwen4-35B-A3B q4, prompt 2,048 | 3,726 / 77.2 | 3,758 / 89.5 | +1 % | +16 % |
| Qwen4-35B-A3B q4, prompt 16,384 | 3,378 / 74.5 | 3,406 / 86.3 | +1 % | +16 % |
| Qwen4-35B-A3B q4, six chat prompts, plain | 1,038 / 82.0 | 1,090 / 99.8 | +5 % | +22 % |
| Qwen4-35B-A3B q4, six chat prompts, MTP k = 2 | 920 / 109.7 | 986 / 139.6 | +7 % | +27 % |
| Qwen4-35B-A3B q4, three 16K prompts, MTP k = 2 | 2,556 / 96.8 | 2,582 / 118.0 | +1 % | +22 % |
| Qwen3.5-4B q4, prompt 512 | 5,015 / 103.5 | 5,047 / 109.7 | +1 % | +6 % |
| Qwen3.5-4B q4, prompt 2,048 | 5,636 / 102.0 | 5,662 / 108.4 | +0 % | +6 % |
| Qwen3.5-4B q4, prompt 16,384 | 4,974 / 92.1 | 4,994 / 96.8 | +0 % | +5 % |
| Qwen3.5-4B q4, six chat prompts, plain | 1,688 / 104.4 | 1,733 / 110.2 | +3 % | +6 % |
| Qwen3.5-4B q4, six chat prompts, prompt lookup | 1,694 / 106.6 | 1,730 / 112.3 | +2 % | +5 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 512 | 836 / 13.9 | 834 / 14.0 | -0 % | +1 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 2,048 | 1,000 / 13.9 | 1,006 / 14.0 | +1 % | +1 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 16,384 | 931 / 13.4 | 930 / 13.6 | -0 % | +1 % |

Qwen4's decode token went from 12.2 to 10.1 ms at a 512-token prompt and its MTP round from 21.9 to 16.2 ms, the host
time removed; two sequences at once (`--sequences 2`, chat prompts; one run each of the timed builds) 102 to 133 tok/s
in all, with MTP 129 to 174.
Gates: the device suites 145 / 145 at f16 and at f32 on the B60 (main's 144 and the staging case), 144 / 144 at f16
and at f32 on the Arc B390 (the case that reserves the most memory the driver reports free left out, as before); greedy
text as main's over six chat prompts of 128 tokens for Qwen4 q4 plain and with MTP k = 2 and for Qwen3.5-4B q4, over
three of 64 for Qwen3.8-27B Q8_0 on two cards; sampled text (temperature 0.8, top-k 40, a seed) as main's for Qwen4
plain and with MTP and for Qwen3.5-4B; KL of the Qwen4 q4 pack from fp32 0.10008, as main. On the Arc B390
(Qwen3.5-4B's checkpoint at f16, main, this, main, this) decode stayed at 12.6 to 12.7 tok/s and prefill within the
runs' spread (2,642 to 2,713 tok/s at a 512-token prompt): a token there is 79 ms of the device's and the host time
removed tens of microseconds; the greedy text over four chat prompts is main's.

### Round 2: Qwen4's sparse attention at decode and verify (2026-12-09)

Kernels, one Arc Pro B60, f16 cache: device time of the selection's and the attention's launches a call at Qwen4's
shapes (16 query heads, 2 KV heads of 256, an indexer of 4 heads of 128, groups of 4, 512 of them), median of 40
calls behind a busy queue with L2 flushed by reads before each (`qsa_test bench`, outside the repo), us, main
6683497 / now; theirs: their native QSA decode (`qsa_decode` at 24 query heads, the only grouping it takes: its
selection costs the same, its attention more) through the comparison's bench, their prep left out:

| context, queries | score | resolve | attention + combine | span | theirs: score, select, attention + merge, span |
|---|---|---|---|---|---|
| 4K, 1 | 50.9 / 11.1 | 49.8 / 28.7 | 47.8 / 28.0 | 150.8 / 70.2 | 6.2, 15.0, 23.9, 45.3 |
| 4K, 3 | 75.4 / 13.0 | 50.5 / 31.1 | 56.0 / 45.1 | 184.3 / 91.7 | 6.5, 16.4, 45.2, 68.3 |
| 4K, 8 | 80.2 / 13.3 | 50.8 / 30.5 | 68.2 / 66.5 | 201.3 / 112.8 | 7.0, 14.7, 85.5, 107.5 |
| 16K, 1 | 51.1 / 12.3 | 56.7 / 26.3 | 49.4 / 27.9 | 159.5 / 68.9 | 7.2, 25.2, 24.9, 57.6 |
| 16K, 3 | 75.5 / 13.9 | 56.2 / 26.3 | 62.0 / 55.7 | 196.1 / 98.5 | 7.5, 24.6, 54.2, 86.7 |
| 16K, 8 | 79.7 / 16.0 | 57.3 / 26.6 | 87.9 / 85.8 | 227.4 / 131.1 | 8.5, 25.1, 116.5, 150.4 |
| 64K, 1 | 52.6 / 19.9 | 89.0 / 29.0 | 49.8 / 28.1 | 193.6 / 79.3 | 14.6, 21.6, 25.6, 62.2 |
| 64K, 3 | 76.4 / 30.2 | 88.9 / 30.2 | 65.3 / 61.2 | 233.0 / 124.3 | 15.6, 22.6, 58.8, 97.3 |
| 64K, 8 | 88.2 / 51.0 | 88.9 / 30.3 | 109.8 / 107.8 | 289.5 / 191.6 | 18.3, 22.7, 139.7, 181.0 |

The resolve column counts the fallback launch (0.7 to 1.2 us). Over an int8 cache the spans are 148.9 / 66.2,
157.4 / 65.8 and 191.9 / 76.8 at one query and 4K / 16K / 64K (theirs 46.2, 58.6, 63.6), 187.4 / 88.4 at three and
16K. Their kernels are as fast with L2 warm; ours are faster then (16K, one query: 53.4 against their 57.6; 64K
59.4 against 62.2). Three queries (an MTP verify of two drafts): the decode attention kernel and the per-unit one tie
on the B60 (the decode kernel 45.5 / 54.9 / 60.9 at 4K / 16K / 64K, the per-unit one with the new combine 49.2 /
55.6 / 59.6); from four the per-unit one is faster (8 queries at 16K: 86 against 118).

The same on the Arc B390 (ptl-86, 16 query heads), the per-unit attention kernel with the new combine
(`qsa_decode_rows` 0), us, main / now:

| context, queries | score | resolve | attention + combine | span |
|---|---|---|---|---|
| 4K, 1 | 34.4 / 10.2 | 42.5 / 25.7 | 57.9 / 50.9 | 135.4 / 88.2 |
| 16K, 1 | 36.2 / 17.1 | 48.6 / 24.0 | 58.3 / 50.9 | 143.8 / 93.2 |
| 64K, 1 | 60.8 / 52.5 | 76.5 / 25.0 | 58.2 / 50.4 | 196.6 / 129.2 |
| 16K, 3 | 49.0 / 18.9 | 48.6 / 23.9 | 123.0 / 116.7 | 221.1 / 160.8 |
| 64K, 3 | 73.3 / 64.3 | 77.0 / 25.5 | 132.0 / 125.4 | 283.5 / 216.3 |
| 16K, 8 | 55.2 / 30.3 | 49.3 / 23.6 | 234.2 / 231.3 | 339.6 / 286.1 |
| 64K, 8 | 80.4 / 91.2 | 77.6 / 25.2 | 308.4 / 304.5 | 466.9 / 422.6 |

(The score at 64K and 8 queries is slower there, four pairs of tokens each reading the group keys, the selection
faster.) The decode attention kernel's launch on the B390: 56 to 57 us at one query against the per-unit kernel's
48 to 49, 132 against 114 at three.

In Qwen4's decode step (q4 pack, 16K prompt, `XS_SYCL_PROFILE`): SparseAttention 1.61 to 0.72 ms of the step's
device time (10 layers), the step 10.66 to 9.76 ms.

End to end on one B60, `bench` through the round's script with two cases more (decode past the budget at 32K, plain
and MTP k = 2), main 6683497 and this branch in one session as main, this, main, this; each cell the mean of the two
runs' warm runs 1 and 2 (of 3). prefill tok/s / decode tok/s:

| case | main | now | prefill | decode |
|---|---|---|---|---|
| Qwen4-35B-A3B q4, prompt 512 (ctx 4096, 128 generated) | 3,272 / 99.5 | 3,271 / 99.4 | -0 % | -0 % |
| Qwen4-35B-A3B q4, prompt 2,048 | 3,755 / 89.5 | 3,748 / 93.4 | -0 % | +4 % |
| Qwen4-35B-A3B q4, prompt 16,384 | 3,405 / 86.3 | 3,412 / 92.9 | +0 % | +8 % |
| Qwen4-35B-A3B q4, prompt 32,768 (ctx 34,816) | 3,327 / 85.5 | 3,325 / 92.5 | -0 % | +8 % |
| Qwen4-35B-A3B q4, six chat prompts, plain | 1,090 / 99.9 | 1,092 / 99.8 | +0 % | -0 % |
| Qwen4-35B-A3B q4, six chat prompts, MTP k = 2 | 998 / 139.8 | 993 / 139.4 | -1 % | -0 % |
| Qwen4-35B-A3B q4, three 16K prompts, MTP k = 2 | 2,597 / 118.0 | 2,631 / 129.4 | +1 % | +10 % |
| Qwen4-35B-A3B q4, prompt 32,768, MTP k = 2 | 2,717 / 151.2 | 2,706 / 161.2 | -0 % | +7 % |

A decode token at 16K went from 11.6 to 10.8 ms. Below the budget (the 512-token prompt and the chat prompts) nothing
changed: those steps attend densely, on the paged and flash kernels.

Gates: the device suites 147 / 147 at f16 and at f32 on the B60 (main's 145 and the two new cases); the CPU suite 828
/ 828; KL of the Qwen4 q4 pack from fp32 0.10008, as main (its 512-token chunks stay below the budget); greedy text
as main's over six chat prompts of 128 tokens, plain and with MTP k = 2 (below the budget: the same kernels). Over
three 16K prompts of 128 tokens, plain: two as main's, the third a near synonym after 430 characters; with MTP k = 2
one as main's, two after 78 and 101 characters. The attention's sums are reordered by the decode kernel's split (f32
accurate either way: under 3e-6 of a row from fp64), and the 101-character fork is one main takes itself between its
plain and MTP runs (main's plain run writes the word this branch's MTP run writes). The selection equals the fp64
reference in every case of the bench (1, 3, 8, 600 and 2,048 queries over 100 to 65,536 tokens, keys of exactly 0,
duplicated keys, and the fallbacks forced by small caps) on the B60 and the B390, bit for bit run to run.

### Round 2: the decode step's launches (2026-12-09)

A decode step by kinds of op on one Arc Pro B60 (`XS_SYCL_PROFILE`: each kind's launches replayed back to back, so
their sum leaves out the gaps between kinds and the register-file changes), main 04661ad / now, ms a step (launches;
a sibling matmul run in its leader's launch counted). The untimed step is `bench`'s decode rate; the gap is the
untimed step less the kinds' sum. Register files: every kind runs at 128 registers but the attention (the paged
kernel, ESIMD at 256; Qwen4's sparse attention past 2,051 keys, 256) and, at 2 to 8 rows, the lm_head (the
matrix-engine GEMV at 256 from 32M elements); before, the GDN recurrence ran at 256 too (a lane held a column over
every key).

| family | Qwen4 decode | Qwen4 MTP verify (3 rows) | Qwen3.5-4B decode | Qwen3.8-27B card 0 / card 1 |
|---|---|---|---|---|
| GDN layer (conv, gates, recurrence, gated norm; a, b) | 0.731 (151) / 0.540 (31) | 0.913 (148) / 0.785 (28) | 0.594 (120) / 0.434 (24) | 0.676 / 0.597, 0.641 / 0.569 |
| residual add and norm | 0.017 (5) / 0.017 (5) | 0.014 / 0.019 | 0.211 (129) / 0.153 (66) | 0.256 (128) / 0.199 (65), 0.249 / 0.190 |
| MoE block, gated residual, matmuls, lm_head, attention, other | 8.383 / 8.374 | 12.483 / 12.649 | 7.730 / 7.722 | 32.004 / 31.988, 35.095 / 35.079 |
| kinds' sum | 9.131 / 8.931 | 13.410 / 13.453 | 8.535 / 8.309 | 32.94 / 32.78, 35.99 / 35.84 |
| untimed step (bench) | 10.06 / 9.60 | a round 16.1 / 15.6 | 9.12 / 8.67 | 71.4 / 70.9 (both cards) |
| gap (untimed less kinds) | 0.93 / 0.67 | | 0.58 / 0.36 | |

Qwen4's decode step lost 120 launches (829 to 709 timed ops on `XS_SYCL_TIMELINE`, whose markers add about 3 us an
op: its span 12.8 to 11.9 ms) and the 30 changes of register file around the recurrence; Qwen3.5-4B 96 GDN launches
and 63 adds. Qwen3.8-27B's a and b were already in its projection's launch (Q8_0 siblings) and its decode is its
weights' reads.

The GDN layer's short step (bench outside the repo: gdn_conv_prep, gated_delta_rows and rms_norm_gated against
gdn_decode_core on the same inputs and logs; the device span between two marker kernels behind a backlog, median of
60, the state rotated over copies; without a and b's projections, which the core also takes from two launches), us,
three launches / one; P: pending rows of a held step before the step's rows:

| case | Qwen4's shape (32 value heads), B60 | Qwen3.8-27B's (48, halves), B60 | Qwen4's, Arc B390 | Qwen3.8-27B's, Arc B390 |
|---|---|---|---|---|
| 1 row | 19.8 / 11.6 (theirs 16.9) | 23.8 / 15.9 (theirs 29.6) | 32.4 / 30.9 | 43.8 / 41.6 |
| 2 rows | 21.1 / 12.9 | 24.7 / 18.0 | 34.1 / 33.4 | 45.8 / 44.8 |
| 3 rows | 22.4 / 14.4 | 25.6 / 20.9 | 35.8 / 36.4 | 47.8 / 48.3 |
| 3 rows after 2 pending, held | 24.5 / 15.9 | 27.9 / 23.6 | 38.2 / 40.0 | 51.0 / 53.4 |
| 4 rows | 23.3 / 15.6 | 26.5 / 22.9 | 37.4 / 38.8 | 49.4 / 51.3 |
| 8 rows | 26.8 / 21.9 | 30.8 / 33.5 (not taken) | 43.8 / 49.9 | 57.4 / 63.8 |

Every output, state, window and kept row of the core within 5e-7 of the three launches' (max |diff| / max |value|;
the window and the kept a, b exact). On the B60 a work-group of quarters per value head fits Qwen4's 32 heads at once
(1,024 threads of the 1,280 at 128 registers); halves for 48 heads (in quarters: 1.20 / 1.04 / 0.79 times the three
launches' speed at 1 / 3 / 8 rows). The Arc B390 (96 compute units) runs both shapes in halves and gains at 1 and 2
rows only.

A residual's add and norm (bench outside the repo: binary_same and rms_norm against add_rms_norm), B60, us, main's add
+ norm / main's norm alone / the norm alone now / the fused pass:

| width, rows | 1 | 8 | 512 | 2,048 |
|---|---|---|---|---|
| 2560 | 3.2 / 2.2 / 2.2 / 1.9 | 3.2 / 2.2 / 2.3 / 2.1 | 51.6 / 18.7 / 18.3 / 43.5 | 324.6 / 161.6 / 110.7 / 214.8 |
| 4096 | 3.0 / 2.3 / 2.3 / 2.0 | 3.4 / 2.4 / 2.3 / 2.3 | 112.9 / 30.9 / 28.1 / 85.2 | 515.3 / 256.9 / 172.4 / 342.1 |
| 5120 | 3.4 / 2.5 / 2.4 / 2.1 | 4.2 / 2.8 / 2.7 / 2.6 | 156.0 / 53.4 / 55.8 / 109.0 | 644.6 / 321.6 / 231.8 / 426.2 |

The norm alone at 5120 x 2,048 rows: 261 to 362 GB/s of the card's 440 measured; the fused pass moves four passes in
426 us (394 GB/s; theirs, bf16, 214 us for half the bytes). The gated norm of a GDN layer at 2,048 rows (32 heads)
342 to 260 us, 48 heads 516 to 392. On the Arc B390 the fused pass at decode 3.5 to 6.1 us against 4.3 to 7.4 for the
add and the norm, at prefill at the bandwidth (114 GB/s).

The tiled threshold on the Arc B390 (Qwen3.5-4B q4 pack rounded to nearest, prefill tok/s, three rounds): 1,024-token
prompts main 2,235, now 2,283, now with `tiled_rows=512` (the old bound) 2,248; 2,048 tokens 2,220 / 2,276 / 2,237:
the long-K matmuls of a chunk on quant_gemm_tiled 1.5 to 1.7 % of the chunk. Decode as main (35.0 tok/s).

What did not pay, by measurement: Qwen4's sparse-attention decode kernels at 128 registers (the score, resolve,
fallback and decode attention: the score and the attention spill 44 to 59 registers' worth): decode at 16K 96.5 to
93.1 tok/s; every matrix-engine GEMV at 128 registers up to 8 rows (`xmx_wide` past every weight: the lm_head of a
verify, Qwen3.5-4B's gate | up): Qwen4 with MTP 134.0 against 133.6 tok/s, Qwen3.5-4B with n-gram drafts 116.9 both.
The paged and flash attention are ESIMD: the device link's `-doubleGRF` gives them 256 and their design needs it.

End to end on one B60 (Qwen3.8-27B: both, a pipeline), `bench` through round 1's script (`e2e.sh`), main 04661ad and
this branch in one session as main, this, main, this; each cell the mean of the two runs' warm runs 1 and 2. prefill
tok/s / decode tok/s (tokens a verify):

| case | main | now | prefill | decode |
|---|---|---|---|---|
| Qwen4-35B-A3B q4, prompt 512 | 3,271 / 99.4 | 3,285 / 104.2 | +0 % | +4.9 % |
| Qwen4-35B-A3B q4, prompt 2,048 | 3,753 / 93.5 | 3,778 / 97.5 | +1 % | +4.3 % |
| Qwen4-35B-A3B q4, prompt 16,384 | 3,406 / 92.8 | 3,435 / 96.8 | +1 % | +4.3 % |
| Qwen4-35B-A3B q4, six chat prompts, plain | 1,089 / 99.7 | 1,091 / 104.4 | +0 % | +4.8 % |
| Qwen4-35B-A3B q4, six chat prompts, MTP k = 2 | 985 / 139.4 (2.24) | 990 / 136.0 (2.12) | +0 % | -2.4 % |
| Qwen4-35B-A3B q4, three 16K prompts, MTP k = 2 | 2,603 / 129.6 (2.20) | 2,629 / 129.6 (2.15) | +1 % | +0.0 % |
| Qwen3.5-4B q4, prompt 512 | 5,040 / 109.7 | 5,091 / 115.3 | +1 % | +5.2 % |
| Qwen3.5-4B q4, prompt 2,048 | 5,658 / 108.3 | 5,776 / 113.7 | +2 % | +5.0 % |
| Qwen3.5-4B q4, prompt 16,384 | 4,993 / 96.8 | 5,076 / 101.1 | +2 % | +4.5 % |
| Qwen3.5-4B q4, six chat prompts, plain | 1,731 / 110.1 | 1,741 / 115.9 | +1 % | +5.2 % |
| Qwen3.5-4B q4, six chat prompts, prompt lookup | 1,728 / 112.2 | 1,739 / 118.0 | +1 % | +5.2 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 512 | 836 / 14.0 | 842 / 14.1 | +1 % | +0.9 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 2,048 | 1,006 / 14.0 | 1,020 / 14.1 | +1 % | +0.7 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 16,384 | 932 / 13.6 | 942 / 13.7 | +1 % | +0.9 % |

Each run's decode agreed within 0.2 tok/s. With MTP a round is 3 % shorter (16.1 to 15.6 ms over the chat prompts,
17.0 to 16.6 over the 16K ones) while the tokens a verify moved with the numerics (2.24 to 2.12 and 2.20 to 2.15): the
greedy text the drafts are checked against changed. Over 46 prompts (40 hard-100 questions and the six chat prompts,
256 tokens each, `--ctx 4096`, main and this alternated twice, the runs alike to 0.1 tok/s) the acceptance is the same,
2.36 against 2.34 tokens a verify, and MTP k = 2 decodes 146.5 to 149.3 tok/s (+1.9 %; a verify 14.3 to 13.9 ms),
plain 99.4 to 104.3 (+4.9 %): the six chat prompts' drop was their text. On the Arc B390 (Qwen3.5-4B's checkpoint at
f16 and a q4 pack) decode and the greedy text are main's.

Numerics. The GDN core and the norms change the order of f32 sums alone. KL from main's own run over wiki (`perplexity
--save-base` with main, `--kl-base` with each): Qwen3.5-4B q4 0.00000 (the same top token 99.90 %) at prefill;
Qwen4 q4, where the expert routing turns roundings into other experts, 0.0026 with the core alone and 0.0040 with
both in steps of one row, 0.0088 at prefill (the norms; 96.5 % the same top token). KL from fp32 (`--kl-base`, the
pack's quality), main / now: Qwen4 q4 0.10008 / 0.10094 at prefill, 0.10014 / 0.10047 in steps of three rows,
0.09874 / 0.10037 in steps of one (+- 0.005); Qwen3.5-4B q4 0.03360 / 0.03357, 0.03358 / 0.03361, 0.03356 /
0.03356. Greedy text against main's:
Qwen3.5-4B q4 (six chat prompts, 128 tokens) and Qwen3.8-27B Q8_0 on two cards (three, 64) the same; Qwen4 q4 two of
six the same and four take a near synonym after 72 to 522 characters ("Filter out" / "Keep only"), likewise over the
16K prompts after 176 to 359 characters and with MTP. Device suites 149 / 149 at f16 and f32 on the B60 (147 and two
new cases), 148 / 148 on the Arc B390 (the case that reserves the most memory the driver reports free left out, as
before); the CPU suite 828 / 828.

### Round 2: the head of a step (2026-12-10)

Inside the engine first, on one Arc Pro B60 (main 7455985 with bench's sampling flags, a probe build with timers
around a step's parts and a wait for the device before its downloads), the median a decode token over six chat
prompts (128 tokens), us; the q4 packs; a row's download once the device is done, the host Sampler's time over it,
and token_logprobs':

| step | the step | download | Sampler | log-probabilities |
|---|---|---|---|---|
| Qwen4 greedy | 9,582 | 9 (the argmax) | | |
| Qwen4 greedy, top_logprobs 5 | 11,078 | 429 | 72 | 1,034 |
| Qwen4 temperature 0.8, top-k 40 | 10,145 | 430 | 168 | |
| Qwen4 temperature 1, the whole vocabulary | 10,985 | 431 | 1,007 | |
| Qwen4 temperature 1, logprobs | 11,806 | 480 | 1,002 | 769 |
| Qwen4 temperature 1, top-p 0.95 | 11,046 | 431 | 1,066 | |
| Qwen4 temperature 1, top-k 20, top-p 0.95 (its defaults) | 10,143 | 429 | 161 | |
| Qwen4 MTP k = 2 at temperature 1: a verify of 3 rows, a round | 19,200 a round | 1,517 | 1,010 a row | |
| Qwen3.5-4B greedy | 8,632 | 7 | | |
| Qwen3.5-4B temperature 0.8, top-k 40 | 9,260 | 475 | 177 | |
| Qwen3.5-4B temperature 1, the whole vocabulary | 10,104 | 481 | 1,011 | |

Over the same text at temperature 1 (1,316 rows of Qwen4) the top-p 0.95 nucleus held at most 128 tokens (3.1 on
average), at 0.7 at most 16; the sampled token ranked first 1,192 times and below 16 always; the mass outside the 256
largest was 5.5e-4 on average (0.8e-6 the median).

On the device, `XS_SYCL_PROFILE` (each kind's launches replayed back to back): the Candidates op 0.108 ms a Qwen4 row
at 256 candidates and temperature 1 (0.096 at 64; 0.098 at top-k 40, no draw); the MTP head's shortlist, TopK of 64 of
248,320, 0.309 to 0.061 ms a draft; Qwen3.5-4B's head (its q8 MatMul and TopK(1)) 1.566 to 1.108 ms a decode step in
two stages (`TwoStageHead`), its copy certifying 1,312 of 1,374 rows over chat prompts (95.5 %) and 694 of 728 on the
Arc B390. The selection is what the op costs: a bench of the two launches outside the repo (the same source)
took 61 / 96 us for 64 / 256 picks of a row without sums, 81 / 116 with them, 89 / 125 with the draw; placing the
gathered elements by a scan of the work-items' counts on 1,024 work-items in place of one counter measured slower in
the profile (0.120 ms), and was dropped.

End to end on one B60, `bench` (the greedy cases through round 1's `e2e.sh`; the sampled ones over the six chat
prompts, 128 tokens, a seed), main 7455985 and this branch alternated as main, this, main, this; each cell the mean of
the two runs' warm runs 1 and 2, every pair of runs within 0.2 tok/s but main's at temperature 1 (89.6, 90.7). decode
tok/s (tokens a verify), main / now:

| case | main | now | decode |
|---|---|---|---|
| Qwen4 q4, prompt 512 | 104.1 | 104.5 | +0.4 % |
| Qwen4 q4, prompt 16,384 | 96.8 | 97.0 | +0.2 % |
| Qwen4 q4, chat, plain | 104.4 | 104.7 | +0.2 % |
| Qwen4 q4, chat, MTP k = 2 | 135.9 (2.12) | 140.4 (2.12) | +3.3 % |
| Qwen4 q4, 16K prompts, MTP k = 2 | 129.3 (2.15) | 133.4 (2.15) | +3.2 % |
| Qwen4 q4, chat, temperature 0.8, top-k 40 | 98.6 | 103.8 | +5.3 % |
| Qwen4 q4, chat, temperature 1 | 90.2 | 103.8 | +15.1 % |
| Qwen4 q4, chat, temperature 1, top-p 0.95 | 90.1 | 103.9 | +15.3 % |
| Qwen4 q4, chat, temperature 1, top_logprobs 5 | 82.6 | 103.8 | +25.6 % |
| Qwen4 q4, chat, MTP k = 2, temperature 0.8, top-k 40 | 119.3 (2.07) | 136.3 (2.07) | +14.3 % |
| Qwen4 q4, chat, MTP k = 2, temperature 1 | 110.0 (2.10) | 138.6 (2.10) | +26.0 % |
| Qwen4 q4, chat, MTP k = 2, top-p 0.95 | 112.0 (2.15) | 140.9 (2.15) | +25.8 % |
| Qwen4 q4, chat, MTP k = 2, temperature 1, top_logprobs 5 | 99.1 (2.10) | 138.4 (2.10) | +39.6 % |
| Qwen3.5-4B q4, prompt 512 | 115.4 | 122.2 | +5.8 % |
| Qwen3.5-4B q4, prompt 2,048 | 113.8 | 120.4 | +5.8 % |
| Qwen3.5-4B q4, prompt 16,384 | 101.1 | 106.5 | +5.3 % |
| Qwen3.5-4B q4, chat, plain | 115.8 | 121.7 | +5.0 % |
| Qwen3.5-4B q4, chat, prompt lookup | 118.0 (1.03) | 123.6 (1.03) | +4.8 % |
| Qwen3.5-4B q4, chat, temperature 0.8, top-k 40 | 107.8 | 115.3 | +7.0 % |
| Qwen3.5-4B q4, chat, temperature 1 | 99.1 | 115.2 | +16.3 % |
| Qwen3.5-4B q4, chat, temperature 1, top-p 0.95 | 98.5 | 115.0 | +16.7 % |
| Qwen3.5-4B q4, chat, temperature 1, top_logprobs 5 | 89.7 | 115.2 | +28.4 % |
| Qwen3.5-4B q4, chat, MTP k = 2, temperature 0.8, top-k 40 | 159.8 (2.17) | 190.6 (2.17) | +19.3 % |
| Qwen3.5-4B q4, chat, MTP k = 2, temperature 1 | 140.6 (2.16) | 190.2 (2.16) | +35.3 % |
| Qwen3.5-4B q4, chat, MTP k = 2, top-p 0.95 | 140.6 (2.20) | 188.1 (2.20) | +33.8 % |
| Qwen3.5-4B q4, chat, MTP k = 2, temperature 1, top_logprobs 5 | 122.5 (2.16) | 190.2 (2.16) | +55.3 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 512 | 14.1 | 14.3 | +1.1 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 2,048 | 14.1 | 14.3 | +1.4 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 16,384 | 13.7 | 13.9 | +1.5 % |

Prefill within 1 % (chat prompts 1 to 3 % faster: a prompt's chunks before its last bring back the argmax, not a
sampled request's logits). A sampled token now costs what a greedy one does; Qwen3.5-4B samples at its decode of
before the two-stage head, which needs its row's logits only for the argmax.

On the Arc B390 (ptl-86; Qwen3.5-4B's checkpoint, a q4 pack of it rounded to nearest, whose tied head is q8; six chat
prompts, 64 tokens, main and this alternated twice): greedy 36.0 to 38.5 tok/s (+7 %), temperature 1 34.8 to 35.8
(+3 %: a row there comes back from memory the host shares), temperature 0.8 top-k 40 35.7 to 35.8.

Gates: the device suites 151 / 151 at f16 and at f32 on the B60 (149 and the two new cases), 150 / 150 on the B390
(the case that reserves the most memory the driver reports free left out, as before); the CPU suite 834 / 834 (828
and six new). Greedy text as main's: Qwen4 q4 plain and with MTP k = 2 and Qwen3.5-4B q4 over the six chat prompts of
128 tokens, Qwen3.8-27B Q8_0 on two cards over three of 64, and on the B390 the 4B's pack over four of 64. Seeded
sampled text as main's over the same prompts at temperature 1 over the whole vocabulary, at 0.8 with top-k 40, at 1
with top-p 0.95, and at the models' defaults (Qwen4's temperature 1, top-k 20, top-p 0.95), plain and with MTP k = 2
(the residual draws of rejection sampling on the device), and on the B390. Log-probabilities through the server
(`top_logprobs` 5, greedy and sampled, 20 requests) the same tokens and values as main's within 7.3e-12. KL of the
Qwen4 q4 pack from fp32 0.10094, as main.

### Round 2: the host side's leftovers (2026-12-10)

**The pool's wake**, a parallel call with an empty task each, median of 300 calls with the workers asleep between
them, us, main 87ed42e / now (two runs each; the B60's host has 192 threads, ptl-86's 16):

| threads a call | B60 host | ptl-86 |
|---|---|---|
| 2 | 201 to 266 / 16.5 | 13.7 to 14.5 / 5.2 |
| 4 | 214 to 279 / 19.2 to 19.9 | 17.2 to 18.7 / 5.2 |
| 8 | 247 to 300 / 25 to 26 | 20.5 to 20.9 / 10 to 12 |
| 16 | 299 to 316 / 37 to 39 | 24.5 to 24.9 / 24 to 30 (all of them) |
| 32 | 318 to 324 / 60 to 63 | |
| all 192 | 435 to 445 / 290 to 297 | |

**The MTP hand-off today**, Qwen4 q4 with MTP k = 2 on one B60, timers around a run's copies: a 1,024-token prefill
chunk's downloads 19.3 ms (the hidden rows; the argmax alone 15 us) and the draft run's upload of the same rows 4 to 5
ms. MTP's whole cost to prefill (end to end below, main): 16K-token prompts 3,436 tok/s plain against 2,764 with MTP, 72
ms more a 1,024-token chunk, a third of it the hand-off. In decode the rows are about 0.1 ms of a 15.2 ms round (a
verify's three rows down, each draft's row down and up).

**Segment tables**, Qwen4 q4 over the chat prompts with `--sequences 2`, a step's host time before its uploads
(checks, tables, plan), us, two runs each: a two-sequence decode step 59.9 and 60.3 at main, 50.9 and 48.0 now; a
two-sequence MTP verify 69.2 and 74.2, 61.4 and 60.5.

**Two cards' uploads**, Qwen3.8-27B Q8_0, a decode step's stage: 150.4 and 154.8 us at main, 148.1 now; per input,
the run's first copy 148 us (token ids on the first card, the handed state on the second), the others 4.4. The
microbenchmark (a context and queue per card, a stage's three copies, 200 kernels and a download, the host waiting
between runs): the first copy after 0, 1 or 5 ms of idle 6 to 13 us, after 20 or 35 ms 149 to 200 us; the stage's
200 small kernels then took 2.6 ms against 0.5.

**Timelines**, Qwen3.8-27B Q8_0 on two B60s, `bench` with `XS_SYCL_TIMELINE`, 512-token prompt: main lost the device
in the first timed steps in 7 runs of 7 (V2 adapter), the legacy adapter by environment 1 of 1 complete; this
branch (the legacy adapter chosen by the backend) 2 of 2 complete (16 and 32 tokens), and Qwen3.5-4B 2 of 2, Qwen4
with MTP k = 2 over the chat prompts 1 of 1.

End to end on one B60 (Qwen3.8-27B: both), main 87ed42e against this branch in one session as main, this, main,
this, through the script of round 1 with MTP over 2,048- and 16,384-token prompts and Qwen3.5-4B's MTP over the chat
prompts added; each cell the mean of the two runs, each run the median of its warm runs 1 and 2 (of 3); prefill tok/s
/ decode tok/s (tokens per verify):

| case | main | now | prefill | decode |
|---|---|---|---|---|
| Qwen4-35B-A3B q4, prompt 512 | 3,294 / 104.3 | 3,302 / 104.5 | +0.3 % | +0.1 % |
| Qwen4-35B-A3B q4, prompt 2,048 | 3,778 / 97.8 | 3,784 / 97.8 | +0.2 % | 0.0 % |
| Qwen4-35B-A3B q4, prompt 16,384 | 3,436 / 97.0 | 3,440 / 97.0 | +0.1 % | -0.1 % |
| Qwen4-35B-A3B q4, prompt 2,048, MTP k = 2 | 3,023 / 174.9 | 3,040 / 175.1 | +0.5 % | +0.1 % |
| Qwen4-35B-A3B q4, prompt 16,384, MTP k = 2 | 2,764 / 171.9 | 2,777 / 171.9 | +0.5 % | 0.0 % |
| Qwen4-35B-A3B q4, six chat prompts, plain | 1,088 / 104.7 | 1,090 / 104.6 | +0.2 % | 0.0 % |
| Qwen4-35B-A3B q4, six chat prompts, MTP k = 2 | 986 / 140.3 (2.12) | 994 / 140.5 (2.12) | +0.8 % | +0.1 % |
| Qwen4-35B-A3B q4, three 16K prompts, MTP k = 2 | 2,619 / 133.5 (2.15) | 2,612 / 133.5 (2.15) | -0.3 % | 0.0 % |
| Qwen3.5-4B q4, prompt 512 | 5,114 / 122.2 | 5,121 / 122.2 | +0.1 % | 0.0 % |
| Qwen3.5-4B q4, prompt 2,048 | 5,782 / 120.4 | 5,782 / 120.5 | 0.0 % | 0.0 % |
| Qwen3.5-4B q4, prompt 16,384 | 5,083 / 106.5 | 5,084 / 106.5 | 0.0 % | 0.0 % |
| Qwen3.5-4B q4, prompt 2,048, MTP k = 2 | 5,166 / 256.4 | 5,146 / 256.4 | -0.4 % | 0.0 % |
| Qwen3.5-4B q4, prompt 16,384, MTP k = 2 | 4,592 / 229.4 | 4,570 / 229.4 | -0.5 % | 0.0 % |
| Qwen3.5-4B q4, six chat prompts, plain | 1,774 / 121.7 | 1,773 / 121.7 | 0.0 % | 0.0 % |
| Qwen3.5-4B q4, six chat prompts, MTP k = 2 | 1,642 / 210.5 (2.38) | 1,648 / 210.7 (2.38) | +0.3 % | +0.1 % |
| Qwen3.5-4B q4, six chat prompts, prompt lookup | 1,773 / 123.7 (1.03) | 1,772 / 123.7 (1.03) | -0.1 % | 0.0 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 512 | 844 / 14.3 | 844 / 14.4 | -0.1 % | +0.3 % |
| Qwen3.8-27B Q8_0 GGUF, two B60s, prompt 2,048 | 1,028 / 14.3 | 1,018 / 14.3 | -1.0 % | 0.0 % |

The two-card 2,048-token prefill moves run to run (1,013 to 1,028 tok/s): two more pairs gave main 1,019 and
this branch 1,021 and 1,027.

Qwen3.5-4B's MTP prefill: main's first run was the high one (5,190 and 4,620); its second gave 5,143 and 4,565,
this branch's 5,143 to 5,150 and 4,565 to 4,574.

Nothing moved beyond the runs' spread; none of this round's leftovers is on a step's device path.
Gates: the CPU suite 838 / 838 (834 and four new); the device suites 151 / 151 at f16 and at f32 on the B60. Text as
main's (each run's timings aside) and the same tokens per verify: Qwen4 q4 greedy plain and with MTP k = 2 and
Qwen3.5-4B q4 with MTP k = 2 over the six chat prompts of 128 tokens; seeded (temperature 0.8, top-k 40) with MTP for
both over three; an image prompt on Qwen4 with `--image-max-pixels 200704` and MTP over two; two sequences through
`serve --sequences 2` with MTP (six requests in pairs: the same messages and the same rounds, drafts and accepted
drafts); Qwen3.8-27B Q8_0 on two cards with MTP k = 2, prompts of 64 tokens: the same text and tokens per verify on the
two prompts both binaries completed (3.00 and 2.52); that setup lost the device at load or in its first steps
in most runs of this session, main's binary as well (alternated on one prompt: main 0 of 2, this branch 1 of 2;
main completed the third prompt once, at 2.86, this branch in none of four tries), the kernel driver logging
`VM worker error: -16` on the first card each time, while the same two cards ran every plain case above.

### Round 2: the MTP drafter's rows on the device (2026-12-10)

Transfer times (probe builds of main d7e66b7 vs this branch, `XS_HOST_PROBE=1`, one Arc Pro B60, Qwen4-35B-A3B q4,
MTP k = 2, median us):

| step | metric | main d7e66b7 | now |
|---|---|---|---|
| Prefill chunk (`p1024`, T = 1024) | download | 18,517 us | 17.2 us |
| Draft flush (`p1024`, T = 1023) | upload / device wait | 3,918 / 13,915 us | 15.5 / 8,485 us |
| Prefill + draft (`p2048`, T = 1024, 9 runs) | download median / upload mean | 19,571 / 2,922 us | 15.8 / 1,030 us |
| Draft flush (`p2048`, T = 1023) | upload | 5,252 us | 17.4 us |
| Prefill + draft (`p16k`, T = 1024, 31 runs) | download median / upload mean | 17,780 / 2,571 us | 15.4 / 684 us |
| Decode verify (`chat`, T = 3, 439 runs) | upload / download | 19.6 / 55.3 us | 15.2 / 11.0 us |
| Chained draft (`chat`, T = 1, 416 runs) | download | 25.7 us | 10.0 us |

End to end on one Arc Pro B60, alternated in one session (main d7e66b7, new, main, new; each cell the mean of the two
runs, each run the mean of warm runs 1 and 2 of 3; prefill tok/s / decode tok/s (tokens per verify)):

| case | main d7e66b7 | now | prefill | decode |
|---|---|---|---|---|
| Qwen4-35B-A3B q4, prompt 512 | 3,300 / 104.3 | 3,301 / 104.5 | +0.0 % | +0.1 % |
| Qwen4-35B-A3B q4, prompt 2,048 | 3,784 / 97.7 | 3,787 / 98.0 | +0.1 % | +0.3 % |
| Qwen4-35B-A3B q4, prompt 16,384 | 3,445 / 97.1 | 3,446 / 97.1 | +0.0 % | +0.0 % |
| Qwen4-35B-A3B q4, prompt 2,048, MTP k = 2 | 3,028 / 174.6 (2.82) | 3,658 / 176.9 (2.82) | +20.8 % | +1.3 % |
| Qwen4-35B-A3B q4, prompt 16,384, MTP k = 2 | 2,771 / 171.8 (2.85) | 3,301 / 174.0 (2.85) | +19.1 % | +1.2 % |
| Qwen4-35B-A3B q4, six chat prompts, plain | 1,093 / 104.6 | 1,091 / 104.8 | -0.2 % | +0.2 % |
| Qwen4-35B-A3B q4, six chat prompts, MTP k = 2 | 999 / 140.4 (2.12) | 1,044 / 141.2 (2.12) | +4.6 % | +0.6 % |
| Qwen4-35B-A3B q4, three 16K prompts, MTP k = 2 | 2,630 / 133.5 (2.15) | 3,098 / 134.4 (2.15) | +17.8 % | +0.7 % |
| Qwen3.5-4B q4, prompt 512 | 5,110 / 122.2 | 5,123 / 122.2 | +0.3 % | -0.0 % |
| Qwen3.5-4B q4, prompt 2,048 | 5,785 / 120.4 | 5,786 / 120.4 | +0.0 % | +0.0 % |
| Qwen3.5-4B q4, prompt 16,384 | 5,083 / 106.5 | 5,083 / 106.5 | -0.0 % | +0.0 % |
| Qwen3.5-4B q4, prompt 2,048, MTP k = 2 | 5,153 / 256.4 (2.95) | 5,568 / 257.4 (2.95) | +8.1 % | +0.4 % |
| Qwen3.5-4B q4, prompt 16,384, MTP k = 2 | 4,588 / 229.4 (2.95) | 4,842 / 230.7 (2.95) | +5.5 % | +0.5 % |
| Qwen3.5-4B q4, six chat prompts, plain | 1,776 / 121.7 | 1,773 / 121.7 | -0.1 % | -0.0 % |
| Qwen3.5-4B q4, six chat prompts, MTP k = 2 | 1,641 / 210.6 (2.38) | 1,691 / 210.9 (2.38) | +3.1 % | +0.1 % |

Qwen4's MTP prefill penalty dropped from -20.0 % to -3.4 % at 2K and from -19.6 % to -4.2 % at 16K (eliminating both
the PCIe round-trip and the 64 MiB per chunk of host copies and async upload overlap). Memory bill on one B60 for
Qwen4 q4 with MTP k = 2: `--ctx 67584 --kv-dtype i8 --prefill-chunk 512 --no-vision` fits (16.1 MiB row buffers,
0.1 GiB left); with vision enabled, `--ctx 4096` keeps images up to 1,820 tokens (1.86M pixels vs 2.07M on main),
`--ctx 8192 --kv-dtype i8` up to 1,718 tokens (1.76M vs 1.97M), `--ctx 8192 --prefill-chunk 512` up to 1,748 tokens
(1.79M vs 1.89M); at default `--ctx 8192` with f16 KV and chunk 1,024 the 32.1 MiB row buffer leaves 59 MiB (5 MiB
below `kLaterBytes`'s 64 MiB margin), so `EngineService` falls back cleanly to text unless `--kv-dtype i8` or
`--prefill-chunk 512` is set. Pinned host staging drops from 5.0 to 2.9 MiB.

Gates: CPU suite 842 / 842 (including new graph, ring, row-buffer and split tests); B60 GPU.0 device suites 157 / 157
at f16 and f32 and `batch decode` 6 / 6 at f16 and f32; bit-identical greedy and seeded (T 0.8, top-k 40, seed 7) text
and identical acceptance (tokens per verify and accepted/drafted counts) vs main d7e66b7 across Qwen4 q4 plain, Qwen4
MTP k = 2 (6 chat prompts, 3 16K prompts, 2 image prompts with `--image-max-pixels 200704`, and 6 concurrent requests
through `serve --sequences 2`) and Qwen3.5-4B q4 MTP k = 2.

### Round 2: block drafters (2026-12-10)

Kernels on Arc Pro B60 and Arc B390 (device span between marker kernels behind backlog, median of 15-20 calls, us;
theirs from the comparison, section 35):

| op (shape) | B60 before | B60 after | B60 theirs | B390 before | B390 after | B390 theirs |
|---|---|---|---|---|---|---|
| block attention, DFlash 2 nc f16 (8 rows, d128, w2048) | 472.7 | 66.8 | 35.2 | 460.3 | 107.1 | 90.6 |
| block attention, DSpine c f16 (8 rows, d128, w2048) | 465.9 | 66.8 | 35.1 | 473.1 | 107.2 | 89.9 |
| block attention, DFlash 2 nc i8 (8 rows, d128, w2048) | 403.9 | 133.8 | | 420.2 | 263.2 | |
| attention, 16K causal f16 (8 rows, d128) | 3,676.4 | 354.8 | | 3,762.5 | 605.3 | |
| attention, d64 w2048 nc f16 (8 rows) | 219.7 | 69.2 | | 289.1 | 105.0 | |
| selector, 8 rows (q8 / f16 codebooks) | 58.3 / 56.9 | 18.3 / 11.2 | 22.5 | 140.6 / 93.3 | 23.5 / 13.7 | 28.8 |
| selector, 16 rows (q8 / f16 codebooks) | 109.9 / 107.3 | 18.3 / 11.2 | 47.2 | 178.4 / 172.7 | 20.2 / 13.8 | 58.0 |
| pair_dot, DSpine (8 / 16 rows) | | 7.5 / 7.6 | | | 8.5 / 10.4 | |
| selector host copy + walk, 8 rows (pageable / pinned) | 698.8 | 47.2 | (on dev) | 16.7 | 11.1 | (on dev) |
| block head 7 rows: q8 full / q4 full / shortlist 256 | 3,174 / 1,773 | 783 / 784 | 1,332 / 787 (98K) | 11,946 / 6,297 | 1,732 / 1,694 | 4,777 / 2,511 (98K) |
| block head 15 rows: q8 full / q4 full / shortlist 256 | 3,325 / 1,953 | 1,088 / 1,084 | 1,468 / 939 (98K) | 12,153 / 6,373 | 1,986 / 1,906 | 4,875 / 2,634 (98K) |

Real DFlash 2 q4 block pass on Qwen3.8-27B Q8_0 at 2,048 context (`XS_SYCL_PROFILE=1`, two B60s): 9.49 ms (main) to
7.20 ms (A3 attention 2.63 to 0.38 ms) to 7.14 ms (+ fused selector 0.112 to 0.025 ms) to 4.83 ms (+ shortlist 256:
head + topk 3.40 to 0.84 ms), a 1.96x speedup (-4.66 ms/block).

End to end on two Arc Pro B60s (`xpu-serve bench`, `SYCL_UR_USE_LEVEL_ZERO_V2=0` for both binaries, main 8652d0d vs
this branch alternated in one session, warm run 1):

| case | main | after | acceptance (main / after) | draft ms (main / after) |
|---|---|---|---|---|
| Qwen3.8-27B Q8_0 + DFlash 2 q4, 6 prompts | 46.6 tok/s | 48.2 tok/s (+3.3 %) | 3.87 (508/1209) / 3.87 (508/1209) | 1.02 / 0.64 |
| Qwen3.8-27B Q8_0 + DFlash 2 q4, 24 prompts | 46.2 tok/s | 47.7 tok/s (+3.2 %) | 3.83 (2017/4857) / 3.83 (2017/4857) | 1.01 / 0.64 |
| Qwen3.8-27B Q8_0 + DFlash 2 q4, prompt 2,048 | 91.5 tok/s | 96.8 tok/s (+5.8 %; s=0: 94.0) | 7.88 / 7.88 | (9.49 to 4.83 ms block) |
| Qwen3.8-27B Q8_0 + DFlash 2 bf16, 6 prompts | 41.3 tok/s | 42.5 tok/s (+2.9 %) | 3.81 (505/1234) / 3.81 (505/1234) | 2.19 / 1.82 |
| Qwen3.5-4B Q8_0, prompt 512 (one B60) | 4,872 / 84.7 | 4,870 / 84.8 | n/a | n/a |
| Qwen4-35B-A3B q4, prompt 512 (one B60) | 3,297 / 104.4 | 3,304 / 104.5 | n/a | n/a |
| Qwen4-35B-A3B q4, 6 prompts MTP k = 2 (one B60) | 1,016 / 138.2 | 1,017 / 138.5 | 2.09 (356/648) / 2.09 (356/648) | 0.65 / 0.64 |

Greedy text on Qwen3.8-27B Q8_0 (64 tokens) is byte-for-byte identical across plain decode (`--spec off`), main +
DFlash 2 q4 and this branch + DFlash 2 q4 (default shortlist 256). Gates: CPU suite 839 / 839; B60 device suites
155 / 155 at f16 and 155 / 155 at f32 (including new multi-row head_dim 64/128 attention, DFlash 2 selector,
pair_dot, multi-row XMX sign_matmul, gather_dot, and tiny DFlash / DFlash 2 / DSpine GPU parity and greedy cases);
B390 device selector, shortlist and multi-row attention suites pass.

## Consequences

- ESIMD is in the tree, in the two attention kernels' files, and AOT builds pass `-options -doubleGRF` at the device
  link. A new ESIMD kernel gets 256 registers whether it wants them or not.
- A Qwen4 step below the sparse budget (decode or prefill) does not make its group keys; the first step past the budget
  makes them all (up to 512 groups), once.
- A Qwen4 branch is three launches (four past 8 rows) where it was six to eight; the SYCL session's plan finds them, so
  a change to how qwen4_layers.cpp builds the gated residual can silently leave the fused path (the device test
  `gated residual` builds it the same way, and the profile names the fused kinds: `GatedWrite+RmsNorm`,
  `GatedRead+Up`, `GatedDown`).
- A plan's value can be f16 at one step size and f32 at another (`Plan::half_normed`): only for the normed streams,
  which the fused kernels alone read.
- A MoE block of Qwen4 or Qwen3.5's MoE is one op on a discrete card (`MoeBlock` in the profile; `plan_moe`), so a
  change to blocks::moe can silently leave it (the device test `moe block as one op` builds it the same way).
- Next for the MoE block (each when measured): the experts' GEMV at 3 to 8 rows of a slot on the matrix engines
  (their slots compute every row in one DPAS; ours re-reads x per row past two), down's short K, a repack of the banks
  into tiles their bodies take (it would serve the decode and prefill bodies both), W4A8 at prefill (a numerics
  change: their 1.55 times at 2,048 rows), the gather of x at prefill (0.55 ms of a 2,048-row block: theirs reads x in
  place by index), and `moe=block` measured on the Arc B390.
- A gated MLP over quantized weights is one launch up to 32 rows (`MatMul GLU` in the profile; `plan_glu`), so a change
  to how a model builds its MLP (blocks' gated MLP: Mul(act(gate), up)) can silently leave it; the device test `a gated
  MLP's gate and up` builds it the same way.
- The decode GEMV runs at 128 registers a thread up to 8 rows on a discrete card but for weights of 32M elements or
  more: on the B60 a 256-register kernel between 128-register ones costs about 5 us of device time a launch. In a
  decode step only the attention (the paged kernel, ESIMD; Qwen4's sparse attention) and a verify's lm_head run at 256
  now (round 2: the GDN recurrence moved into the 128-register core; the sparse attention's kernels at 128 spill and
  lost 3.5 % at 16K; the lm_head at 128 gained nothing). An integrated GPU runs every weight at 256 (the B390
  measured no gain from 128).
- A GDN layer's short step of one sequence runs as one launch at its gated norm's Mul (`GdnCore` in the profile;
  `plan_gdn_core`), the conv and recurrence nodes skipped by the step's plan (`Plan::skip`) and a and b's f16
  projections folded in: a change to how qwen3_5_decoder.cpp builds the layer (the norm reading the recurrence alone,
  a and b as f16 matmuls of one x) can silently leave it; the device test `short steps in one launch` builds it the
  same way. A step of several sequences has a plan of its own (`Step::segmented`) and keeps the three launches.
- RmsNorm(Add(a, b)) over [T, width] runs at the Add (`Add+RmsNorm` in the profile; `plan_add_norm`); rows of a
  multiple of 128 are read and written as interleaved runs of 4 a lane (`run_at`) by every norm kernel: a new norm
  kernel takes that layout or streams at two thirds of the rate on the B60.
- Where a matrix-engine GEMV launch is compiled moves its speed and quant_gemm's (IGC, above: up to a fifth), so a
  change that moves a launch between `sycl_xmx_gemv.cpp` and `sycl_quant_gemm.cpp`, or adds kernels to either, needs
  the decode shapes measured again at every row count, not only the ones it targets.
- Next for the decode GEMV (each when measured): the 1 KB tile repack (their layout; every q4 reader), x in f16 and its
  group sums written by the norm before the matmuls (no prep launch), the scale in the B operand past 8 rows (wrong
  results with packed f16 arithmetic, above), the many-row bounds measured again now that four chains are compiled in
  `sycl_xmx_gemv.cpp` (the first version, compiled so, ran 8192 x 2048 and 2048 x 4096 at g32 4 to 5 % faster than
  `quant_gemm` at 24 and 32 rows, which they keep), at most 4 slices for four chains on fewer than 256 work-groups in
  place of 8 steps a slice (2048 x 4096 at g128, 24 and 32 rows: 1.2 times faster; 2560 x 9216 as now), and why
  IGC's code for a kernel depends on its file.
- Next from the same comparison (each when measured): the drafter's 8-row attention on the flash kernel, the two-stage
  lm_head, the vision tower's attention at head_dim 72; for the gated
  residual, the down and inject at 3 to 8 rows on a kernel without `xmx_prep`, and the many-row kernels' dequantizing
  (their int8 widening is cheaper); for the attention kernels, the gate in the merge or the finish, their int8 q.k on
  the codes, head dims 128 and 512, windows.
- A run's inputs and outputs go through its session's pinned staging (`HostStaging`), which a run reuses only after the
  run before waited for its copies: code that adds a copy between the host and the device inside a run takes its
  bytes from that layout or keeps its own host memory alive until the run's wait.
- Loading Qwen4 maps its n-gram table's pages (0.4 to 0.8 s when the page cache holds the table; otherwise it reads the
  21.8 GB once, in order).
- A Gated DeltaNet layer's conv, slices, gates and norm run as `gdn_conv_prep`, the recurrence and `rms_norm_gated`
  on the SYCL session (`plan_gdn`, `plan_norm_gate`: the profile names them CausalConv, GatedDelta and Mul), so a
  change to how qwen3_5_decoder.cpp builds the layer can silently leave the fused path (the device tests `a Gated
  DeltaNet layer ...` build it the same way, tiled heads included).
- On that path a short step's conv and recurrent state lag its rows: the state buffers hold the sequence before the
  step and the rows wait in the slots' logs (`SharedFixed::pending`); every reader of a slot (the next fused step,
  save_state, an op off the fused path) runs them first. Code that reads a conv or recurrent slot's buffer directly
  must go through `settle_into` / `settle`.
- Next for Gated DeltaNet (each when measured): the gated norm folded into the scan's output store (as theirs: the
  separate pass now takes 260 us of a 2,048-row layer on the B60, about 160 of which the fold would save: 5 ms of a
  Qwen4 2,048-token chunk, 1 %), the core's rows past 4 (its per-row barrier: 0.9 times the three launches at 8 rows
  on 48 heads), the state's stores past L2 (theirs), segments in the core, and the scan's pre and run in one pass on
  an integrated GPU (the round trip of its operands is what loses at 48 heads on the B390).
- Next for a decode step (round 2's profile): Qwen4's MTP draft spends 0.32 of its 0.95 ms in the shortlist's TopK and
  0.18 in its SignMatMul; the lm_head is 0.73 ms of a Qwen4 token (q4) and 1.5 ms of a Qwen3.5-4B one (q8).
- A Qwen4 sparse-attention call of up to 8 queries selects in the dense layout: its scratch holds every group's
  interval of each query (8 bytes a group: 1 MiB at 64K tokens and 8 queries), and it launches the score, the resolve
  and a fallback that returns at once unless a row's ties overflowed local memory. Prefill keeps the split layout and
  `ResolveKernel`, which now shares the band's rescoring (`resolve_staged`) with the decode resolve.
- Up to 3 queries attend on `AttnDecodeKernel` on a discrete card (`AttentionPlan::qsa_decode_rows`, 0 on an
  integrated GPU), more on `AttnKernel`: a change to the block body is made in both. `AttnKernel` stays a struct of its
  own: as one template with the decode kernel its prefill launches ran 7 to 13 % slower.
- Next for Qwen4's sparse attention (each when measured): the combine folded into the attention's last work-group (a
  counter a unit's work-groups share, zeroed before every call: state the session's scratch does not keep), the
  positions launch folded into the select, a score and resolve in one launch at one query (the last work-group
  resolves), the score's memory at 64K (20 us cold for 4 MB of group keys: 200 GB/s), and the decode kernel at 3
  queries (it ties the per-unit kernel there, and theirs).
- A target program's head outputs come from `blocks::head_outputs` (logits, argmax and, with `LoadOptions::candidates`,
  the Candidates op over the input `draws`): a model that builds its head otherwise reads a sampled row whole (the
  engine detects the outputs; slower, not wrong). The engine fills `draws` for every run of such a program.
- A sampled request's uniforms may be drawn ahead (`Sampler::candidate_draw` for the device's draws) and are taken in
  the stream's order by whichever path samples: code that draws from a request's Sampler goes through `next_uniform`.
- `Session::fetch` gives an output of the last run only until the next use of the session's device: the engine calls
  it right after its run, before a drafter or another sequence runs.
- A parallel call wakes the pool's workers it uses, worker i as participant i, each on a semaphore of its own: code
  that wants a call on many threads to start faster than one wake-up after another would wake them as a tree (slower
  up to 32 threads on the B60's host when tried).
- Loading Qwen4 maps its n-gram table only on a host with twice its size in memory (the cgroup's limit counts): a
  smaller one pays a page fault the first time a step reads each of its pages.
- `XS_SYCL_TIMELINE` switches the process to the legacy Level Zero adapter (`SYCL_UR_USE_LEVEL_ZERO_V2=0`) unless the
  environment names one: a timeline's speed is the legacy adapter's (Qwen3.5-4B's timed decode 73 tok/s against 76
  to 80 over V2). Once the V2 adapter keeps the device through timed runs, the choice can go.
- A failed generation logs its error before its sequence is reset; a reset that fails (a lost device) is logged too
  and the engine forgets the sequence's cache.
- A q8 head with a two-stage copy holds it on the device (Qwen3.5-4B: 399 MiB, made only where 1 GiB stays free). Its
  rescore reads the q8 rows with gemv_quant_t's row loop (`quant_rows_dot`): a change to how that loop computes a row
  must keep the rescore's bits the q8 head's (the device test `a q8 head's argmax in two stages` compares them).
- Multi-row head_dim <= 128 attention takes `flash_attention` from 2 queries over f16 KV and from 8 queries over
  quantized KV on XMX devices; `attention_scratch_bytes` and `attention_quantized_scratch_bytes` use the same
  `rows_path` rule. Single-row decode stays on `attention_rows`.
- DFlash 2's candidate selector runs as one launch (`DFlashSelector`, `plan_dflash_selector`), DSpine's pairwise dot
  as one (`PairDot`, `plan_pair_dot`), and `blocks::shortlist_head_rows`'s rescore as one (`GatherDot`,
  `plan_gather_dot`): changing how `Drafter::selector_outputs`, `Drafter::refine_outputs` or `shortlist_head_rows`
  build those patterns can silently leave the fused paths (the device tests in `device_selector.cpp` and
  `shortlist_cases.h` cover them).
- Block drafters default to `--draft-shortlist 256` (151 MiB one-bit sketch for Qwen3.8-27B, 0 disables), while MTP
  keeps default 64.
- Row-indexed session buffers (`BufferScatter` / `BufferGather`) store exact device `f32`, survive
  `Session::release_scratch`, are shared across `use(sequence)`, and are billed and allocated up front in
  `SyclSession::reserve` and `split::plan`. Chain drafters (`ChainDrafting`: Qwen3.5 / Qwen4 MTP, Gemma 4 assistant)
  pass row indices (`hidden_at`, `next_at`) into a per-sequence ring sized by `LoadOptions::{sequences, prefill_chunk}`;
  direct callers of `kPrefill` / `kVerify` / `kDraft` must pass `target_inputs` or row indices.
- Next for the head (each when measured): the Candidates op's selection (0.1 ms a row: its gather and sort), the
  two-stage head at 3 rows or more (a verify on the matrix-engine GEMV), the argmax at 41 us (theirs 14), and
  penalties from the candidates (a token the history lowers stays among them).

### Arc B390 iGPU and single-row decode tuning (`b390-qwen4-opt`)

On the integrated Arc B390 (`ptl-86`, 12 Xe2 cores, ~115 GB/s unified LPDDR5X, 30.3 GiB RAM), Qwen4-35B-A3B `q4`
plain decode trailed OpenVINO GenAI PA (INT4 g128, 43.5 / 43.1 / 42.5 tok/s) at 41.0 / 40.8 / 39.8 tok/s because:
(1) `moe=block` was disabled on integrated GPUs, leaving 40 MoE layers on unfused per-op launches; (2) single-row
decode kernels still mixed 256-register launches with 128-register ones and materialized `wv[R][kChunk]` in registers;
and (3) `kTiledLongKRows = 1024` allowed `quant_gemm_tiled` at 1,024 rows on unified memory, where multi-block runs
can cliff to ~376 tok/s on 2,048-token prefills.

Changes kept (all single-row kernels universal on Xe2; tiled cap scoped to `integrated_gpu`):

- **`moe=block` enabled on integrated GPUs** (`sycl_backend.cpp`) plus a dedicated single-row decode path
  (`sycl_moe_block.cpp`): `RouteDecode1Kernel` (route + shared gate, no bitmap or atomics), `GateUp1Kernel`, and
  `DownCombine1Kernel` (fusing down projection and weighted combine directly into `out`, eliminating the `y` scratch
  and combine launch), all at 128 registers. Cuts 40-layer MoE decode from 8.163 to 6.844 ms/step on B390 (−1.32 ms)
  and accelerates 512-token prefill via fused MoE GLU + combine (+12.3%).
- **Single-row 128-register SIMT gated residual** (`sycl_gated_residual.cpp`, `sycl_backend.cpp`): `UpMixHalf1Kernel`
  (half-subgroup 8 lanes x 32 cols for rank 256, zero SLM, zero barriers) and `UpMixSimt1Kernel` cut `GatedRead+Up`
  from 1.724 to 1.184 ms/step (−0.54 ms); `GatedDown1Kernel` fuses quantized `down` and f16 `inject` in one launch
  with local-memory split-K reduction and zero global scratch, cutting `GatedDown + inject` from 1.745 to
  1.230 ms/step (−0.52 ms).
- **128-register single-row GEMVs and GDN core** (`sycl_gemv.cpp`, `sycl_gemv_rows.h`, `sycl_gdn_core.cpp`):
  `GemvDenseKernel` and `GemvQuantSingle1Kernel` / `GemvQuantParts1Kernel` request 128 registers at `M == 1` with no
  SLM on unsplit single-weight launches (`lm_head`, `out_proj`), `quant_rows_dot_of` streams codes directly into FMA
  without a `wv[R][kChunk]` register array at `M == 1`, and `GdnCore` runs at 128 registers with vectorized `float4`
  `a`/`b` dot products (−0.37 ms combined on B390).
- **Integrated GPU tiled GEMM cap** (`sycl_backend.cpp`): `kTiledLongKRows` lowered from 1,024 to 512 on integrated
  GPUs so 1,024-row prefill chunks stay on `dequantize + oneMKL` instead of hitting `quant_gemm_tiled`'s unified-memory
  cliff.

Measured on `ptl-86` (Arc B390, same-session alternated `A1 BASE -> B1 OPT -> A2 BASE -> B2 OPT`, Qwen4-35B-A3B `q4`):

- **Plain (`--spec off`) decode**: short (43t real) **41.1 -> 44.4 tok/s (+8.0%)**, 512t **40.8 -> 44.15 tok/s
  (+8.2%)**, 2,048t **39.75 -> 42.85 tok/s (+7.8%)** — beating OpenVINO PA (43.5 / 43.1 / 42.5 tok/s) across all three
  prompts despite the ~25% larger g32 pack. Total profiled decode kernel time drops 25.78 -> 23.06 ms/step (−10.6%),
  sustaining 101–112 GB/s on major q4 GEMVs and `lm_head`.
- **Plain prefill**: 512t **466.4 -> 415.2 ms (+12.3%, 1,233 tok/s)**; 2,048t eliminates `main`'s 5.45 s (376 tok/s)
  cliff (`1,456–1,602 ms` typical at chunk 1,024; `1,418 ms = 1,444 tok/s` at chunk 512).
- **MTP `k=2` decode**: short **59.4 -> 63.8 tok/s (+7.4%)**, 512t **77.0 -> 81.0 tok/s (+5.2%, same 2.89/verify)**,
  2,048t **73.45 -> 76.45 tok/s (+4.1%, same 2.82/verify)**; 512t prefill **493.5 -> 441.5 ms (+11.6%)**.
- **Arc Pro B60 cross-check** (Qwen4-35B-A3B `q4`, 512t / 128g): plain decode **104.4 -> 119.0 tok/s (+14.0%)**,
  MTP `k=2` **188.6 -> 190.9 tok/s (+1.2%, same 2.89/verify)**, prefill unchanged (`160.1 -> 159.7 ms`).
- **Gates**: CPU unit suite 842 / 842; B390 GPU device suites 152 / 152 at f16 and 152 / 152 at f32 (excluding
  `device memory`), including new `Q4 g128` and `Q4_0 g32` gated-branch cases in `device_hc_ops.cpp`.
