# 0047: Kernels adopted from Xenithium

Status: **accepted** for decode attention at head_dim 256; the other families to follow, each with its own
measurement · 2026-12-07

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

**The register file.** Their 2-16-row kernels need 256 registers a thread, which they build into a second library
with `-doubleGRF` because the `grf_size<256>` kernel property does not reach ESIMD kernels compiled ahead of time.
That is still so with oneAPI 2026.2 (b60) and 2025.3 (ptl-86): an ESIMD kernel with the property got 128 registers
and spilled (IGC's vISA dump), while a JIT build honoured it. Passing `-options -doubleGRF` to each target's device
link puts every ESIMD kernel at 256 registers and leaves the SIMT kernels' register files as their properties set
them (checked in the same dumps), so `src/CMakeLists.txt` adds it for every `XS_SYCL_TARGETS` target, and the kernels
carry the property for JIT builds. Our ESIMD kernels are these two only, so a 128-register 1-row instance as theirs
is not available ahead of time; at 256 registers ours is as fast as theirs at one row (below). The device link prints
one more toolchain message than before (VC linking its math builtins into the module; the build's own compile stays
warning-free).

## Measured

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

## Consequences

- ESIMD is in the tree, in one file, and AOT builds pass `-options -doubleGRF` at the device link. A new ESIMD kernel
  gets 256 registers whether it wants them or not.
- A Qwen4 step below the sparse budget does not make its group keys; the first step past the budget makes them all
  (up to 512 groups), once.
- Next from the same comparison (each when measured): the drafter's 8-row attention on the flash kernel, Qwen4's gated
  residual fused, the shared expert as a routed expert, the two-stage lm_head, the vision tower's attention at
  head_dim 72; for this kernel, the gate in the merge, their int8 q.k on the codes, head dims 128 and 512, windows.
