# Xenithium

Some SYCL kernels in `src/backend/sycl/` are adapted from Xenithium (https://github.com/Niluthon/Xenithium, commit
ab8e45b), an LLM engine for Intel Arc Pro GPUs, Copyright 2026 Niluthon, licensed under the Apache License 2.0 (the
`LICENSE` and `NOTICE` here are Xenithium's own). Each adapted file names the Xenithium file it comes from at its top
and lists what was changed; those files stay under the Apache License 2.0, the rest of xpu-serve under its MIT licence.

Adapted so far:

| xpu-serve file | from Xenithium | changes |
|---|---|---|
| `src/backend/sycl/attention/sycl_paged_attention.cpp` | `src/kernels/attention/gqa_seg.hpp` (`attn_seg`, `dpas_rows`, `seg_k_operand`, `seg_v_operand`, `seg_hc`), `src/kernels/attention/gqa.cpp` (`merge_d`, `gqa_attn_group`) | the KV cache read as a sequence's contiguous slot `[N, Hkv, 256]` (f16, or int8 codes with an f32 scale per row) in 64-token tiles, each its own 2D-block surface, in place of pages; q f16 and P as two exact f16 parts on f16 DPAS in place of bf16; the softmax scale an argument; 4, 6 or 8 query heads a KV head; our segment table for steps of several sequences; the context's split chosen by the device's resident work-groups, one launch without the merge when a row has one split; the merge's f32 output without the gate; no page table, ring, window, page selection, trees, int8-v4 or int8 q.k numerics |
| `src/backend/sycl/attention/sycl_flash256_attention.cpp` | `src/kernels/attention/gqa_fa.cpp` (`attn_fa`, `attn_fa_merge`, `fa_tail_plan`, `k_operand`, `v_operand`, `gqa_attn_fa_rows`) | the KV cache read as a sequence's contiguous slot `[N, Hkv, 256]` (f16, or int8 codes with an f32 scale per row) in 64-token tiles, each its own 2D-block surface, in place of pages; f16 DPAS in place of bf16, q and P in f16 (their fast numerics); the softmax scale an argument; 4, 6 or 8 query heads a KV head (64, 40 or 32 rows a work-group); the row blocks dispatched the longest first; the tail split planned from the device's Xe cores, its partial rows in the caller's scratch; f32 output without the gate; no page table, ring, window, sinks, page selection, trained plans, int8-v4 or int8 q.k |
