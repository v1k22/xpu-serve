#pragma once

// Device kernels of the SYCL backend. Every launcher enqueues on an in-order queue and returns without waiting.
// Activations are f32; weights and the KV cache are f16 or f32 (the W / KV template parameters). Shapes follow the
// step-graph op spec (graph/graph.h); callers have checked them.
//
// The kernels live in a folder per family, each with a header of its own; this one includes them all:
//   core/              what every family shares: types, elementwise ops, data movement, matrix-engine builtins
//   gemm/              GEMVs, quantized and packed GEMMs, SignMatMul, MatMul's paths; gemm/block/: GGUF block formats
//   moe/               expert GEMVs and GEMMs, pairs grouped by expert, ExpertMatMul's paths
//   attention/         per-row and fused attention, the GEMM path's steps, KV cache formats, RoPE, QSA, the paths
//   linear_attention/  the gated delta rule, causal and dynamic convolutions
//   residual/          norms, hyper-connections
//   embed/             table rows by id, PrevRow
//   head/              softmax, top-k, sampling
//   encoder/           convolutions, Snake

#include "backend/sycl/attention/sycl_attention.h"
#include "backend/sycl/core/sycl_core.h"
#include "backend/sycl/embed/sycl_embed.h"
#include "backend/sycl/encoder/sycl_encoder.h"
#include "backend/sycl/gemm/sycl_gemm.h"
#include "backend/sycl/head/sycl_head.h"
#include "backend/sycl/linear_attention/sycl_linear_attention.h"
#include "backend/sycl/moe/sycl_moe.h"
#include "backend/sycl/residual/sycl_residual.h"
