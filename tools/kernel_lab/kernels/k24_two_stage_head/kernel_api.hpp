#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

// Two-Stage Certified Q8 Vocab LM-Head Argmax (Q4 Bounded Screen + Top-1023 Q8 Rescore).
//
// Computes the exact argmax and maximum logit of y = x @ dequant(w8)^T for M in {1, 2}
// activation rows against a large vocabulary weight matrix w8 [N, K] (N >= 65536, K % 32 == 0),
// accelerated by a prebuilt group-32 Q4 copy of w8 plus per-group error upper bounds.
//
// Inputs (64-byte aligned device USM pointers):
//   x          : float[M, K]            activation rows
//   w8_codes   : int8_t[N, K]           symmetric Q8 weight codes (group = 32)
//   w8_scales  : sycl::half[N, K/32]    Q8 scales: w8[j, c] = float(w8_scales[j, c/32]) * float(w8_codes[j, c])
//   q4_codes   : uint8_t[N, K/2]        packed Q4 copy (lo nibble = even col, hi nibble = odd col)
//   q4_scales  : sycl::half[N, K/32]    Q4 scales: q4[j, c] = float(q4_scales[j, c/32]) * code + float(q4_biases[j, c/32])
//   q4_biases  : sycl::half[N, K/32]    Q4 biases
//   err        : uint8_t[N, K/32]       per-group max |w8 - q4| in 255ths of rows_info[2*j], rounded up
//   rows_info  : float[N, 2]            rows_info[2*j] = e_row (max row error, rounded up),
//                                       rows_info[2*j + 1] = w_max (max |w8| in row j)
//   scratch    : void*                  pre-allocated 64-byte aligned scratch buffer (>= 32 MiB)
//   scratch_bytes : size_t              size of scratch buffer in bytes
//
// Outputs (device USM):
//   values     : float[M]               exact max Q8 logit per row
//   indices    : int32_t[M]             exact argmax vocab index in [0, N) (ties -> lower index)
//   ok         : int32_t[M]             1 if certified exact argmax, 0 if uncertified
void launch_two_stage_head_argmax(
    sycl::queue& q,
    const float* x,
    const int8_t* w8_codes,
    const sycl::half* w8_scales,
    const uint8_t* q4_codes,
    const sycl::half* q4_scales,
    const sycl::half* q4_biases,
    const uint8_t* err,
    const float* rows_info,
    float* values,
    int32_t* indices,
    int32_t* ok,
    void* scratch,
    size_t scratch_bytes,
    int M,
    int N,
    int K);
