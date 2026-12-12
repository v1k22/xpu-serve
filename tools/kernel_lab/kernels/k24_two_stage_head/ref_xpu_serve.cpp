#include "kernel_api.hpp"
#include "backend/sycl/head/sycl_head.h"
#include <cstdint>

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k24_two_stage_head).
// Calls xs::sycl_be::two_stage_head_argmax directly on all 8 shapes.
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
    size_t /*scratch_bytes*/,
    int M,
    int N,
    int K) {
    xs::sycl_be::QuantWeight w8;
    w8.q4 = false;
    w8.codes = reinterpret_cast<const uint8_t*>(w8_codes);
    w8.scales = w8_scales;
    w8.biases = nullptr;
    w8.block = nullptr;
    w8.group = 32;
    w8.input_scales = nullptr;

    xs::sycl_be::TwoStageHead h;
    h.q4.q4 = true;
    h.q4.codes = q4_codes;
    h.q4.scales = q4_scales;
    h.q4.biases = q4_biases;
    h.q4.block = nullptr;
    h.q4.group = 32;
    h.q4.input_scales = nullptr;
    h.err = err;
    h.rows = rows_info;
    h.n = N;
    h.k = K;

    xs::sycl_be::two_stage_head_argmax(q, x, w8, h, M, values, indices, ok, scratch);
}
