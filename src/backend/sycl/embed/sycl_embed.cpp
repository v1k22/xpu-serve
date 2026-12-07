// A table's rows by token id: a float table's as f32, a table of 32-bit integers' as they are, a quantized table's
// dequantized (a GGUF block format's by its own kernel); and each row's predecessor in the step (PrevRow).

#include "backend/sycl/embed/sycl_embed.h"

#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/gemm/block/sycl_block_kernels.h"

namespace xs::sycl_be {

namespace {

// Dequantized value of column c of row r.
inline float dequant_at(const QuantWeight& w, int64_t r, int64_t c, int64_t k) {
    const int64_t sg = r * (k / w.group) + c / w.group;
    const float s = static_cast<float>(w.scales[sg]);
    const float in = w.input_scales != nullptr ? w.input_scales[c] : 1.0f;
    if (w.q4) {
        const uint8_t byte = w.codes[(r * k + c) / 2];
        const int code = (c & 1) == 0 ? (byte & 0x0F) : (byte >> 4);
        if (w.biases == nullptr) return s * static_cast<float>(code - 8) * in;
        return (s * static_cast<float>(code) + static_cast<float>(w.biases[sg])) * in;
    }
    return s * static_cast<float>(static_cast<int8_t>(w.codes[r * k + c])) * in;
}

}  // namespace

template <typename T, typename I>
void gather(sycl::queue& q, const T* table, const I* ids, float* out, int64_t n, int64_t width) {
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(width)), [=](sycl::item<2> it) {
        const int64_t r = static_cast<int64_t>(it[0]);
        const int64_t c = static_cast<int64_t>(it[1]);
        out[r * width + c] = static_cast<float>(table[static_cast<int64_t>(ids[r]) * width + c]);
    });
}

template <typename I>
void gather_bits(sycl::queue& q, const uint32_t* table, const I* ids, uint32_t* out, int64_t n, int64_t width) {
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(width)), [=](sycl::item<2> it) {
        const int64_t r = static_cast<int64_t>(it[0]);
        const int64_t c = static_cast<int64_t>(it[1]);
        out[r * width + c] = table[static_cast<int64_t>(ids[r]) * width + c];
    });
}
template void gather_bits(sycl::queue&, const uint32_t*, const int32_t*, uint32_t*, int64_t, int64_t);
template void gather_bits(sycl::queue&, const uint32_t*, const int64_t*, uint32_t*, int64_t, int64_t);

template <typename I>
void gather_quant(sycl::queue& q, const QuantWeight& table, const I* ids, float* out, int64_t count, int64_t width) {
    if (table.block != nullptr) return gather_block(q, *table.block, ids, out, count, width);
    const QuantWeight t = table;
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(count), static_cast<size_t>(width)),
                         [=](sycl::item<2> it) {
                             const int64_t i = static_cast<int64_t>(it[0]);
                             const int64_t c = static_cast<int64_t>(it[1]);
                             out[i * width + c] = dequant_at(t, static_cast<int64_t>(ids[i]), c, width);
                         });
}

template void gather_quant<int32_t>(sycl::queue&, const QuantWeight&, const int32_t*, float*, int64_t, int64_t);
template void gather_quant<int64_t>(sycl::queue&, const QuantWeight&, const int64_t*, float*, int64_t, int64_t);
template void gather<half, int32_t>(sycl::queue&, const half*, const int32_t*, float*, int64_t, int64_t);
template void gather<half, int64_t>(sycl::queue&, const half*, const int64_t*, float*, int64_t, int64_t);
template void gather<float, int32_t>(sycl::queue&, const float*, const int32_t*, float*, int64_t, int64_t);
template void gather<float, int64_t>(sycl::queue&, const float*, const int64_t*, float*, int64_t, int64_t);

void prev_row(sycl::queue& q, const float* x, float* y, int64_t rows, int64_t width) {
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(rows * width)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        y[i] = i < width ? 0.0f : x[i - width];
    });
}

}  // namespace xs::sycl_be
