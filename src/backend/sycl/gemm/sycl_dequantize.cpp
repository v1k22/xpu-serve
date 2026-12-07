// A quantized weight written out as f16 or f32 for oneMKL's GEMM (a GGUF block format's by its own kernel).

#include "backend/sycl/gemm/sycl_gemm.h"

#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "backend/sycl/gemm/block/sycl_block_kernels.h"

namespace xs::sycl_be {

// One work item per 8 columns (within one group): neighbouring work items write neighbouring 16 (f16) or 32 bytes, so
// every store of a sub-group covers whole cache lines. (A work item per 32 columns, 64 bytes apart, wrote at half the
// bandwidth on the Arc Pro B60.)
template <typename T, QuantCode QC>
void dequantize_t(sycl::queue& q, const QuantWeight& w, T* out, int64_t n, int64_t k) {
    const QuantWeight wc = w;
    const int64_t groups = k / w.group;
    const auto group = static_cast<int32_t>(w.group);
    syclex::parallel_for(q, sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(k / 8)), [=](sycl::item<2> it) {
        const auto r = static_cast<int64_t>(it[0]);
        const auto c0 = static_cast<int32_t>(it[1]) * 8;
        const int64_t sg = r * groups + c0 / group;
        const float s = static_cast<float>(wc.scales[sg]);
        float v[8];
        if constexpr (QC == QuantCode::Q4) {
            const uint32_t c = *reinterpret_cast<const uint32_t*>(wc.codes + (r * k + c0) / 2);
            const float b = static_cast<float>(wc.biases[sg]);
            for (int j = 0; j < 8; ++j) v[j] = s * static_cast<float>((c >> (4 * j)) & 0x0F) + b;
        } else if constexpr (QC == QuantCode::Q4Sym) {
            const uint32_t c = *reinterpret_cast<const uint32_t*>(wc.codes + (r * k + c0) / 2);
            for (int j = 0; j < 8; ++j) v[j] = s * static_cast<float>(static_cast<int32_t>((c >> (4 * j)) & 0x0F) - 8);
        } else {
            const sycl::vec<int8_t, 8> c = *reinterpret_cast<const sycl::vec<int8_t, 8>*>(wc.codes + r * k + c0);
            for (int j = 0; j < 8; ++j) v[j] = s * static_cast<float>(c[j]);
        }
        sycl::vec<T, 8> o;
        for (int j = 0; j < 8; ++j)
            o[j] = static_cast<T>(wc.input_scales != nullptr ? v[j] * wc.input_scales[c0 + j] : v[j]);
        *reinterpret_cast<sycl::vec<T, 8>*>(out + r * k + c0) = o;
    });
}

template <typename T>
void dequantize(sycl::queue& q, const QuantWeight& w, T* out, int64_t n, int64_t k) {
    if (w.block != nullptr) return dequantize_block(q, *w.block, out, n, k);
    switch (quant_code(w)) {
        case QuantCode::Q8: return dequantize_t<T, QuantCode::Q8>(q, w, out, n, k);
        case QuantCode::Q4: return dequantize_t<T, QuantCode::Q4>(q, w, out, n, k);
        case QuantCode::Q4Sym: return dequantize_t<T, QuantCode::Q4Sym>(q, w, out, n, k);
    }
}

template void dequantize<half>(sycl::queue&, const QuantWeight&, half*, int64_t, int64_t);
template void dequantize<float>(sycl::queue&, const QuantWeight&, float*, int64_t, int64_t);

}  // namespace xs::sycl_be
