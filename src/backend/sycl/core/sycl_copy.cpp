// Data movement: slices, transposes, concat as one copy kernel, several copies in one launch, f32 to f16, and the
// rows of a buffer a session keeps between runs (BufferRead / BufferWrite).

#include "backend/sycl/core/sycl_core.h"

#include <cstdint>

#include "backend/sycl/core/sycl_launch.h"
#include "util/error.h"

namespace xs::sycl_be {

namespace {

// The slice of each outer index is one run of len * inner elements: a work item per (outer index, element of its
// run) finds both without dividing (a 64-bit division is emulated).
template <typename E>
void slice_t(sycl::queue& q, const E* x, E* y, int64_t outer, int64_t dim, int64_t begin, int64_t len, int64_t inner) {
    const int64_t run = len * inner;
    const sycl::range<2> range(static_cast<size_t>(outer), static_cast<size_t>(run));
    syclex::parallel_for(q, range, [=](sycl::item<2> it) {
        const auto o = static_cast<int64_t>(it[0]);
        const auto j = static_cast<int64_t>(it[1]);
        y[o * run + j] = x[(o * dim + begin) * inner + j];
    });
}

template <typename E>
void transpose_t(sycl::queue& q, const E* x, E* y, int64_t n, const Permute& p) {
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> idx) {
        int64_t i = static_cast<int64_t>(idx[0]);
        int64_t off = 0;
        for (int d = p.rank - 1; d >= 0; --d) {
            off += (i % p.out[d]) * p.stride[d];
            i /= p.out[d];
        }
        y[idx] = x[off];
    });
}

}  // namespace

template <typename B>
void buffer_read_rows(sycl::queue& q, const B* buf, float* out, int64_t outer, int64_t dim, int64_t n, int64_t inner,
                      const int32_t* at) {
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(outer * n * inner)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t e = i % inner, r = i / inner % n, o = i / inner / n;
        const int64_t row = at[0] + r;
        out[i] = row >= 0 && row < dim ? static_cast<float>(buf[(o * dim + row) * inner + e]) : 0.0f;
    });
}

template <typename B>
void buffer_write_rows(sycl::queue& q, const float* x, B* buf, int64_t outer, int64_t n, int64_t dim, int64_t inner,
                       const int32_t* place) {
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(outer * n * inner)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t e = i % inner, r = i / inner % n, o = i / inner / n;
        const int64_t row = place[2] + r - place[0];
        if (r >= place[0] && r < place[0] + place[1] && row >= 0 && row < dim) {
            buf[(o * dim + row) * inner + e] = static_cast<B>(x[i]);
        }
    });
}

template void buffer_read_rows<float>(sycl::queue&, const float*, float*, int64_t, int64_t, int64_t, int64_t,
                                      const int32_t*);
template void buffer_read_rows<half>(sycl::queue&, const half*, float*, int64_t, int64_t, int64_t, int64_t,
                                     const int32_t*);
template void buffer_write_rows<float>(sycl::queue&, const float*, float*, int64_t, int64_t, int64_t, int64_t,
                                       const int32_t*);
template void buffer_write_rows<half>(sycl::queue&, const float*, half*, int64_t, int64_t, int64_t, int64_t,
                                      const int32_t*);

namespace {

template <typename V>
void buffer_scatter_t(sycl::queue& q, const V* x, V* buf, int64_t r_count, int64_t dim, int64_t cols,
                      const int32_t* rows) {
    if (r_count <= 0 || cols <= 0) return;
    const sycl::range<2> range(static_cast<size_t>(r_count), static_cast<size_t>(cols));
    syclex::parallel_for(q, range, [=](sycl::item<2> it) {
        const auto r = static_cast<int64_t>(it[0]);
        const auto c = static_cast<int64_t>(it[1]);
        const int64_t dst = rows[r];
        if (dst >= 0 && dst < dim) buf[dst * cols + c] = x[r * cols + c];
    });
}

template <typename V>
void buffer_gather_t(sycl::queue& q, const V* buf, V* out, int64_t r_count, int64_t dim, int64_t cols,
                     const int32_t* rows) {
    if (r_count <= 0 || cols <= 0) return;
    const sycl::range<2> range(static_cast<size_t>(r_count), static_cast<size_t>(cols));
    syclex::parallel_for(q, range, [=](sycl::item<2> it) {
        const auto r = static_cast<int64_t>(it[0]);
        const auto c = static_cast<int64_t>(it[1]);
        const int64_t src = rows[r];
        out[r * cols + c] = src >= 0 && src < dim ? buf[src * cols + c] : V{0};
    });
}

}  // namespace

void buffer_scatter_rows(sycl::queue& q, const float* x, float* buf, int64_t r_count, int64_t dim, int64_t width,
                         const int32_t* rows) {
    const size_t align = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(buf);
    if (width % 4 == 0 && align % 16 == 0) {
        buffer_scatter_t(q, reinterpret_cast<const sycl::vec<float, 4>*>(x),
                         reinterpret_cast<sycl::vec<float, 4>*>(buf), r_count, dim, width / 4, rows);
        return;
    }
    buffer_scatter_t(q, x, buf, r_count, dim, width, rows);
}

void buffer_gather_rows(sycl::queue& q, const float* buf, float* out, int64_t r_count, int64_t dim, int64_t width,
                        const int32_t* rows) {
    const size_t align = reinterpret_cast<uintptr_t>(buf) | reinterpret_cast<uintptr_t>(out);
    if (width % 4 == 0 && align % 16 == 0) {
        buffer_gather_t(q, reinterpret_cast<const sycl::vec<float, 4>*>(buf),
                        reinterpret_cast<sycl::vec<float, 4>*>(out), r_count, dim, width / 4, rows);
        return;
    }
    buffer_gather_t(q, buf, out, r_count, dim, width, rows);
}

namespace {

// One work-item per unit U of the output; the part is found by its byte range.
template <typename U>
void concat_t(sycl::queue& q, const ConcatParts& parts, void* out, int64_t outer) {
    struct Units {
        const U* src[kConcatParts];
        int64_t start[kConcatParts + 1];  // a part's first unit in an output row
    } u{};
    for (int k = 0; k < parts.count; ++k) {
        u.src[k] = static_cast<const U*>(parts.src[k]);
        u.start[k + 1] = u.start[k] + static_cast<int64_t>(parts.bytes[k] / sizeof(U));
    }
    const int count = parts.count;
    const int64_t row = u.start[count];
    U* dst = static_cast<U*>(out);
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(outer * row)), [=](sycl::id<1> idx) {
        const int64_t i = static_cast<int64_t>(idx[0]);
        const int64_t o = i / row;
        const int64_t c = i % row;
        int k = 0;
        while (k + 1 < count && c >= u.start[k + 1]) ++k;
        const int64_t width = u.start[k + 1] - u.start[k];
        dst[i] = u.src[k][o * width + c - u.start[k]];
    });
}

}  // namespace

void concat(sycl::queue& q, const ConcatParts& parts, void* out, int64_t outer) {
    size_t all = reinterpret_cast<uintptr_t>(out);
    for (int k = 0; k < parts.count; ++k) all |= parts.bytes[k] | reinterpret_cast<uintptr_t>(parts.src[k]);
    if (all % 16 == 0) return concat_t<sycl::vec<uint32_t, 4>>(q, parts, out, outer);
    if (all % 4 == 0) return concat_t<uint32_t>(q, parts, out, outer);
    if (all % 2 == 0) return concat_t<uint16_t>(q, parts, out, outer);
    concat_t<uint8_t>(q, parts, out, outer);
}

void slice(sycl::queue& q, const void* x, void* y, size_t elem, int64_t outer, int64_t dim, int64_t begin, int64_t len,
           int64_t inner) {
    switch (elem) {
        case 1:
            return slice_t(q, static_cast<const uint8_t*>(x), static_cast<uint8_t*>(y), outer, dim, begin, len, inner);
        case 2:
            return slice_t(q, static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), outer, dim, begin, len,
                           inner);
        case 4:
            return slice_t(q, static_cast<const uint32_t*>(x), static_cast<uint32_t*>(y), outer, dim, begin, len,
                           inner);
        default:
            return slice_t(q, static_cast<const uint64_t*>(x), static_cast<uint64_t*>(y), outer, dim, begin, len,
                           inner);
    }
}

void transpose(sycl::queue& q, const void* x, void* y, size_t elem, int64_t n, const Permute& p) {
    switch (elem) {
        case 1: return transpose_t(q, static_cast<const uint8_t*>(x), static_cast<uint8_t*>(y), n, p);
        case 2: return transpose_t(q, static_cast<const uint16_t*>(x), static_cast<uint16_t*>(y), n, p);
        case 4: return transpose_t(q, static_cast<const uint32_t*>(x), static_cast<uint32_t*>(y), n, p);
        default: return transpose_t(q, static_cast<const uint64_t*>(x), static_cast<uint64_t*>(y), n, p);
    }
}

void copy_parts(sycl::queue& q, const CopyPart* parts, int count) {
    XS_CHECK(count >= 1 && count <= kCopyParts, "sycl copy_parts: ", count, " parts");
    CopyPart p[kCopyParts];
    int64_t end[kCopyParts];  // where each part ends in the launch's range
    int64_t total = 0;
    for (int j = 0; j < kCopyParts; ++j) {
        if (j < count) p[j] = parts[j];
        total += p[j].count;
        end[j] = total;
    }
    const CopyPart p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    const int64_t e0 = end[0], e1 = end[1], e2 = end[2];
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        if (i < e0) {
            p0.dst[i] = p0.src[i];
        } else if (i < e1) {
            p1.dst[i - e0] = p1.src[i - e0];
        } else if (i < e2) {
            p2.dst[i - e1] = p2.src[i - e1];
        } else {
            p3.dst[i - e2] = p3.src[i - e2];
        }
    });
}

void to_half(sycl::queue& q, const float* x, half* y, int64_t n) {
    syclex::parallel_for(q, sycl::range<1>(static_cast<size_t>(n)),
                         [=](sycl::id<1> i) { y[i] = static_cast<half>(x[i]); });
}

}  // namespace xs::sycl_be
