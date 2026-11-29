#include "quant/linalg.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "util/parallel.h"

namespace xs::linalg {

namespace {

// Vectors of `L` lanes of T (GCC's vector extension, which clang and icpx share): the accumulators of a tile stay in
// registers, whatever width the compiler prefers for loops.
template <typename T, int L>
using Vec [[gnu::vector_size(L * sizeof(T))]] = T;

// c[R x NV*L] += a[R x k] b[k x NV*L]: R rows of a broadcast against NV vectors of b's row.
template <typename T, int L, int R, int NV>
[[gnu::always_inline]] inline void tile(const T* a, int64_t lda, const T* b, int64_t ldb, T* c, int64_t ldc,
                                        int64_t k) {
    using V = Vec<T, L>;
    V acc[R][NV];
#pragma GCC unroll 16
    for (int r = 0; r < R; ++r) {
#pragma GCC unroll 4
        for (int v = 0; v < NV; ++v)
            acc[r][v] = V{};
    }
    for (int64_t p = 0; p < k; ++p) {
        V bv[NV];
#pragma GCC unroll 4
        for (int v = 0; v < NV; ++v)
            std::memcpy(&bv[v], b + p * ldb + v * L, sizeof(V));
#pragma GCC unroll 16
        for (int r = 0; r < R; ++r) {
            const V ar = V{} + a[r * lda + p];  // a scalar operand is broadcast to every lane
#pragma GCC unroll 4
            for (int v = 0; v < NV; ++v)
                acc[r][v] += ar * bv[v];
        }
    }
#pragma GCC unroll 16
    for (int r = 0; r < R; ++r) {
#pragma GCC unroll 4
        for (int v = 0; v < NV; ++v) {
            V cv;
            std::memcpy(&cv, c + r * ldc + v * L, sizeof(V));
            cv += acc[r][v];
            std::memcpy(c + r * ldc + v * L, &cv, sizeof(V));
        }
    }
}

// The same for any rows and cols (the edges of a matrix).
template <typename T>
[[gnu::always_inline]] inline void edge(const T* a, int64_t lda, const T* b, int64_t ldb, T* c, int64_t ldc,
                                        int64_t rows, int64_t cols, int64_t k) {
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t p = 0; p < k; ++p) {
            const T ar = a[r * lda + p];
            for (int64_t l = 0; l < cols; ++l)
                c[r * ldc + l] += ar * b[p * ldb + l];
        }
    }
}

// c[m x n] += a[m x k] b[k x n], one thread: tiles of R rows by NV vectors of L lanes, k in chunks that stay in cache.
// Pack: each chunk of b's rows copied contiguous first, for a b whose rows lie far apart (a wide matrix's columns: a
// page or more a row) and that many row tiles read.
template <typename T, int L, int R, int NV, bool Pack>
[[gnu::always_inline]] inline void block(const T* a, int64_t lda, const T* b, int64_t ldb, T* c, int64_t ldc, int64_t m,
                                         int64_t n, int64_t k) {
    constexpr int64_t W = int64_t{L} * NV;
    constexpr int64_t kChunk = 256;
    thread_local std::vector<T> packed;
    const int64_t ld = Pack ? n : ldb;
    for (int64_t p0 = 0; p0 < k; p0 += kChunk) {
        const int64_t kc = std::min(kChunk, k - p0);
        const T* bb = b + p0 * ldb;
        if constexpr (Pack) {
            packed.resize(static_cast<size_t>(kc * n));
            for (int64_t p = 0; p < kc; ++p)
                std::memcpy(packed.data() + p * n, bb + p * ldb, sizeof(T) * n);
            bb = packed.data();
        }
        int64_t i = 0;
        for (; i + R <= m; i += R) {
            int64_t j = 0;
            for (; j + W <= n; j += W) {
                tile<T, L, R, NV>(a + i * lda + p0, lda, bb + j, ld, c + i * ldc + j, ldc, kc);
            }
            if (j < n) edge(a + i * lda + p0, lda, bb + j, ld, c + i * ldc + j, ldc, R, n - j, kc);
        }
        for (; i < m; ++i) {  // the last rows one at a time, still a vector of columns at a time
            int64_t j = 0;
            for (; j + W <= n; j += W) {
                tile<T, L, 1, NV>(a + i * lda + p0, lda, bb + j, ld, c + i * ldc + j, ldc, kc);
            }
            if (j < n) edge(a + i * lda + p0, lda, bb + j, ld, c + i * ldc + j, ldc, 1, n - j, kc);
        }
    }
}

using BlockF = void (*)(const float*, int64_t, const float*, int64_t, float*, int64_t, int64_t, int64_t, int64_t);
using BlockD = void (*)(const double*, int64_t, const double*, int64_t, double*, int64_t, int64_t, int64_t, int64_t);

// Register tiles: AVX-512 (32 registers of 16 floats) 8 rows by 2 vectors; AVX2 (16 of 8) 6 by 2; SSE2 (16 of 4) 4
// by 2.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define XS_LINALG_DISPATCH 1
[[gnu::target("avx512f,fma")]] void block_f_512(const float* a, int64_t lda, const float* b, int64_t ldb, float* c,
                                                int64_t ldc, int64_t m, int64_t n, int64_t k) {
    block<float, 16, 8, 2, false>(a, lda, b, ldb, c, ldc, m, n, k);
}
[[gnu::target("avx512f,fma")]] void packed_f_512(const float* a, int64_t lda, const float* b, int64_t ldb, float* c,
                                                 int64_t ldc, int64_t m, int64_t n, int64_t k) {
    block<float, 16, 8, 2, true>(a, lda, b, ldb, c, ldc, m, n, k);
}
[[gnu::target("avx2,fma")]] void block_f_256(const float* a, int64_t lda, const float* b, int64_t ldb, float* c,
                                             int64_t ldc, int64_t m, int64_t n, int64_t k) {
    block<float, 8, 6, 2, false>(a, lda, b, ldb, c, ldc, m, n, k);
}
[[gnu::target("avx2,fma")]] void packed_f_256(const float* a, int64_t lda, const float* b, int64_t ldb, float* c,
                                              int64_t ldc, int64_t m, int64_t n, int64_t k) {
    block<float, 8, 6, 2, true>(a, lda, b, ldb, c, ldc, m, n, k);
}
[[gnu::target("avx512f,fma")]] void block_d_512(const double* a, int64_t lda, const double* b, int64_t ldb, double* c,
                                                int64_t ldc, int64_t m, int64_t n, int64_t k) {
    block<double, 8, 8, 2, false>(a, lda, b, ldb, c, ldc, m, n, k);
}
[[gnu::target("avx2,fma")]] void block_d_256(const double* a, int64_t lda, const double* b, int64_t ldb, double* c,
                                             int64_t ldc, int64_t m, int64_t n, int64_t k) {
    block<double, 4, 6, 2, false>(a, lda, b, ldb, c, ldc, m, n, k);
}
#endif
void block_f_any(const float* a, int64_t lda, const float* b, int64_t ldb, float* c, int64_t ldc, int64_t m, int64_t n,
                 int64_t k) {
    block<float, 4, 4, 2, false>(a, lda, b, ldb, c, ldc, m, n, k);
}
void packed_f_any(const float* a, int64_t lda, const float* b, int64_t ldb, float* c, int64_t ldc, int64_t m, int64_t n,
                  int64_t k) {
    block<float, 4, 4, 2, true>(a, lda, b, ldb, c, ldc, m, n, k);
}
void block_d_any(const double* a, int64_t lda, const double* b, int64_t ldb, double* c, int64_t ldc, int64_t m,
                 int64_t n, int64_t k) {
    block<double, 2, 4, 2, false>(a, lda, b, ldb, c, ldc, m, n, k);
}

BlockF block_f() {
#ifdef XS_LINALG_DISPATCH
    static const BlockF f = __builtin_cpu_supports("avx512f")                                 ? block_f_512
                            : __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? block_f_256
                                                                                              : block_f_any;
    return f;
#else
    return block_f_any;
#endif
}

BlockF packed_f() {
#ifdef XS_LINALG_DISPATCH
    static const BlockF f = __builtin_cpu_supports("avx512f")                                 ? packed_f_512
                            : __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? packed_f_256
                                                                                              : packed_f_any;
    return f;
#else
    return packed_f_any;
#endif
}

BlockD block_d() {
#ifdef XS_LINALG_DISPATCH
    static const BlockD f = __builtin_cpu_supports("avx512f")                                 ? block_d_512
                            : __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? block_d_256
                                                                                              : block_d_any;
    return f;
#else
    return block_d_any;
#endif
}

}  // namespace

void syrk_upper_add(const float* x, int64_t rows, int64_t n, int64_t ldx, float* c) {
    if (rows <= 0 || n <= 0) return;
    // x^T, so the rows of the product's left factor are contiguous.
    std::vector<float> xt(static_cast<size_t>(n * rows));
    parallel_ranges(n, [&](int64_t first, int64_t end) {
        for (int64_t i = first; i < end; ++i) {
            for (int64_t t = 0; t < rows; ++t)
                xt[static_cast<size_t>(i * rows + t)] = x[t * ldx + i];
        }
    });
    // Blocks of 64 rows by 256 columns on or above the diagonal.
    constexpr int64_t kRows = 64, kCols = 256;
    const int64_t row_blocks = (n + kRows - 1) / kRows;
    const int64_t col_blocks = (n + kCols - 1) / kCols;
    const BlockF f = packed_f();  // x's rows lie a row of x apart
    parallel_items(row_blocks * col_blocks, [&](int64_t item) {
        const int64_t i0 = (item / col_blocks) * kRows;
        const int64_t j0 = (item % col_blocks) * kCols;
        const int64_t i1 = std::min(n, i0 + kRows), j1 = std::min(n, j0 + kCols);
        if (j1 <= i0) return;  // below the diagonal
        f(xt.data() + i0 * rows, rows, x + j0, ldx, c + i0 * n + j0, n, i1 - i0, j1 - j0, rows);
    });
}

void mirror_upper(float* c, int64_t n) {
    parallel_ranges(n, [&](int64_t first, int64_t end) {
        for (int64_t i = first; i < end; ++i) {
            for (int64_t j = 0; j < i; ++j)
                c[i * n + j] = c[j * n + i];
        }
    });
}

bool cholesky_lower(double* a, int64_t n) {
    constexpr int64_t nb = 128;
    const BlockD f = block_d();
    std::vector<double> panel;
    for (int64_t k0 = 0; k0 < n; k0 += nb) {
        const int64_t b = std::min(nb, n - k0);
        // The diagonal block, unblocked (the earlier panels' updates are in it).
        for (int64_t j = k0; j < k0 + b; ++j) {
            double d = a[j * n + j];
            for (int64_t p = k0; p < j; ++p)
                d -= a[j * n + p] * a[j * n + p];
            if (!(d > 0) || !std::isfinite(d)) return false;
            d = std::sqrt(d);
            a[j * n + j] = d;
            for (int64_t i = j + 1; i < k0 + b; ++i) {
                double s = a[i * n + j];
                for (int64_t p = k0; p < j; ++p)
                    s -= a[i * n + p] * a[j * n + p];
                a[i * n + j] = s / d;
            }
        }
        const int64_t m = n - k0 - b;
        if (m == 0) break;
        // The panel below it: each row solved against the block's factor.
        parallel_ranges(m, [&](int64_t first, int64_t end) {
            for (int64_t i = k0 + b + first; i < k0 + b + end; ++i) {
                for (int64_t j = k0; j < k0 + b; ++j) {
                    double s = a[i * n + j];
                    for (int64_t p = k0; p < j; ++p)
                        s -= a[i * n + p] * a[j * n + p];
                    a[i * n + j] = s / a[j * n + j];
                }
            }
        });
        // The trailing matrix minus the panel times its transpose, the lower triangle (and the diagonal tiles' upper
        // corners, zeroed at the end): -panel^T packed, so the update is a product added.
        panel.assign(static_cast<size_t>(b * m), 0.0);
        parallel_ranges(m, [&](int64_t first, int64_t end) {
            for (int64_t j = first; j < end; ++j) {
                for (int64_t p = 0; p < b; ++p)
                    panel[static_cast<size_t>(p * m + j)] = -a[(k0 + b + j) * n + k0 + p];
            }
        });
        constexpr int64_t kRows = 32;
        parallel_items((m + kRows - 1) / kRows, [&](int64_t item) {
            const int64_t r0 = item * kRows;
            const int64_t rows = std::min(kRows, m - r0);
            const int64_t i = k0 + b + r0;
            f(a + i * n + k0, n, panel.data(), m, a + i * n + k0 + b, n, rows, r0 + rows, b);
        });
    }
    parallel_ranges(n, [&](int64_t first, int64_t end) {
        for (int64_t i = first; i < end; ++i)
            std::fill(a + i * n + i + 1, a + (i + 1) * n, 0.0);
    });
    return true;
}

void gemm_add(const float* a, int64_t lda, const float* b, int64_t ldb, float* c, int64_t ldc, int64_t m, int64_t n,
              int64_t k) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    constexpr int64_t kRows = 64, kCols = 512;
    const int64_t row_blocks = (m + kRows - 1) / kRows;
    const int64_t col_blocks = (n + kCols - 1) / kCols;
    const BlockF f = block_f();
    parallel_items(row_blocks * col_blocks, [&](int64_t item) {
        const int64_t i0 = (item / col_blocks) * kRows;
        const int64_t j0 = (item % col_blocks) * kCols;
        f(a + i0 * lda, lda, b + j0, ldb, c + i0 * ldc + j0, ldc, std::min(kRows, m - i0), std::min(kCols, n - j0), k);
    });
}

void gemm_add_serial(const float* a, int64_t lda, const float* b, int64_t ldb, float* c, int64_t ldc, int64_t m,
                     int64_t n, int64_t k) {
    if (m > 0 && n > 0 && k > 0) block_f()(a, lda, b, ldb, c, ldc, m, n, k);
}

}  // namespace xs::linalg
