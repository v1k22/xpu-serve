#pragma once

// Dense host linear algebra for data-aware quantization (GPTQ): the Hessian of a matmul's inputs, its Cholesky factor,
// and the updates that spread a column's rounding error over the columns after it. Row-major, multithreaded, with
// AVX-512 and AVX2 code paths chosen at run time (target_clones) in a build for any x86-64.

#include <cstdint>

namespace xs::linalg {

// c[n x n] += x^T x for x [rows x n] (row-major, ldx >= n): the upper triangle and the diagonal (j >= i); the lower
// triangle is left as it was (mirror_upper fills it).
void syrk_upper_add(const float* x, int64_t rows, int64_t n, int64_t ldx, float* c);
// c[i][j] = c[j][i] for j < i.
void mirror_upper(float* c, int64_t n);

// In place: a [n x n] symmetric positive definite (its lower triangle read) becomes its lower Cholesky factor L
// (a = L L^T), the upper triangle zeroed. False (a then undefined) when a is not positive definite.
bool cholesky_lower(double* a, int64_t n);

// c[m x n] += a[m x k] b[k x n] (ld* the row strides), on every thread; gemm_add_serial on the calling one.
void gemm_add(const float* a, int64_t lda, const float* b, int64_t ldb, float* c, int64_t ldc, int64_t m, int64_t n,
              int64_t k);
void gemm_add_serial(const float* a, int64_t lda, const float* b, int64_t ldb, float* c, int64_t ldc, int64_t m,
                     int64_t n, int64_t k);

}  // namespace xs::linalg
