#pragma once

// What the kernels written against the matrix engines directly share (sycl_quant_gemm.cpp, sycl_block_kernels.cpp):
// the IGC builtins for DPAS and 2D block loads, their operand types, and the launch that prepares x for the GEMVs on
// them.

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

namespace xs::sycl_be {

typedef float float8_v __attribute__((ext_vector_type(8)));
typedef float float4_v __attribute__((ext_vector_type(4)));
typedef float float2_v __attribute__((ext_vector_type(2)));
typedef short short16_v __attribute__((ext_vector_type(16)));
typedef short short8_v __attribute__((ext_vector_type(8)));
typedef short short4_v __attribute__((ext_vector_type(4)));
typedef short short2_v __attribute__((ext_vector_type(2)));
typedef int int8_v __attribute__((ext_vector_type(8)));
typedef int int4_v __attribute__((ext_vector_type(4)));
typedef int int2_v __attribute__((ext_vector_type(2)));
typedef unsigned short ushort8_v __attribute__((ext_vector_type(8)));
typedef unsigned short ushort16_v __attribute__((ext_vector_type(16)));
typedef unsigned short ushort32_v __attribute__((ext_vector_type(32)));
typedef unsigned short ushort64_v __attribute__((ext_vector_type(64)));
typedef unsigned uint4_v __attribute__((ext_vector_type(4)));
typedef unsigned uint8_v __attribute__((ext_vector_type(8)));
typedef unsigned uint16_v __attribute__((ext_vector_type(16)));
typedef _Float16 h2_v __attribute__((ext_vector_type(2)));

}  // namespace xs::sycl_be

#ifdef __SYCL_DEVICE_ONLY__
#define XS_SLM __attribute__((opencl_local))  // a local-memory pointer's address space
#else
#define XS_SLM
#endif

#ifdef __SYCL_DEVICE_ONLY__
// acc + A (8 x 16 f16: lane l holds column l of each row) * B (16 x 16 f16: lane l holds column l, K in pairs).
SYCL_EXTERNAL extern "C" xs::sycl_be::float8_v __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(
    xs::sycl_be::float8_v acc, xs::sycl_be::short8_v a, xs::sycl_be::int8_v b);
// The same over 1, 2 or 4 rows of A.
SYCL_EXTERNAL extern "C" float __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_1(float acc, short a, xs::sycl_be::int8_v b);
SYCL_EXTERNAL extern "C" xs::sycl_be::float2_v __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_2(
    xs::sycl_be::float2_v acc, xs::sycl_be::short2_v a, xs::sycl_be::int8_v b);
SYCL_EXTERNAL extern "C" xs::sycl_be::float4_v __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_4(
    xs::sycl_be::float4_v acc, xs::sycl_be::short4_v a, xs::sycl_be::int8_v b);
// acc + A (8 x 32 s8: lane l holds two s8 per row in a short) * B (32 x 16 s4: lane l holds 32 nibbles in 4 dwords).
SYCL_EXTERNAL extern "C" xs::sycl_be::int8_v __builtin_IB_sub_group16_idpas_s8_s4_8_8(
    xs::sycl_be::int8_v acc, xs::sycl_be::short8_v a, xs::sycl_be::int4_v b);
// The sub-group's 16 consecutive 32-bit elements at p, lane l reading p[l], as one load.
SYCL_EXTERNAL extern "C" unsigned __builtin_IB_simd_block_read_1_global(const unsigned* p);
// An 8 x 16 tile of 16-bit elements at (coord.x, coord.y) of a surface (width and pitch in bytes, minus one), in the
// DPAS A layout; elements past the surface read as zero.
SYCL_EXTERNAL extern "C" xs::sycl_be::ushort8_v __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord);
// The same for 32 rows: four 8 x 16 tiles, rows 8 j .. 8 j + 7 in elements 8 j .. 8 j + 7.
SYCL_EXTERNAL extern "C" xs::sycl_be::ushort32_v __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord);
// ... and for 16 rows.
SYCL_EXTERNAL extern "C" xs::sycl_be::ushort16_v __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord);
// 32 rows of two 16-column blocks side by side (2 KB): block c, row r in element 32 c + r.
SYCL_EXTERNAL extern "C" xs::sycl_be::ushort64_v __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord);
// 16 rows of two 16-column blocks of 16-bit elements in the DPAS B layout (VNNI: lane l holds column l, dword p rows
// 2 p and 2 p + 1; the second block in dwords 8 to 15), read through the caches `cache` names (4: L1 and L3).
SYCL_EXTERNAL extern "C" xs::sycl_be::uint16_v __builtin_IB_subgroup_block_read_cacheopts_transform_u16_k16n16v2(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord, int cache);
// 16 rows of 8 dwords transposed: lane l holds row l, dword p its column p.
SYCL_EXTERNAL extern "C" xs::sycl_be::uint8_v __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord);
// 16 rows of 16 dwords, or of 16 16-bit elements, through the caches `cache` names (lane l: column l of every row).
SYCL_EXTERNAL extern "C" xs::sycl_be::uint16_v __builtin_IB_subgroup_block_read_cacheopts_u32_m16k16v1(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord, int cache);
SYCL_EXTERNAL extern "C" xs::sycl_be::ushort16_v __builtin_IB_subgroup_block_read_cacheopts_u16_m16k16v1(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord, int cache);
// 256 16-bit elements of local memory at p: lane l's element i is p[i * 16 + l].
SYCL_EXTERNAL extern "C" xs::sycl_be::ushort16_v __builtin_IB_simd_block_read_16_local_h(
    const XS_SLM unsigned short* p);
// A work-group barrier in two halves: signal arrives, wait waits for every arrival (a split barrier).
SYCL_EXTERNAL extern "C" void __builtin_IB_thread_group_barrier_signal();
SYCL_EXTERNAL extern "C" void __builtin_IB_thread_group_barrier_wait();
// A prefetch of 32 rows of two 16-column blocks of 16-bit elements (2 KB) into the caches `cache` names.
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_read_prefetch_u16_m32k16v2(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord, int cache);
// 16 rows of 16 dwords (two B operands stored in DPAS order, 8 rows each): lane l reads column l of every row.
SYCL_EXTERNAL extern "C" xs::sycl_be::uint16_v __builtin_IB_subgroup_block_read_flat_u32_m16k16v1(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord);
// ... and 8 rows of 16 dwords (an 8 x 16 f32 tile).
SYCL_EXTERNAL extern "C" xs::sycl_be::uint8_v __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord);
// Prefetches of 8, 16 or 32 rows of 16 dwords into the caches `cache` names (4: L1 and L3).
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_read_prefetch_u32_m8k16v1(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord, int cache);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_read_prefetch_u32_m16k16v1(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord, int cache);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_read_prefetch_u32_m32k16v1(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord, int cache);
// An 8 x 16 tile of 16-bit elements written at (coord.x, coord.y); elements past the surface are dropped.
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_write_flat_u16_m8k16v1(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord,
    xs::sycl_be::ushort8_v data);
// An 8 x 16 tile of 32-bit elements written likewise.
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_write_flat_u32_m8k16v1(
    long base, int width_minus_one, int height_minus_one, int pitch_minus_one, xs::sycl_be::int2_v coord,
    xs::sycl_be::uint8_v data);
#else
inline xs::sycl_be::float8_v __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(xs::sycl_be::float8_v acc,
                                                                          xs::sycl_be::short8_v, xs::sycl_be::int8_v) {
    return acc;
}
inline float __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_1(float acc, short, xs::sycl_be::int8_v) {
    return acc;
}
inline xs::sycl_be::float2_v __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_2(xs::sycl_be::float2_v acc,
                                                                          xs::sycl_be::short2_v, xs::sycl_be::int8_v) {
    return acc;
}
inline xs::sycl_be::float4_v __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_4(xs::sycl_be::float4_v acc,
                                                                          xs::sycl_be::short4_v, xs::sycl_be::int8_v) {
    return acc;
}
inline xs::sycl_be::int8_v __builtin_IB_sub_group16_idpas_s8_s4_8_8(xs::sycl_be::int8_v acc, xs::sycl_be::short8_v,
                                                                    xs::sycl_be::int4_v) {
    return acc;
}
inline unsigned __builtin_IB_simd_block_read_1_global(const unsigned* p) {
    return *p;
}
inline xs::sycl_be::ushort8_v __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(long, int, int, int,
                                                                                xs::sycl_be::int2_v) {
    return {};
}
inline xs::sycl_be::ushort32_v __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(long, int, int, int,
                                                                                  xs::sycl_be::int2_v) {
    return {};
}
inline xs::sycl_be::ushort16_v __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(long, int, int, int,
                                                                                  xs::sycl_be::int2_v) {
    return {};
}
inline xs::sycl_be::uint16_v __builtin_IB_subgroup_block_read_flat_u32_m16k16v1(long, int, int, int,
                                                                                xs::sycl_be::int2_v) {
    return {};
}
inline xs::sycl_be::ushort64_v __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long, int, int, int,
                                                                                  xs::sycl_be::int2_v) {
    return {};
}
inline xs::sycl_be::uint16_v __builtin_IB_subgroup_block_read_cacheopts_transform_u16_k16n16v2(long, int, int, int,
                                                                                               xs::sycl_be::int2_v,
                                                                                               int) {
    return {};
}
inline xs::sycl_be::uint8_v __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(long, int, int, int,
                                                                                   xs::sycl_be::int2_v) {
    return {};
}
inline void __builtin_IB_subgroup_block_read_prefetch_u16_m32k16v2(long, int, int, int, xs::sycl_be::int2_v, int) {}
inline xs::sycl_be::uint16_v __builtin_IB_subgroup_block_read_cacheopts_u32_m16k16v1(long, int, int, int,
                                                                                      xs::sycl_be::int2_v, int) {
    return {};
}
inline xs::sycl_be::ushort16_v __builtin_IB_subgroup_block_read_cacheopts_u16_m16k16v1(long, int, int, int,
                                                                                        xs::sycl_be::int2_v, int) {
    return {};
}
inline xs::sycl_be::ushort16_v __builtin_IB_simd_block_read_16_local_h(const unsigned short*) {
    return {};
}
inline void __builtin_IB_thread_group_barrier_signal() {}
inline void __builtin_IB_thread_group_barrier_wait() {}
inline xs::sycl_be::uint8_v __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(long, int, int, int,
                                                                              xs::sycl_be::int2_v) {
    return {};
}
inline void __builtin_IB_subgroup_block_write_flat_u32_m8k16v1(long, int, int, int, xs::sycl_be::int2_v,
                                                              xs::sycl_be::uint8_v) {}
inline void __builtin_IB_subgroup_block_read_prefetch_u32_m8k16v1(long, int, int, int, xs::sycl_be::int2_v, int) {}
inline void __builtin_IB_subgroup_block_read_prefetch_u32_m16k16v1(long, int, int, int, xs::sycl_be::int2_v, int) {}
inline void __builtin_IB_subgroup_block_read_prefetch_u32_m32k16v1(long, int, int, int, xs::sycl_be::int2_v, int) {}
inline void __builtin_IB_subgroup_block_write_flat_u16_m8k16v1(long, int, int, int, xs::sycl_be::int2_v,
                                                              xs::sycl_be::ushort8_v) {}
#endif

namespace xs::sycl_be {

// The GEMVs on the matrix engines read x as the A operand: [M, K] in f16 (rows past M read as zero), and per group of
// columns each row's sum of those f16 values, xs [K / group][R] (R: M rounded up to 8, 16 or 32; zero in the rows past
// M). xmx_prep writes both from x in f32 (times AWQ input scales, or null) into `out`, xmx_prep_bytes long: x at the
// start, the sums at xmx_x_bytes (sycl_xmx_gemv.cpp). K a multiple of 256, a group of 16, 32, 64 or 128.
size_t xmx_x_bytes(int64_t m, int64_t k);
size_t xmx_prep_bytes(int64_t m, int64_t k, int group);
void xmx_prep(sycl::queue& q, const float* x, const float* in_scales, void* out, int64_t m, int64_t k, int group);

}  // namespace xs::sycl_be
