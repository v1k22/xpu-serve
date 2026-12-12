#pragma once

// Standalone Intel Xe2 (Battlemage / Arc Pro B60) XMX & 2D-Block-Load intrinsics header
// for Track B (`kernel-lab`) optimization campaigns. Mirrors `src/backend/sycl/core/sycl_xmx.h`
// with zero dependency on `libxs_backend_sycl.a`.
//
// Usage: `#include "xmx_intrinsics.hpp"` in Track B candidates (compiled with `-I/bench/common`).
// Require `[[sycl::reqd_sub_group_size(16)]]` on any kernel calling sub_group16 DPAS / 2D block ops.

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace klab_xmx {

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

}  // namespace klab_xmx

#ifdef __SYCL_DEVICE_ONLY__
#define KLAB_SLM __attribute__((opencl_local))
#else
#define KLAB_SLM
#endif

#ifdef __SYCL_DEVICE_ONLY__
// FP16 DPAS: acc + A (M x 16 f16: lane l holds col l of each row) * B (16 x 16 f16 VNNI: lane l holds col l, K in pairs).
SYCL_EXTERNAL extern "C" klab_xmx::float8_v __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(
    klab_xmx::float8_v acc, klab_xmx::short8_v a, klab_xmx::int8_v b);
SYCL_EXTERNAL extern "C" float __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_1(
    float acc, short a, klab_xmx::int8_v b);
SYCL_EXTERNAL extern "C" klab_xmx::float2_v __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_2(
    klab_xmx::float2_v acc, klab_xmx::short2_v a, klab_xmx::int8_v b);
SYCL_EXTERNAL extern "C" klab_xmx::float4_v __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_4(
    klab_xmx::float4_v acc, klab_xmx::short4_v a, klab_xmx::int8_v b);

// W4A8 INT DPAS: acc + A (8 x 32 s8: lane l holds 2 s8/row in short) * B (32 x 16 s4: lane l holds 32 nibbles in 4 dwords).
SYCL_EXTERNAL extern "C" klab_xmx::int8_v __builtin_IB_sub_group16_idpas_s8_s4_8_8(
    klab_xmx::int8_v acc, klab_xmx::short8_v a, klab_xmx::int4_v b);

// 1D & 2D subgroup block loads / stores / prefetches (width/height/pitch in bytes minus 1; cache=4 for L1+L3).
SYCL_EXTERNAL extern "C" unsigned __builtin_IB_simd_block_read_1_global(const unsigned* p);
SYCL_EXTERNAL extern "C" klab_xmx::ushort8_v __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord);
SYCL_EXTERNAL extern "C" klab_xmx::ushort16_v __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord);
SYCL_EXTERNAL extern "C" klab_xmx::ushort32_v __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord);
SYCL_EXTERNAL extern "C" klab_xmx::ushort64_v __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord);
SYCL_EXTERNAL extern "C" klab_xmx::uint16_v __builtin_IB_subgroup_block_read_cacheopts_transform_u16_k16n16v2(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord, int cache);
SYCL_EXTERNAL extern "C" klab_xmx::uint8_v __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord);
SYCL_EXTERNAL extern "C" klab_xmx::uint16_v __builtin_IB_subgroup_block_read_cacheopts_u32_m16k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord, int cache);
SYCL_EXTERNAL extern "C" klab_xmx::ushort16_v __builtin_IB_subgroup_block_read_cacheopts_u16_m16k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord, int cache);
SYCL_EXTERNAL extern "C" klab_xmx::uint16_v __builtin_IB_subgroup_block_read_flat_u32_m16k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord);
SYCL_EXTERNAL extern "C" klab_xmx::uint8_v __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord);
SYCL_EXTERNAL extern "C" klab_xmx::ushort16_v __builtin_IB_simd_block_read_16_local_h(
    const KLAB_SLM unsigned short* p);
SYCL_EXTERNAL extern "C" void __builtin_IB_thread_group_barrier_signal();
SYCL_EXTERNAL extern "C" void __builtin_IB_thread_group_barrier_wait();
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_read_prefetch_u16_m32k16v2(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord, int cache);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_read_prefetch_u32_m8k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord, int cache);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_read_prefetch_u32_m16k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord, int cache);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_read_prefetch_u32_m32k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord, int cache);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_write_flat_u16_m8k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord, klab_xmx::ushort8_v data);
SYCL_EXTERNAL extern "C" void __builtin_IB_subgroup_block_write_flat_u32_m8k16v1(
    long base, int width_m1, int height_m1, int pitch_m1, klab_xmx::int2_v coord, klab_xmx::uint8_v data);
#else
inline klab_xmx::float8_v __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_8(klab_xmx::float8_v acc, klab_xmx::short8_v, klab_xmx::int8_v) { return acc; }
inline float __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_1(float acc, short, klab_xmx::int8_v) { return acc; }
inline klab_xmx::float2_v __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_2(klab_xmx::float2_v acc, klab_xmx::short2_v, klab_xmx::int8_v) { return acc; }
inline klab_xmx::float4_v __builtin_IB_sub_group16_fdpas_f_f_hf_hf_8_4(klab_xmx::float4_v acc, klab_xmx::short4_v, klab_xmx::int8_v) { return acc; }
inline klab_xmx::int8_v __builtin_IB_sub_group16_idpas_s8_s4_8_8(klab_xmx::int8_v acc, klab_xmx::short8_v, klab_xmx::int4_v) { return acc; }
inline unsigned __builtin_IB_simd_block_read_1_global(const unsigned* p) { return *p; }
inline klab_xmx::ushort8_v __builtin_IB_subgroup_block_read_flat_u16_m8k16v1(long, int, int, int, klab_xmx::int2_v) { return {}; }
inline klab_xmx::ushort16_v __builtin_IB_subgroup_block_read_flat_u16_m16k16v1(long, int, int, int, klab_xmx::int2_v) { return {}; }
inline klab_xmx::ushort32_v __builtin_IB_subgroup_block_read_flat_u16_m32k16v1(long, int, int, int, klab_xmx::int2_v) { return {}; }
inline klab_xmx::ushort64_v __builtin_IB_subgroup_block_read_flat_u16_m32k16v2(long, int, int, int, klab_xmx::int2_v) { return {}; }
inline klab_xmx::uint16_v __builtin_IB_subgroup_block_read_cacheopts_transform_u16_k16n16v2(long, int, int, int, klab_xmx::int2_v, int) { return {}; }
inline klab_xmx::uint8_v __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(long, int, int, int, klab_xmx::int2_v) { return {}; }
inline klab_xmx::uint16_v __builtin_IB_subgroup_block_read_cacheopts_u32_m16k16v1(long, int, int, int, klab_xmx::int2_v, int) { return {}; }
inline klab_xmx::ushort16_v __builtin_IB_subgroup_block_read_cacheopts_u16_m16k16v1(long, int, int, int, klab_xmx::int2_v, int) { return {}; }
inline klab_xmx::uint16_v __builtin_IB_subgroup_block_read_flat_u32_m16k16v1(long, int, int, int, klab_xmx::int2_v) { return {}; }
inline klab_xmx::uint8_v __builtin_IB_subgroup_block_read_flat_u32_m8k16v1(long, int, int, int, klab_xmx::int2_v) { return {}; }
inline klab_xmx::ushort16_v __builtin_IB_simd_block_read_16_local_h(const unsigned short*) { return {}; }
inline void __builtin_IB_thread_group_barrier_signal() {}
inline void __builtin_IB_thread_group_barrier_wait() {}
inline void __builtin_IB_subgroup_block_read_prefetch_u16_m32k16v2(long, int, int, int, klab_xmx::int2_v, int) {}
inline void __builtin_IB_subgroup_block_read_prefetch_u32_m8k16v1(long, int, int, int, klab_xmx::int2_v, int) {}
inline void __builtin_IB_subgroup_block_read_prefetch_u32_m16k16v1(long, int, int, int, klab_xmx::int2_v, int) {}
inline void __builtin_IB_subgroup_block_read_prefetch_u32_m32k16v1(long, int, int, int, klab_xmx::int2_v, int) {}
inline void __builtin_IB_subgroup_block_write_flat_u16_m8k16v1(long, int, int, int, klab_xmx::int2_v, klab_xmx::ushort8_v) {}
inline void __builtin_IB_subgroup_block_write_flat_u32_m8k16v1(long, int, int, int, klab_xmx::int2_v, klab_xmx::uint8_v) {}
#endif
