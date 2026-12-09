// SPDX-License-Identifier: Apache-2.0
// Block-Sparse INT8 3D Self-Attention CUDA Kernels for Wan 2.2 Animate (sm_89).
//
// Consumes comfy_kitchen::PrequantizedInt8Attention tensors directly (CTA_K=128,
// head_dim=128, per-thread Q/K scales, per-channel V scale, 16-elem MMA-permuted V)
// with zero redundant quantization. Combines:
//   1. Coalesced INT8 Q/K/V block pooling (mean Q/K, unscaled sum V)
//   2. 3D spatio-temporal mandatory routing (Frame 0 ref sink + |t_q - t_k| <= R)
//      + exact radix-select top-k salient blocks + optional pooled-tail weights
//   3. SM89 register-cached-Q, double-buffered-K, pipelined-PV INT8 sparse attention
//      kernel that completely skips non-selected KV tiles (0 loads, 0 MMA) and
//      merges the pooled tail inside the epilogue before V-scale normalization.

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_pipeline_primitives.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <type_traits>

namespace wan_sparse {

constexpr float LOG2E = 1.44269504088896340736f;
constexpr float S_U8_OFFSET = 7.9943534f; // log2(255.0)

__host__ __device__ __forceinline__ uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1u) / b;
}

__device__ __forceinline__ uint32_t get_lane_id() { return threadIdx.x; }
__device__ __forceinline__ uint32_t get_warp_id() { return threadIdx.y; }

// ============================================================================
// Low-level PTX helpers (cp.async, ldmatrix, INT8 MMA, fast exp2/rcp, pack_u8)
// ============================================================================

__device__ __forceinline__ float ptx_exp2(float x) {
  float y;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float ptx_rcp(float x) {
  float y;
  asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float i2f_exact(int32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  return __int_as_float(x + 0x4B400000) - 12582912.0f;
#else
  return __int2float_rn(x);
#endif
}

__device__ __forceinline__ uint32_t pack_u8x4(float a, float b, float c, float d) {
  uint32_t qa, qb, qc, qd;
  asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(qa) : "f"(a));
  asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(qb) : "f"(b));
  asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(qc) : "f"(c));
  asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(qd) : "f"(d));
  uint32_t qdc, packed;
  asm volatile("cvt.pack.sat.u8.s32.b32 %0, %1, %2, 0;"
               : "=r"(qdc) : "r"(qd), "r"(qc));
  asm volatile("cvt.pack.sat.u8.s32.b32 %0, %1, %2, %3;"
               : "=r"(packed) : "r"(qb), "r"(qa), "r"(qdc));
  return packed;
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <size_t N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void cp_async_128b(void *smem_ptr, const void *gmem_ptr) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, 16;\n"
               :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_128b_pred(void *smem_ptr, const void *gmem_ptr, bool pred) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "{\n"
      " .reg .pred p;\n"
      " setp.ne.b32 p, %0, 0;\n"
      " @p cp.async.cg.shared.global.L2::128B [%1], [%2], 16;\n"
      "}\n"
      :: "r"((int)pred), "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void ldmatrix_m8n8x2(uint32_t *R, const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(R[0]), "=r"(R[1]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_m8n8x4(uint32_t *R, const void *smem_ptr) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3]) : "r"(addr));
}

template <bool INIT>
__device__ __forceinline__ void mma_m16n16k32_s8s8s32(int32_t *C, const uint32_t *A, const uint32_t *B) {
  if constexpr (INIT) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(C[0]), "=r"(C[1]), "=r"(C[2]), "=r"(C[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]),
          "r"(B[0]), "r"(B[1]), "r"(0), "r"(0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(C[4]), "=r"(C[5]), "=r"(C[6]), "=r"(C[7])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]),
          "r"(B[2]), "r"(B[3]), "r"(0), "r"(0), "r"(0), "r"(0));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(C[0]), "=r"(C[1]), "=r"(C[2]), "=r"(C[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]),
          "r"(B[0]), "r"(B[1]), "r"(C[0]), "r"(C[1]), "r"(C[2]), "r"(C[3]));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(C[4]), "=r"(C[5]), "=r"(C[6]), "=r"(C[7])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]),
          "r"(B[2]), "r"(B[3]), "r"(C[4]), "r"(C[5]), "r"(C[6]), "r"(C[7]));
  }
}

template <bool INIT>
__device__ __forceinline__ void mma_m16n8k32_u8s8s32(int32_t *C, const uint32_t *A, const uint32_t *B) {
  if constexpr (INIT) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(C[0]), "=r"(C[1]), "=r"(C[2]), "=r"(C[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]),
          "r"(B[0]), "r"(B[1]), "r"(0), "r"(0), "r"(0), "r"(0));
  } else {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(C[0]), "=r"(C[1]), "=r"(C[2]), "=r"(C[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]),
          "r"(B[0]), "r"(B[1]), "r"(C[0]), "r"(C[1]), "r"(C[2]), "r"(C[3]));
  }
}

// 128B swizzled shared memory wrapper (16B = uint4 units).
template <uint32_t STRIDE_B128>
struct Smem128B {
  static_assert(STRIDE_B128 % 8 == 0, "Stride must be a multiple of 8");
  uint4 *base;

  __device__ __forceinline__ explicit Smem128B(void *ptr)
      : base(reinterpret_cast<uint4 *>(ptr)) {}

  __device__ __forceinline__ void set_base(void *ptr) {
    base = reinterpret_cast<uint4 *>(ptr);
  }

  static __device__ __forceinline__ uint32_t permuted_offset(uint32_t row, uint32_t col) {
    return row * STRIDE_B128 + (col ^ (row & 7u));
  }

  template <uint32_t STEP>
  static __device__ __forceinline__ uint32_t advance_row(uint32_t off) {
    if constexpr (STEP == 4) {
      return (off ^ 0x4u) + 4u * STRIDE_B128;
    } else {
      static_assert(STEP % 8 == 0);
      return off + STEP * STRIDE_B128;
    }
  }

  static __device__ __forceinline__ uint32_t advance_col2(uint32_t off, uint32_t step_idx) {
    return (off ^ (0x2u + (0x4u * (step_idx & 1u)))) + ((step_idx & 3u) == 3u) * 8u;
  }

  __device__ __forceinline__ void load_128b_async(uint32_t off, const void *gptr) const {
    cp_async_128b(base + off, gptr);
  }

  __device__ __forceinline__ void load_128b_async_pred(uint32_t off, const void *gptr, bool pred) const {
    cp_async_128b_pred(base + off, gptr, pred);
  }

  __device__ __forceinline__ void store_128b(uint32_t off, void *gptr) const {
    *reinterpret_cast<uint4 *>(gptr) = base[off];
  }
};

// ============================================================================
// Kernel 1A / 1B / 1C: Coalesced INT8 Q, K, V Block Pooling (CTA=128, D=128)
// ============================================================================

__global__ void pool_q_int8_kernel(
    const int8_t *__restrict__ Q,
    const float *__restrict__ Q_scale,
    float *__restrict__ Q_mean,
    uint32_t num_q_blk,
    uint32_t qo_len) {
  const uint32_t q_blk = blockIdx.x;
  const uint32_t head_id = blockIdx.y;
  const uint32_t batch_id = blockIdx.z;
  const uint32_t num_heads = gridDim.y;
  const uint32_t bh = batch_id * num_heads + head_id;

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5; // 0..3

  const uint32_t blk_start = q_blk * 128u;
  const uint32_t blk_rows = min(128u, qo_len - blk_start);

  // Per-thread Q scales: 32 floats per 128-row Q block = 8 floats per 32-row warp group.
  const float *qs_ptr = Q_scale + (static_cast<uint64_t>(bh) * num_q_blk + q_blk) * 32u + warp * 8u;
  float qs[8];
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    qs[i] = qs_ptr[i];
  }

  const int8_t *q_base = Q + (static_cast<uint64_t>(bh) * qo_len + blk_start + warp * 32u) * 128u;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  const uint32_t warp_start = warp * 32u;
  const uint32_t warp_rows = (blk_rows > warp_start) ? min(32u, blk_rows - warp_start) : 0u;

  if (warp_rows == 32u) {
#pragma unroll 4
    for (uint32_t r = 0; r < 32u; ++r) {
      const char4 v = reinterpret_cast<const char4 *>(q_base + r * 128u)[lane];
      const float sc = qs[r & 7u];
      acc0 = fmaf(static_cast<float>(v.x), sc, acc0);
      acc1 = fmaf(static_cast<float>(v.y), sc, acc1);
      acc2 = fmaf(static_cast<float>(v.z), sc, acc2);
      acc3 = fmaf(static_cast<float>(v.w), sc, acc3);
    }
  } else {
    for (uint32_t r = 0; r < warp_rows; ++r) {
      const char4 v = reinterpret_cast<const char4 *>(q_base + r * 128u)[lane];
      const float sc = qs[r & 7u];
      acc0 = fmaf(static_cast<float>(v.x), sc, acc0);
      acc1 = fmaf(static_cast<float>(v.y), sc, acc1);
      acc2 = fmaf(static_cast<float>(v.z), sc, acc2);
      acc3 = fmaf(static_cast<float>(v.w), sc, acc3);
    }
  }

  __shared__ float smem[4][128];
  smem[warp][lane * 4u + 0u] = acc0;
  smem[warp][lane * 4u + 1u] = acc1;
  smem[warp][lane * 4u + 2u] = acc2;
  smem[warp][lane * 4u + 3u] = acc3;
  __syncthreads();

  const uint32_t d = threadIdx.x;
  const float inv_len = 1.0f / static_cast<float>(blk_rows);
  const float sum = smem[0][d] + smem[1][d] + smem[2][d] + smem[3][d];
  Q_mean[(static_cast<uint64_t>(bh) * num_q_blk + q_blk) * 128u + d] = sum * inv_len;
}

__global__ void pool_k_int8_kernel(
    const int8_t *__restrict__ K,
    const float *__restrict__ K_scale,
    float *__restrict__ K_mean,
    uint32_t num_k_blk,
    uint32_t kv_len) {
  const uint32_t k_blk = blockIdx.x;
  const uint32_t head_id = blockIdx.y;
  const uint32_t batch_id = blockIdx.z;
  const uint32_t num_kv_heads = gridDim.y;
  const uint32_t bh = batch_id * num_kv_heads + head_id;

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;

  const uint32_t blk_start = k_blk * 128u;
  const uint32_t blk_rows = min(128u, kv_len - blk_start);

  // Per-thread K scales: 4 floats per 128-row K block, indexed by (r % 8) / 2.
  const float *ks_ptr = K_scale + (static_cast<uint64_t>(bh) * num_k_blk + k_blk) * 4u;
  float ks[4];
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    ks[i] = ks_ptr[i];
  }

  const int8_t *k_base = K + (static_cast<uint64_t>(bh) * kv_len + blk_start + warp * 32u) * 128u;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  const uint32_t warp_start = warp * 32u;
  const uint32_t warp_rows = (blk_rows > warp_start) ? min(32u, blk_rows - warp_start) : 0u;

  if (warp_rows == 32u) {
#pragma unroll 4
    for (uint32_t r = 0; r < 32u; ++r) {
      const char4 v = reinterpret_cast<const char4 *>(k_base + r * 128u)[lane];
      const float sc = ks[(r & 7u) >> 1];
      acc0 = fmaf(static_cast<float>(v.x), sc, acc0);
      acc1 = fmaf(static_cast<float>(v.y), sc, acc1);
      acc2 = fmaf(static_cast<float>(v.z), sc, acc2);
      acc3 = fmaf(static_cast<float>(v.w), sc, acc3);
    }
  } else {
    for (uint32_t r = 0; r < warp_rows; ++r) {
      const char4 v = reinterpret_cast<const char4 *>(k_base + r * 128u)[lane];
      const float sc = ks[(r & 7u) >> 1];
      acc0 = fmaf(static_cast<float>(v.x), sc, acc0);
      acc1 = fmaf(static_cast<float>(v.y), sc, acc1);
      acc2 = fmaf(static_cast<float>(v.z), sc, acc2);
      acc3 = fmaf(static_cast<float>(v.w), sc, acc3);
    }
  }

  __shared__ float smem[4][128];
  smem[warp][lane * 4u + 0u] = acc0;
  smem[warp][lane * 4u + 1u] = acc1;
  smem[warp][lane * 4u + 2u] = acc2;
  smem[warp][lane * 4u + 3u] = acc3;
  __syncthreads();

  const uint32_t d = threadIdx.x;
  const float inv_len = 1.0f / static_cast<float>(blk_rows);
  const float sum = smem[0][d] + smem[1][d] + smem[2][d] + smem[3][d];
  K_mean[(static_cast<uint64_t>(bh) * num_k_blk + k_blk) * 128u + d] = sum * inv_len;
}

__device__ __forceinline__ uint32_t v_perm_orig_pos_in16(uint32_t p) {
  // Inverse of comfy_kitchen's 16-token V permutation [0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15].
  return (((p >> 1) & 1u) << 3) | ((p >> 2) << 1) | (p & 1u);
}

__global__ void pool_v_int8_kernel(
    const int8_t *__restrict__ V,
    float *__restrict__ V_sum,
    uint32_t num_k_blk,
    uint32_t kv_len,
    uint32_t padded_k) {
  const uint32_t k_blk = blockIdx.x;
  const uint32_t head_id = blockIdx.y;
  const uint32_t batch_id = blockIdx.z;
  const uint32_t num_kv_heads = gridDim.y;
  const uint32_t bh = batch_id * num_kv_heads + head_id;

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5; // 4 warps, 32 channels each

  const uint32_t blk_start = k_blk * 128u;
  const bool is_ragged = (blk_start + 128u > kv_len);

  // Precompute valid mask for this lane's 4 bytes when on the ragged last block.
  uint32_t p0 = lane * 4u;
  bool m0 = true, m1 = true, m2 = true, m3 = true;
  if (is_ragged) {
    const uint32_t chunk = p0 & ~15u;
    const uint32_t rem = p0 & 15u;
    m0 = (blk_start + chunk + v_perm_orig_pos_in16(rem + 0u)) < kv_len;
    m1 = (blk_start + chunk + v_perm_orig_pos_in16(rem + 1u)) < kv_len;
    m2 = (blk_start + chunk + v_perm_orig_pos_in16(rem + 2u)) < kv_len;
    m3 = (blk_start + chunk + v_perm_orig_pos_in16(rem + 3u)) < kv_len;
  }

  __shared__ float smem_out[128];
  const uint64_t bh_base = static_cast<uint64_t>(bh) * 128u;

#pragma unroll 4
  for (uint32_t i = 0; i < 32u; ++i) {
    const uint32_t d = warp * 32u + i;
    const int8_t *row_ptr = V + (bh_base + d) * padded_k + blk_start;
    const char4 v = reinterpret_cast<const char4 *>(row_ptr)[lane];
    int32_t s;
    if (!is_ragged) {
      s = static_cast<int32_t>(v.x) + static_cast<int32_t>(v.y) +
          static_cast<int32_t>(v.z) + static_cast<int32_t>(v.w);
    } else {
      s = (m0 ? static_cast<int32_t>(v.x) : 0) +
          (m1 ? static_cast<int32_t>(v.y) : 0) +
          (m2 ? static_cast<int32_t>(v.z) : 0) +
          (m3 ? static_cast<int32_t>(v.w) : 0);
    }
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    if (lane == 0u) {
      smem_out[d] = static_cast<float>(s);
    }
  }
  __syncthreads();

  V_sum[(static_cast<uint64_t>(bh) * num_k_blk + k_blk) * 128u + threadIdx.x] =
      smem_out[threadIdx.x];
}

// ============================================================================
// Kernel 2: 3D Spatio-Temporal Mandatory Mask + Exact Radix Top-K + Tail Probs
// ============================================================================

__device__ __forceinline__ uint32_t float_to_ordered(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(u >> 31)) | 0x80000000u;
  return u ^ mask;
}

__device__ __forceinline__ bool is_mandatory_k_block(
    uint32_t q_blk,
    uint32_t k_blk,
    uint32_t qo_len,
    uint32_t kv_len,
    uint32_t frame_tokens,
    uint32_t img_offset,
    uint32_t sink_k_end_blk,
    uint32_t temporal_radius) {
  // Always keep sink blocks (Frame 0 ref tokens + optional ref_conv prefix).
  if (k_blk < sink_k_end_blk) {
    return true;
  }
  // Always keep self block (diagonal).
  if (k_blk == q_blk) {
    return true;
  }
  if (frame_tokens > 0u) {
    const uint32_t q_start = q_blk * 128u;
    const uint32_t q_end = min(q_start + 127u, qo_len - 1u);
    const uint32_t k_start = k_blk * 128u;
    const uint32_t k_end = min(k_start + 127u, kv_len - 1u);

    const uint32_t tq_lo = (q_start >= img_offset) ? ((q_start - img_offset) / frame_tokens) : 0u;
    const uint32_t tq_hi = (q_end >= img_offset) ? ((q_end - img_offset) / frame_tokens) : 0u;
    const uint32_t tk_lo = (k_start >= img_offset) ? ((k_start - img_offset) / frame_tokens) : 0u;
    const uint32_t tk_hi = (k_end >= img_offset) ? ((k_end - img_offset) / frame_tokens) : 0u;

    if (tk_hi + temporal_radius >= tq_lo && tk_lo <= tq_hi + temporal_radius) {
      return true;
    }
  } else {
    // 1D fallback: local diagonal band +- temporal_radius blocks.
    const uint32_t diff = (q_blk > k_blk) ? (q_blk - k_blk) : (k_blk - q_blk);
    if (diff <= temporal_radius) {
      return true;
    }
  }
  return false;
}

__global__ void route_blocks_and_tail_kernel(
    const float *__restrict__ Scores,   // [B, H, num_q_blk, num_k_blk] in log2 domain
    uint16_t *__restrict__ ActiveIdx,   // [B, H, num_q_blk, num_k_blk]
    int32_t *__restrict__ ActiveCount,  // [B, H, num_q_blk]
    float *__restrict__ P_tail,         // [B, H, num_q_blk, num_k_blk] (nullable)
    float *__restrict__ TailM,          // [B, H, num_q_blk] (nullable)
    float *__restrict__ TailD,          // [B, H, num_q_blk] (nullable)
    uint32_t num_q_blk,
    uint32_t num_k_blk,
    uint32_t qo_len,
    uint32_t kv_len,
    uint32_t frame_tokens,
    uint32_t img_offset,
    uint32_t sink_k_end_blk,
    uint32_t temporal_radius,
    uint32_t target_k,
    int use_tail) {
  const uint32_t q_blk = blockIdx.x;
  const uint32_t head_id = blockIdx.y;
  const uint32_t batch_id = blockIdx.z;
  const uint32_t num_heads = gridDim.y;
  const uint64_t row_id = (static_cast<uint64_t>(batch_id) * num_heads + head_id) * num_q_blk + q_blk;
  const uint32_t tid = threadIdx.x; // 0..255

  uint16_t *out_idx = ActiveIdx + row_id * num_k_blk;
  float *out_p = (use_tail && P_tail) ? (P_tail + row_id * num_k_blk) : nullptr;

  // Fast exact dense path when target_k >= num_k_blk.
  if (target_k >= num_k_blk) {
    for (uint32_t k = tid; k < num_k_blk; k += 256u) {
      out_idx[k] = static_cast<uint16_t>(k);
      if (out_p) out_p[k] = 0.0f;
    }
    if (tid == 0u) {
      ActiveCount[row_id] = static_cast<int32_t>(num_k_blk);
      if (TailM) TailM[row_id] = -1.0e30f;
      if (TailD) TailD[row_id] = 0.0f;
    }
    return;
  }

  const float *row_scores = Scores + row_id * num_k_blk;

  __shared__ uint32_t smem_hist[256];
  __shared__ uint32_t smem_scalar[8]; // 0: n_mand, 1: prefix, 2: rem, 3: thresh_u, 4: tie_budget, 5: active_cnt
  __shared__ float smem_f[256];

  if (tid < 8u) smem_scalar[tid] = 0u;
  __syncthreads();

  // 1. Count mandatory blocks.
  uint32_t local_mand = 0u;
  for (uint32_t k = tid; k < num_k_blk; k += 256u) {
    if (is_mandatory_k_block(q_blk, k, qo_len, kv_len, frame_tokens, img_offset,
                             sink_k_end_blk, temporal_radius)) {
      local_mand++;
    }
  }
  smem_hist[tid] = local_mand;
  __syncthreads();
  for (uint32_t s = 128u; s > 0u; s >>= 1) {
    if (tid < s) smem_hist[tid] += smem_hist[tid + s];
    __syncthreads();
  }
  const uint32_t n_mand = smem_hist[0];
  const uint32_t extra_k = (target_k > n_mand) ? (target_k - n_mand) : 0u;

  // 2. Exact 4-pass 8-bit MSB radix select for the extra_k-th largest non-mandatory score.
  uint32_t thresh_u = 0xffffffffu;
  uint32_t tie_budget = 0u;

  if (extra_k > 0u) {
    if (tid == 0u) {
      smem_scalar[1] = 0u;      // prefix
      smem_scalar[2] = extra_k; // remaining k (1-indexed)
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
      const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
      const uint32_t prefix = smem_scalar[1];
      const uint32_t mask_hi = (pass == 0) ? 0u : (~0u << (shift + 8u));

      smem_hist[tid] = 0u;
      __syncthreads();

      for (uint32_t k = tid; k < num_k_blk; k += 256u) {
        if (!is_mandatory_k_block(q_blk, k, qo_len, kv_len, frame_tokens, img_offset,
                                  sink_k_end_blk, temporal_radius)) {
          const uint32_t u = float_to_ordered(row_scores[k]);
          if ((u & mask_hi) == prefix) {
            const uint32_t bucket = (u >> shift) & 255u;
            atomicAdd(&smem_hist[bucket], 1u);
          }
        }
      }
      __syncthreads();

      // Parallel suffix sum from bucket 255 down to 0 via reversed array in smem_f (reused as uint32).
      // Simple single-thread scan of 256 buckets is ~256 iterations (~1 us) and 100% exact.
      if (tid == 0u) {
        uint32_t rem = smem_scalar[2];
        uint32_t chosen_bucket = 0u;
        for (int b = 255; b >= 0; --b) {
          uint32_t cnt = smem_hist[b];
          if (cnt >= rem) {
            chosen_bucket = static_cast<uint32_t>(b);
            break;
          }
          rem -= cnt;
        }
        smem_scalar[1] = prefix | (chosen_bucket << shift);
        smem_scalar[2] = rem;
      }
      __syncthreads();
    }
    thresh_u = smem_scalar[1];
    tie_budget = smem_scalar[2]; // how many elements with u == thresh_u to keep
  }

  // 3. Determine final selection bitmap, write sorted active_idx, and find tail_m.
  // Support arbitrary num_k_blk in chunks of 256 using warp/block prefix sum for sorted compaction.
  if (tid == 0u) {
    smem_scalar[4] = tie_budget;
    smem_scalar[5] = 0u;
  }
  __syncthreads();

  float local_tail_max = -1.0e30f;
  const uint32_t num_chunks = div_ceil_u32(num_k_blk, 256u);

  for (uint32_t c = 0u; c < num_chunks; ++c) {
    const uint32_t k = c * 256u + tid;
    bool selected = false;
    bool valid = (k < num_k_blk);
    float sc = -1.0e30f;
    if (valid) {
      sc = row_scores[k];
      if (is_mandatory_k_block(q_blk, k, qo_len, kv_len, frame_tokens, img_offset,
                               sink_k_end_blk, temporal_radius)) {
        selected = true;
      } else if (extra_k > 0u) {
        const uint32_t u = float_to_ordered(sc);
        if (u > thresh_u) {
          selected = true;
        } else if (u == thresh_u) {
          // Deterministic tie-breaking: reserve slot via atomicSub-like CAS or simple atomic.
          // First compute prefix sum of ties in this chunk so lower k indices win deterministically!
          // (Handled below cleanly.)
        }
      }
    }

    // Handle deterministic tie-breaking for (u == thresh_u) within chunk.
    uint32_t is_tie = (valid && !selected && extra_k > 0u &&
                       float_to_ordered(sc) == thresh_u) ? 1u : 0u;
    smem_hist[tid] = is_tie;
    __syncthreads();
    // Inclusive scan of is_tie (Hillis-Steele over 256 threads).
    for (uint32_t off = 1u; off < 256u; off <<= 1) {
      uint32_t val = (tid >= off) ? smem_hist[tid - off] : 0u;
      __syncthreads();
      smem_hist[tid] += val;
      __syncthreads();
    }
    const uint32_t tie_rank = smem_hist[tid];
    const uint32_t chunk_ties = smem_hist[255];
    const uint32_t cur_budget = smem_scalar[4];
    if (is_tie && tie_rank <= cur_budget) {
      selected = true;
    }
    __syncthreads();
    if (tid == 0u) {
      smem_scalar[4] = (cur_budget > chunk_ties) ? (cur_budget - chunk_ties) : 0u;
    }

    if (valid && !selected) {
      local_tail_max = fmaxf(local_tail_max, sc);
    }

    // Prefix sum of `selected` within this 256-wide chunk -> strictly ascending active_idx!
    smem_hist[tid] = selected ? 1u : 0u;
    __syncthreads();
    for (uint32_t off = 1u; off < 256u; off <<= 1) {
      uint32_t val = (tid >= off) ? smem_hist[tid - off] : 0u;
      __syncthreads();
      smem_hist[tid] += val;
      __syncthreads();
    }
    const uint32_t write_base = smem_scalar[5];
    if (selected) {
      out_idx[write_base + smem_hist[tid] - 1u] = static_cast<uint16_t>(k);
    }
    // Temporarily store selected flag into out_p (as -1.0f marker if selected, score if unselected)
    // when use_tail is enabled so pass 4 doesn't need to recompute tie-breaking!
    if (out_p && valid) {
      out_p[k] = selected ? -1.0e30f : sc;
    }
    __syncthreads();
    if (tid == 0u) {
      smem_scalar[5] = write_base + smem_hist[255];
    }
    __syncthreads();
  }

  if (tid == 0u) {
    ActiveCount[row_id] = static_cast<int32_t>(smem_scalar[5]);
  }

  // 4. Compute pooled tail max, weights P_tail, and denominator TailD.
  if (!use_tail) {
    if (tid == 0u) {
      if (TailM) TailM[row_id] = -1.0e30f;
      if (TailD) TailD[row_id] = 0.0f;
    }
    return;
  }

  smem_f[tid] = local_tail_max;
  __syncthreads();
  for (uint32_t s = 128u; s > 0u; s >>= 1) {
    if (tid < s) smem_f[tid] = fmaxf(smem_f[tid], smem_f[tid + s]);
    __syncthreads();
  }
  const float tail_m = smem_f[0];

  float local_tail_d = 0.0f;
  const bool has_unselected = (smem_scalar[5] < num_k_blk) && (tail_m > -1.0e29f);
  for (uint32_t k = tid; k < num_k_blk; k += 256u) {
    if (has_unselected) {
      const float sc = out_p[k];
      if (sc > -1.0e29f) {
        const float w = ptx_exp2(sc - tail_m);
        out_p[k] = w;
        const uint32_t blk_len = (k + 1u == num_k_blk) ? (kv_len - k * 128u) : 128u;
        local_tail_d = fmaf(static_cast<float>(blk_len), w, local_tail_d);
      } else {
        out_p[k] = 0.0f;
      }
    } else {
      out_p[k] = 0.0f;
    }
  }

  smem_f[tid] = local_tail_d;
  __syncthreads();
  for (uint32_t s = 128u; s > 0u; s >>= 1) {
    if (tid < s) smem_f[tid] += smem_f[tid + s];
    __syncthreads();
  }
  if (tid == 0u) {
    TailM[row_id] = has_unselected ? tail_m : -1.0e30f;
    TailD[row_id] = has_unselected ? smem_f[0] : 0.0f;
  }
}

// ============================================================================
// Kernel 3: SM89 Block-Sparse INT8 QK + Unsigned INT8 P * Signed INT8 V Kernel
// ============================================================================

__device__ __forceinline__ void load_k_tile_smem(
    const int8_t *lane_ptr,
    uint32_t smem_offset,
    uint32_t stride_seq_k,
    const Smem128B<8> &smem_K,
    bool check_oob,
    uint32_t base_idx,
    uint32_t kv_len) {
  // CTA_K=128, num_warps=8 -> 16 rows per warp; 8 lanes per 128B row -> 4 rows per iter -> 4 col iters.
  if (!check_oob) {
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      smem_K.load_128b_async(smem_offset, lane_ptr);
      smem_offset = Smem128B<8>::advance_row<4>(smem_offset);
      lane_ptr += 4u * stride_seq_k;
    }
  } else {
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      smem_K.load_128b_async_pred(smem_offset, lane_ptr, base_idx < kv_len);
      smem_offset = Smem128B<8>::advance_row<4>(smem_offset);
      lane_ptr += 4u * stride_seq_k;
      base_idx += 4u;
    }
  }
  cp_async_commit();
}

__device__ __forceinline__ void load_v_tile_smem(
    const int8_t *lane_ptr,
    uint32_t smem_offset,
    uint32_t stride_d_v,
    const Smem128B<8> &smem_V) {
  // HEAD_DIM=128 rows x CTA_K=128 bytes; 8 warps -> 16 rows/warp -> 4 iters of 4 rows.
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    smem_V.load_128b_async(smem_offset, lane_ptr);
    smem_offset = Smem128B<8>::advance_row<4>(smem_offset);
    lane_ptr += 4u * stride_d_v;
  }
  cp_async_commit();
}

__device__ __forceinline__ void compute_int_qk_cached(
    const Smem128B<8> &smem_K,
    int32_t RS[1][8][8],
    const uint32_t RQ[1][4][4],
    uint32_t offset_K) {
  uint32_t RK[4];
  // iter 0 (kInit)
#pragma unroll
  for (uint32_t fk = 0; fk < 8; ++fk) {
    ldmatrix_m8n8x4(RK, smem_K.base + offset_K);
    offset_K = Smem128B<8>::advance_row<16>(offset_K);
    mma_m16n16k32_s8s8s32<true>(RS[0][fk], RQ[0][0], RK);
  }
  offset_K = Smem128B<8>::advance_col2(offset_K - (8u * 16u * 8u), 0u);

  // iter 1..3 (kInplaceUpdate)
#pragma unroll
  for (uint32_t inner = 1; inner < 4; ++inner) {
#pragma unroll
    for (uint32_t fk = 0; fk < 8; ++fk) {
      ldmatrix_m8n8x4(RK, smem_K.base + offset_K);
      offset_K = Smem128B<8>::advance_row<16>(offset_K);
      mma_m16n16k32_s8s8s32<false>(RS[0][fk], RQ[0][inner], RK);
    }
    offset_K = Smem128B<8>::advance_col2(offset_K - (8u * 16u * 8u), inner);
  }
}

struct PackedU8RowSum {
  uint32_t probabilities;
  float denominator;
};

__device__ __forceinline__ PackedU8RowSum pack_scaled_exp2_u8x4(
    int32_t a, int32_t b, int32_t c, int32_t d, float scale, float neg_m) {
  const float pa = ptx_exp2(fmaf(i2f_exact(a), scale, neg_m));
  const float pb = ptx_exp2(fmaf(i2f_exact(b), scale, neg_m));
  const float pc = ptx_exp2(fmaf(i2f_exact(c), scale, neg_m));
  const float pd = ptx_exp2(fmaf(i2f_exact(d), scale, neg_m));
  const uint32_t packed = pack_u8x4(pa, pb, pc, pd);
  const uint32_t den = __dp4a(packed, 0x01010101u, 0u);
  return {packed, i2f_exact(static_cast<int32_t>(den))};
}

__device__ __forceinline__ PackedU8RowSum pack_f32_exp2_u8x4(
    float a, float b, float c, float d, float neg_m) {
  const float pa = ptx_exp2(a + neg_m);
  const float pb = ptx_exp2(b + neg_m);
  const float pc = ptx_exp2(c + neg_m);
  const float pd = ptx_exp2(d + neg_m);
  const uint32_t packed = pack_u8x4(pa, pb, pc, pd);
  const uint32_t den = __dp4a(packed, 0x01010101u, 0u);
  return {packed, i2f_exact(static_cast<int32_t>(den))};
}

__device__ __forceinline__ void update_mdo_i32_u8(
    int32_t RS[1][8][8],
    float RO[1][8][8],
    float m[1][2],
    float d[1][2],
    float sm_scale,
    uint32_t RS_u8[1][4][4]) {
#pragma unroll
  for (uint32_t k = 0; k < 2; ++k) {
    const float m_prev = m[0][k];
    int32_t m_temp_i32 = INT_MIN;
#pragma unroll
    for (uint32_t fk = 0; fk < 8; ++fk) {
      const int32_t m_local = max(
          max(RS[0][fk][k * 2], RS[0][fk][k * 2 + 1]),
          max(RS[0][fk][k * 2 + 4], RS[0][fk][k * 2 + 5]));
      m_temp_i32 = max(m_temp_i32, m_local);
    }

    float m_temp = fmaf(__int2float_rz(m_temp_i32), sm_scale, -S_U8_OFFSET);
    m_temp = fmaxf(m_temp, __shfl_xor_sync(0xffffffffu, m_temp, 0x1));
    m_temp = fmaxf(m_temp, __shfl_xor_sync(0xffffffffu, m_temp, 0x2));
    const float tile_m = m_temp;
    m[0][k] = fmaxf(m_prev, tile_m);

    const float smaller_scale = ptx_exp2(-fabsf(m_prev - tile_m));
    const float o_scale = (m_prev < tile_m) ? smaller_scale : 1.0f;
    const float tile_scale = (tile_m < m_prev) ? smaller_scale : 1.0f;
    d[0][k] *= o_scale;

#pragma unroll
    for (uint32_t fv = 0; fv < 8; ++fv) {
      RO[0][fv][k * 2 + 0] *= o_scale;
      RO[0][fv][k * 2 + 1] *= o_scale;
      RO[0][fv][k * 2 + 4] *= o_scale;
      RO[0][fv][k * 2 + 5] *= o_scale;
    }

    const float neg_m = -tile_m;
#pragma unroll
    for (uint32_t fk = 0; fk < 4; ++fk) {
      const PackedU8RowSum p0 = pack_scaled_exp2_u8x4(
          RS[0][fk * 2][k * 2], RS[0][fk * 2][k * 2 + 1],
          RS[0][fk * 2][k * 2 + 4], RS[0][fk * 2][k * 2 + 5],
          sm_scale, neg_m);
      const PackedU8RowSum p1 = pack_scaled_exp2_u8x4(
          RS[0][fk * 2 + 1][k * 2], RS[0][fk * 2 + 1][k * 2 + 1],
          RS[0][fk * 2 + 1][k * 2 + 4], RS[0][fk * 2 + 1][k * 2 + 5],
          sm_scale, neg_m);
      RS_u8[0][fk][k] = p0.probabilities;
      RS_u8[0][fk][k + 2] = p1.probabilities;
      d[0][k] = fmaf(p0.denominator, tile_scale, d[0][k]);
      d[0][k] = fmaf(p1.denominator, tile_scale, d[0][k]);
    }
    RS[0][0][k] = __float_as_int(tile_scale);
  }
}

__device__ __forceinline__ void update_mdo_oob_f32_u8(
    int32_t RS[1][8][8],
    float RO[1][8][8],
    float m[1][2],
    float d[1][2],
    float sm_scale,
    uint32_t K_idx_lane_base,
    uint32_t kv_len,
    uint32_t RS_u8[1][4][4]) {
  // Reuse RS register storage in-place for FP32 scores (same pattern as comfy_kitchen).
  auto &scores = reinterpret_cast<float(&)[8][8]>(RS[0]);
#pragma unroll
  for (uint32_t fk = 0; fk < 8; ++fk) {
#pragma unroll
    for (uint32_t elem = 0; elem < 8; ++elem) {
      const uint32_t kv_idx = K_idx_lane_base + fk * 16u + 8u * (elem / 4u) + (elem & 1u);
      const float val = i2f_exact(RS[0][fk][elem]) * sm_scale;
      scores[fk][elem] = (kv_idx >= kv_len) ? -50000.0f : val;
    }
  }

#pragma unroll
  for (uint32_t k = 0; k < 2; ++k) {
    const float m_prev = m[0][k];
    float m_temp = -50000.0f;
#pragma unroll
    for (uint32_t fk = 0; fk < 8; ++fk) {
      const float m_local = fmaxf(
          fmaxf(scores[fk][k * 2], scores[fk][k * 2 + 1]),
          fmaxf(scores[fk][k * 2 + 4], scores[fk][k * 2 + 5]));
      m_temp = fmaxf(m_temp, m_local);
    }

    m_temp -= S_U8_OFFSET;
    m_temp = fmaxf(m_temp, __shfl_xor_sync(0xffffffffu, m_temp, 0x1));
    m_temp = fmaxf(m_temp, __shfl_xor_sync(0xffffffffu, m_temp, 0x2));
    const float tile_m = m_temp;
    m[0][k] = fmaxf(m_prev, tile_m);

    const float smaller_scale = ptx_exp2(-fabsf(m_prev - tile_m));
    const float o_scale = (m_prev < tile_m) ? smaller_scale : 1.0f;
    const float tile_scale = (tile_m < m_prev) ? smaller_scale : 1.0f;
    d[0][k] *= o_scale;

#pragma unroll
    for (uint32_t fv = 0; fv < 8; ++fv) {
      RO[0][fv][k * 2 + 0] *= o_scale;
      RO[0][fv][k * 2 + 1] *= o_scale;
      RO[0][fv][k * 2 + 4] *= o_scale;
      RO[0][fv][k * 2 + 5] *= o_scale;
    }

    const float neg_m = -tile_m;
#pragma unroll
    for (uint32_t fk = 0; fk < 4; ++fk) {
      const PackedU8RowSum p0 = pack_f32_exp2_u8x4(
          scores[fk * 2][k * 2], scores[fk * 2][k * 2 + 1],
          scores[fk * 2][k * 2 + 4], scores[fk * 2][k * 2 + 5], neg_m);
      const PackedU8RowSum p1 = pack_f32_exp2_u8x4(
          scores[fk * 2 + 1][k * 2], scores[fk * 2 + 1][k * 2 + 1],
          scores[fk * 2 + 1][k * 2 + 4], scores[fk * 2 + 1][k * 2 + 5], neg_m);
      RS_u8[0][fk][k] = p0.probabilities;
      RS_u8[0][fk][k + 2] = p1.probabilities;
      d[0][k] = fmaf(p0.denominator, tile_scale, d[0][k]);
      d[0][k] = fmaf(p1.denominator, tile_scale, d[0][k]);
    }
    RS[0][0][k] = __float_as_int(tile_scale);
  }
}

__device__ __forceinline__ void compute_int8_sv_pipelined_n8(
    const Smem128B<8> &smem_V,
    const int32_t RS_scale[1][8][8],
    const uint32_t RS_u8[1][4][4],
    float RO[1][8][8]) {
  const uint32_t lane = get_lane_id();
  auto multiply = [&](uint32_t frag, int32_t partial[4]) {
    uint32_t RV[4][2];
#pragma unroll
    for (uint32_t fk = 0; fk < 4; ++fk) {
      const uint32_t off = Smem128B<8>::permuted_offset(
          (lane & 7u) + frag * 8u, ((lane >> 3) & 1u) + fk * 2u);
      ldmatrix_m8n8x2(RV[fk], smem_V.base + off);
      if (fk == 0) {
        mma_m16n8k32_u8s8s32<true>(partial, RS_u8[0][fk], RV[fk]);
      } else {
        mma_m16n8k32_u8s8s32<false>(partial, RS_u8[0][fk], RV[fk]);
      }
    }
  };
  auto accumulate = [&](uint32_t frag, const int32_t partial[4]) {
#pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
      float &output = RO[0][frag >> 1][(frag & 1u) * 4u + k];
      output = fmaf(i2f_exact(partial[k]),
                    __int_as_float(RS_scale[0][0][k >> 1]), output);
    }
  };

  int32_t partial[2][4];
  multiply(0u, partial[0]);
#pragma unroll
  for (uint32_t frag = 1u; frag < 16u; ++frag) {
    multiply(frag, partial[frag & 1u]);
    accumulate(frag - 1u, partial[(frag - 1u) & 1u]);
  }
  accumulate(15u, partial[1]);
}

template <typename DTypeOut>
__global__ void __launch_bounds__(256, 1) wan_sparse_qk_int8_sv_i8_kernel(
    const int8_t *__restrict__ Q,
    const int8_t *__restrict__ K,
    const int8_t *__restrict__ V,
    DTypeOut *__restrict__ O,
    const float *__restrict__ Q_scale,
    const float *__restrict__ K_scale,
    const float *__restrict__ V_scale,
    const uint16_t *__restrict__ ActiveIdx,
    const int32_t *__restrict__ ActiveCount,
    const float *__restrict__ TailO,
    const float *__restrict__ TailM,
    const float *__restrict__ TailD,
    uint32_t qo_len,
    uint32_t kv_len,
    uint32_t num_kv_groups,
    uint32_t num_k_blk,
    uint32_t active_stride,
    uint32_t padded_k,
    float sm_scale) {
  extern __shared__ int8_t smem[];

  const uint32_t lane_id = get_lane_id();
  const uint32_t warp_id = get_warp_id(); // 0..7
  const uint32_t bx = blockIdx.x;
  const uint32_t head_id = blockIdx.y;
  const uint32_t batch_id = blockIdx.z;
  const uint32_t num_qo_heads = gridDim.y;
  const uint32_t num_kv_heads = num_qo_heads / num_kv_groups;
  const uint32_t kv_head_id = head_id / num_kv_groups;
  const uint32_t num_q_blk = gridDim.x;

  const uint64_t bh_q = static_cast<uint64_t>(batch_id) * num_qo_heads + head_id;
  const uint64_t bh_kv = static_cast<uint64_t>(batch_id) * num_kv_heads + kv_head_id;
  const uint64_t q_row_id = bh_q * num_q_blk + bx;

  const uint16_t *row_idx_ptr = ActiveIdx + q_row_id * active_stride;
  const uint32_t n_active = static_cast<uint32_t>(ActiveCount[q_row_id]);

  sm_scale *= LOG2E;

  // Register state
  int32_t RS[1][8][8];
  float RO[1][8][8];
  float m[1][2];
  float d[1][2];

#pragma unroll
  for (uint32_t fv = 0; fv < 8; ++fv) {
#pragma unroll
    for (uint32_t k = 0; k < 8; ++k) {
      RO[0][fv][k] = 0.0f;
    }
  }
  m[0][0] = -50000.0f;
  m[0][1] = -50000.0f;
  d[0][0] = 1.0f;
  d[0][1] = 1.0f;

  // Cache Q in registers directly via __ldg (Ada sm_89 cached-Q pipeline).
  uint32_t RQ_cached[1][4][4];
  {
    const int8_t *q_head_ptr = Q + bh_q * qo_len * 128u;
    const uint32_t row = bx * 128u + warp_id * 16u + (lane_id >> 2);
#pragma unroll
    for (uint32_t inner = 0; inner < 4; ++inner) {
      const uint32_t col = inner * 32u + (lane_id & 3u) * 4u;
      RQ_cached[0][inner][0] =
          (row < qo_len) ? __ldg(reinterpret_cast<const uint32_t *>(q_head_ptr + static_cast<uint64_t>(row) * 128u + col)) : 0u;
      RQ_cached[0][inner][1] =
          (row + 8u < qo_len) ? __ldg(reinterpret_cast<const uint32_t *>(q_head_ptr + static_cast<uint64_t>(row + 8u) * 128u + col)) : 0u;
      RQ_cached[0][inner][2] =
          (row < qo_len) ? __ldg(reinterpret_cast<const uint32_t *>(q_head_ptr + static_cast<uint64_t>(row) * 128u + col + 16u)) : 0u;
      RQ_cached[0][inner][3] =
          (row + 8u < qo_len) ? __ldg(reinterpret_cast<const uint32_t *>(q_head_ptr + static_cast<uint64_t>(row + 8u) * 128u + col + 16u)) : 0u;
    }
  }

  // Q scale: 32 scales per 128-row Q block -> (warp_id / 2) * 8 + lane_id / 4.
  const uint64_t q_scale_idx = (bh_q * num_q_blk + bx) * 32u + (warp_id >> 1) * 8u + (lane_id >> 2);
  const float qkv_sm_scale = sm_scale * Q_scale[q_scale_idx];

  // K scale base: 4 scales per 128-row K block -> tile * 4 + (lane_id % 4).
  const float *k_scale_base = K_scale + bh_kv * num_k_blk * 4u + (lane_id & 3u);

  // Shared memory layout: 2 x 16KB K buffers + 1 x 16KB V buffer = 48KB total.
  Smem128B<8> smem_K(smem);
  Smem128B<8> smem_V(smem + 2u * 128u * 128u);

  const int8_t *K_lane_base_ptr =
      K + bh_kv * kv_len * 128u +
      static_cast<uint64_t>(warp_id * 16u + (lane_id >> 3)) * 128u +
      (lane_id & 7u) * 16u;
  const int8_t *V_lane_base_ptr =
      V + bh_kv * 128u * padded_k +
      static_cast<uint64_t>(warp_id * 16u + (lane_id >> 3)) * padded_k +
      (lane_id & 7u) * 16u;

  const uint32_t K_smem_offset_load =
      Smem128B<8>::permuted_offset(warp_id * 16u + (lane_id >> 3), lane_id & 7u);
  const uint32_t V_smem_offset_load = K_smem_offset_load;
  const uint32_t K_smem_offset_mma =
      Smem128B<8>::permuted_offset((lane_id & 7u) + ((lane_id >> 4) << 3), (lane_id >> 3) & 1u);
  const uint32_t K_load_idx_lane_base = warp_id * 16u + (lane_id >> 3);
  const uint32_t K_idx_lane_base_0 = 2u * (lane_id & 3u);

  const uint32_t last_k_tile = num_k_blk - 1u;
  const bool has_ragged_tail = (kv_len & 127u) != 0u;

  if (n_active > 0u) {
    uint32_t cur_tile = static_cast<uint32_t>(row_idx_ptr[0]);
    const bool first_oob = (cur_tile == last_k_tile) && has_ragged_tail;

    load_k_tile_smem(
        K_lane_base_ptr + static_cast<uint64_t>(cur_tile) * 128u * 128u,
        K_smem_offset_load, 128u, smem_K, first_oob,
        K_load_idx_lane_base + cur_tile * 128u, kv_len);
    load_v_tile_smem(
        V_lane_base_ptr + static_cast<uint64_t>(cur_tile) * 128u,
        V_smem_offset_load, padded_k, smem_V);

    float sm_scale_cur = qkv_sm_scale * k_scale_base[cur_tile * 4u];

    // Hot loop over all active tiles before the last active tile.
    // Because active_idx is strictly ascending, cur_tile < last_k_tile is guaranteed here!
    for (uint32_t idx = 0u; idx + 1u < n_active; ++idx) {
      cp_async_wait<0>();
      __syncthreads();

      const uint32_t next_tile = static_cast<uint32_t>(row_idx_ptr[idx + 1u]);
      const uint32_t next_slot = (idx + 1u) & 1u;
      Smem128B<8> next_K(smem + next_slot * (128u * 128u));
      const bool next_oob = (idx + 2u == n_active) && (next_tile == last_k_tile) && has_ragged_tail;
      load_k_tile_smem(
          K_lane_base_ptr + static_cast<uint64_t>(next_tile) * 128u * 128u,
          K_smem_offset_load, 128u, next_K, next_oob,
          K_load_idx_lane_base + next_tile * 128u, kv_len);

      compute_int_qk_cached(smem_K, RS, RQ_cached, K_smem_offset_mma);

      uint32_t RS_u8[1][4][4];
      update_mdo_i32_u8(RS, RO, m, d, sm_scale_cur, RS_u8);
      compute_int8_sv_pipelined_n8(smem_V, RS, RS_u8, RO);

      __syncthreads();
      cur_tile = next_tile;
      smem_K.set_base(smem + next_slot * (128u * 128u));
      sm_scale_cur = qkv_sm_scale * k_scale_base[cur_tile * 4u];
      load_v_tile_smem(
          V_lane_base_ptr + static_cast<uint64_t>(cur_tile) * 128u,
          V_smem_offset_load, padded_k, smem_V);
    }

    // Final active tile (the only iteration that can touch a ragged last KV tile).
    {
      cp_async_wait<0>();
      __syncthreads();

      compute_int_qk_cached(smem_K, RS, RQ_cached, K_smem_offset_mma);

      uint32_t RS_u8[1][4][4];
      if ((cur_tile == last_k_tile) && has_ragged_tail) {
        update_mdo_oob_f32_u8(RS, RO, m, d, sm_scale_cur,
                              K_idx_lane_base_0 + cur_tile * 128u, kv_len, RS_u8);
      } else {
        update_mdo_i32_u8(RS, RO, m, d, sm_scale_cur, RS_u8);
      }
      compute_int8_sv_pipelined_n8(smem_V, RS, RS_u8, RO);
      __syncthreads();
    }
  }

  // Reduce softmax denominator d across the 4 lanes owning each query row.
#pragma unroll
  for (uint32_t k = 0; k < 2; ++k) {
    d[0][k] += __shfl_xor_sync(0xffffffffu, d[0][k], 0x1);
    d[0][k] += __shfl_xor_sync(0xffffffffu, d[0][k], 0x2);
  }

  // Optional fused pooled-tail merge (unscaled v_int8 units, exact shifted-log2 alignment).
  if (TailO != nullptr && TailM != nullptr && TailD != nullptr) {
    const float tail_d = TailD[q_row_id];
    if (tail_d > 0.0f) {
      const float tail_m = TailM[q_row_id];
      float alpha_ex[2];
      float alpha_tail[2];
#pragma unroll
      for (uint32_t r = 0; r < 2; ++r) {
        const float m_ex = m[0][r];
        const float m_new = fmaxf(m_ex, tail_m);
        const float ae = ptx_exp2(m_ex - m_new);
        const float at = ptx_exp2(tail_m - m_new);
        alpha_ex[r] = ae;
        alpha_tail[r] = at;
        d[0][r] = fmaf(ae, d[0][r], at * tail_d);
      }
      const float *tail_o_ptr = TailO + q_row_id * 128u + (lane_id & 3u) * 2u;
#pragma unroll
      for (uint32_t fv = 0; fv < 8; ++fv) {
        float to_val[4];
        reinterpret_cast<float2 *>(to_val)[0] =
            *reinterpret_cast<const float2 *>(tail_o_ptr + fv * 16u);
        reinterpret_cast<float2 *>(to_val)[1] =
            *reinterpret_cast<const float2 *>(tail_o_ptr + fv * 16u + 8u);
#pragma unroll
        for (uint32_t k = 0; k < 8; ++k) {
          const uint32_t r = (k & 3u) >> 1;
          const float tv = to_val[(k >> 2) * 2u + (k & 1u)];
          RO[0][fv][k] = fmaf(alpha_ex[r], RO[0][fv][k], alpha_tail[r] * tv);
        }
      }
    }
  }

  // Normalize by denominator and apply per-channel V_scale.
  const float d_rcp0 = ptx_rcp(d[0][0]);
  const float d_rcp1 = ptx_rcp(d[0][1]);
  const float *v_scale_ptr = V_scale + bh_kv * 128u + (lane_id & 3u) * 2u;

#pragma unroll
  for (uint32_t fv = 0; fv < 8; ++fv) {
    float vs[4];
    reinterpret_cast<float2 *>(vs)[0] =
        *reinterpret_cast<const float2 *>(v_scale_ptr + fv * 16u);
    reinterpret_cast<float2 *>(vs)[1] =
        *reinterpret_cast<const float2 *>(v_scale_ptr + fv * 16u + 8u);
    RO[0][fv][0] *= d_rcp0 * vs[0];
    RO[0][fv][1] *= d_rcp0 * vs[1];
    RO[0][fv][2] *= d_rcp1 * vs[0];
    RO[0][fv][3] *= d_rcp1 * vs[1];
    RO[0][fv][4] *= d_rcp0 * vs[2];
    RO[0][fv][5] *= d_rcp0 * vs[3];
    RO[0][fv][6] *= d_rcp1 * vs[2];
    RO[0][fv][7] *= d_rcp1 * vs[3];
  }

  // Epilogue: write RO into smem_O (reusing smem[0..32KB]), then 128b coalesced global store.
  Smem128B<16> smem_O(smem);
  const uint32_t smem_O_row_base = warp_id * 16u + (lane_id >> 2);
#pragma unroll
  for (uint32_t fv = 0; fv < 8; ++fv) {
    uint32_t RO_f16[4];
#pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
      if constexpr (std::is_same<DTypeOut, half>::value) {
        reinterpret_cast<half2 *>(RO_f16)[k] =
            __float22half2_rn(reinterpret_cast<float2 *>(RO[0][fv])[k]);
      } else {
        reinterpret_cast<nv_bfloat162 *>(RO_f16)[k] =
            __float22bfloat162_rn(reinterpret_cast<float2 *>(RO[0][fv])[k]);
      }
    }
    uint32_t off0 = Smem128B<16>::permuted_offset(smem_O_row_base, fv * 2u);
    reinterpret_cast<uint32_t *>(smem_O.base + off0)[lane_id & 3u] = RO_f16[0];
    reinterpret_cast<uint32_t *>(smem_O.base + off0 + 8u * 16u)[lane_id & 3u] = RO_f16[1];

    uint32_t off1 = Smem128B<16>::permuted_offset(smem_O_row_base, fv * 2u + 1u);
    reinterpret_cast<uint32_t *>(smem_O.base + off1)[lane_id & 3u] = RO_f16[2];
    reinterpret_cast<uint32_t *>(smem_O.base + off1 + 8u * 16u)[lane_id & 3u] = RO_f16[3];
  }

  __syncwarp();

  // Store 16 rows x 128 elements (256B = 16 b128_t per row) per warp.
  // 8 lanes/row x 2 row-iters (= 16 b128_t) x 4 col-iters (4 rows/iter = 16 rows).
  DTypeOut *O_lane_ptr =
      O + bh_q * qo_len * 128u +
      static_cast<uint64_t>(bx * 128u + warp_id * 16u + (lane_id >> 3)) * 128u +
      (lane_id & 7u) * 8u;
  uint32_t offset_O =
      Smem128B<16>::permuted_offset(warp_id * 16u + (lane_id >> 3), lane_id & 7u);
  uint32_t o_row_idx = bx * 128u + warp_id * 16u + (lane_id >> 3);

#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    if (o_row_idx < qo_len) {
      smem_O.store_128b(offset_O, O_lane_ptr);
      smem_O.store_128b(offset_O + 8u, O_lane_ptr + 64u);
    }
    offset_O = Smem128B<16>::advance_row<4>(offset_O);
    O_lane_ptr += 4u * 128u;
    o_row_idx += 4u;
  }
}

static inline void set_err(char *err, int err_len, const char *msg) {
  if (err && err_len > 0) {
    std::snprintf(err, static_cast<size_t>(err_len), "%s", msg);
  }
}

static inline int check_cuda(cudaError_t st, const char *what, char *err, int err_len) {
  if (st == cudaSuccess) return 0;
  if (err && err_len > 0) {
    std::snprintf(err, static_cast<size_t>(err_len), "%s: %s", what, cudaGetErrorString(st));
  }
  return static_cast<int>(st);
}

} // namespace wan_sparse

// ============================================================================
// C ABI Exports
// ============================================================================

#ifdef _WIN32
#define WAN_EXPORT __declspec(dllexport)
#else
#define WAN_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

WAN_EXPORT int wan_sparse_pool_qkv_int8(
    const int8_t *q_int8,
    const float *q_scale,
    float *q_mean,
    const int8_t *k_int8,
    const float *k_scale,
    float *k_mean,
    const int8_t *v_int8,
    float *v_sum,
    int B,
    int H_q,
    int H_kv,
    int Nq,
    int Nk,
    int padded_k,
    int pool_v,
    void *stream_ptr,
    char *err,
    int err_len) {
  if (B <= 0 || H_q <= 0 || H_kv <= 0 || Nq <= 0 || Nk <= 0 || (H_q % H_kv) != 0) {
    wan_sparse::set_err(err, err_len, "wan_sparse_pool_qkv_int8: invalid dimensions");
    return -1;
  }
  const uint32_t num_q_blk = wan_sparse::div_ceil_u32(static_cast<uint32_t>(Nq), 128u);
  const uint32_t num_k_blk = wan_sparse::div_ceil_u32(static_cast<uint32_t>(Nk), 128u);
  if (static_cast<uint32_t>(padded_k) < num_k_blk * 128u) {
    wan_sparse::set_err(err, err_len, "wan_sparse_pool_qkv_int8: padded_k too small");
    return -2;
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

  wan_sparse::pool_q_int8_kernel<<<dim3(num_q_blk, H_q, B), 128, 0, stream>>>(
      q_int8, q_scale, q_mean, num_q_blk, static_cast<uint32_t>(Nq));
  int rc = wan_sparse::check_cuda(cudaGetLastError(), "pool_q_int8_kernel", err, err_len);
  if (rc != 0) return rc;

  wan_sparse::pool_k_int8_kernel<<<dim3(num_k_blk, H_kv, B), 128, 0, stream>>>(
      k_int8, k_scale, k_mean, num_k_blk, static_cast<uint32_t>(Nk));
  rc = wan_sparse::check_cuda(cudaGetLastError(), "pool_k_int8_kernel", err, err_len);
  if (rc != 0) return rc;

  if (pool_v && v_int8 && v_sum) {
    wan_sparse::pool_v_int8_kernel<<<dim3(num_k_blk, H_kv, B), 128, 0, stream>>>(
        v_int8, v_sum, num_k_blk, static_cast<uint32_t>(Nk), static_cast<uint32_t>(padded_k));
    rc = wan_sparse::check_cuda(cudaGetLastError(), "pool_v_int8_kernel", err, err_len);
    if (rc != 0) return rc;
  }
  return 0;
}

WAN_EXPORT int wan_sparse_route_blocks(
    const float *scores,
    uint16_t *active_idx,
    int32_t *active_count,
    float *p_tail,
    float *tail_m,
    float *tail_d,
    int B,
    int H_q,
    int Nq,
    int Nk,
    int frame_tokens,
    int img_offset,
    int sink_tokens,
    int temporal_radius,
    int target_k,
    int use_tail,
    void *stream_ptr,
    char *err,
    int err_len) {
  if (B <= 0 || H_q <= 0 || Nq <= 0 || Nk <= 0) {
    wan_sparse::set_err(err, err_len, "wan_sparse_route_blocks: invalid dimensions");
    return -1;
  }
  const uint32_t num_q_blk = wan_sparse::div_ceil_u32(static_cast<uint32_t>(Nq), 128u);
  const uint32_t num_k_blk = wan_sparse::div_ceil_u32(static_cast<uint32_t>(Nk), 128u);
  if (num_k_blk > 65535u) {
    wan_sparse::set_err(err, err_len, "wan_sparse_route_blocks: num_k_blk exceeds uint16_t");
    return -2;
  }
  const uint32_t sink_k_end_blk =
      (sink_tokens > 0) ? min(num_k_blk, wan_sparse::div_ceil_u32(static_cast<uint32_t>(sink_tokens), 128u)) : 0u;
  const uint32_t tk = static_cast<uint32_t>(max(1, min(target_k, static_cast<int>(num_k_blk))));
  const uint32_t tr = static_cast<uint32_t>(max(0, temporal_radius));
  const uint32_t ft = static_cast<uint32_t>(max(0, frame_tokens));
  const uint32_t io = static_cast<uint32_t>(max(0, img_offset));
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

  wan_sparse::route_blocks_and_tail_kernel<<<dim3(num_q_blk, H_q, B), 256, 0, stream>>>(
      scores, active_idx, active_count, p_tail, tail_m, tail_d,
      num_q_blk, num_k_blk, static_cast<uint32_t>(Nq), static_cast<uint32_t>(Nk),
      ft, io, sink_k_end_blk, tr, tk, use_tail);
  return wan_sparse::check_cuda(cudaGetLastError(), "route_blocks_and_tail_kernel", err, err_len);
}

WAN_EXPORT int wan_sparse_int8_attend(
    const int8_t *q_int8,
    const int8_t *k_int8,
    const int8_t *v_int8,
    void *out,
    const float *q_scale,
    const float *k_scale,
    const float *v_scale,
    const uint16_t *active_idx,
    const int32_t *active_count,
    const float *tail_o,
    const float *tail_m,
    const float *tail_d,
    int B,
    int H_q,
    int H_kv,
    int Nq,
    int Nk,
    int active_stride,
    int padded_k,
    float attention_scale,
    int out_dtype_code, // 0 = bf16, 1 = fp16
    void *stream_ptr,
    char *err,
    int err_len) {
  if (B <= 0 || H_q <= 0 || H_kv <= 0 || Nq <= 0 || Nk <= 0 || (H_q % H_kv) != 0) {
    wan_sparse::set_err(err, err_len, "wan_sparse_int8_attend: invalid dimensions");
    return -1;
  }
  const uint32_t num_q_blk = wan_sparse::div_ceil_u32(static_cast<uint32_t>(Nq), 128u);
  const uint32_t num_k_blk = wan_sparse::div_ceil_u32(static_cast<uint32_t>(Nk), 128u);
  if (static_cast<uint32_t>(padded_k) < num_k_blk * 128u ||
      static_cast<uint32_t>(active_stride) < num_k_blk) {
    wan_sparse::set_err(err, err_len, "wan_sparse_int8_attend: invalid padded_k or active_stride");
    return -2;
  }

  constexpr size_t SMEM_BYTES = 3u * 128u * 128u; // 48 KB (2x K + 1x V)
  const dim3 grid(num_q_blk, static_cast<uint32_t>(H_q), static_cast<uint32_t>(B));
  const dim3 block(32u, 8u);
  const uint32_t num_kv_groups = static_cast<uint32_t>(H_q / H_kv);
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

  if (out_dtype_code == 0) {
    wan_sparse::wan_sparse_qk_int8_sv_i8_kernel<nv_bfloat16>
        <<<grid, block, SMEM_BYTES, stream>>>(
            q_int8, k_int8, v_int8, reinterpret_cast<nv_bfloat16 *>(out),
            q_scale, k_scale, v_scale, active_idx, active_count,
            tail_o, tail_m, tail_d,
            static_cast<uint32_t>(Nq), static_cast<uint32_t>(Nk),
            num_kv_groups, num_k_blk, static_cast<uint32_t>(active_stride),
            static_cast<uint32_t>(padded_k), attention_scale);
  } else if (out_dtype_code == 1) {
    wan_sparse::wan_sparse_qk_int8_sv_i8_kernel<half>
        <<<grid, block, SMEM_BYTES, stream>>>(
            q_int8, k_int8, v_int8, reinterpret_cast<half *>(out),
            q_scale, k_scale, v_scale, active_idx, active_count,
            tail_o, tail_m, tail_d,
            static_cast<uint32_t>(Nq), static_cast<uint32_t>(Nk),
            num_kv_groups, num_k_blk, static_cast<uint32_t>(active_stride),
            static_cast<uint32_t>(padded_k), attention_scale);
  } else {
    wan_sparse::set_err(err, err_len, "wan_sparse_int8_attend: out_dtype_code must be 0 (bf16) or 1 (fp16)");
    return -3;
  }
  return wan_sparse::check_cuda(cudaGetLastError(), "wan_sparse_qk_int8_sv_i8_kernel", err, err_len);
}

} // extern "C"
