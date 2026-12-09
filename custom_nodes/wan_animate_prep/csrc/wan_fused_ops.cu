// Fused CUDA kernels for Wan 2.2 DiT memory-bandwidth optimization (sm_89).
//
// Exports (extern "C" __declspec(dllexport)):
//   1. wan_adaln_convrot256_quant     : Fused LayerNorm/AdaLN + ConvRot H256 + rowwise INT8 quant
//   2. wan_q_rmsnorm_rope_int8_quant  : Single-pass RMSNorm(C) + 3D RoPE + RHT-128/WHT-4 + Q INT8 quant
//   3. wan_k_rmsnorm_rope_int8_quant  : 2-stage RMSNorm(C) + 3D RoPE + K-mean sub + RHT-128/WHT-4 + K INT8 quant
//   4. wan_v_int8_quant               : Coalesced 2-stage per-channel V absmax + 16-elem MMA perm + INT8 quant
//
// Pure CUDA runtime + standard headers; no PyTorch/CUTLASS dependency.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int kConvRotGroup = 256;
constexpr int kMaxConvRotWarps = 16;
constexpr int kTileStride = 17;
constexpr int kHalfTileFloats = 16 * kTileStride;
constexpr float kInv127 = 1.0f / 127.0f;
constexpr float kMinConvRotScale = 1e-30f;
constexpr float kBf16Max = 3.38953139e38f;
constexpr float kQkScaleEps = 1e-7f;
constexpr float kMinVScale = 1e-12f;
constexpr float kInvSqrt128 = 0.08838834764831844f;

// Exact comfy_kitchen RHT-128 pre-sign bitmask (bits 0..63 in lo, 64..127 in hi; 1 -> +1, 0 -> -1).
constexpr uint64_t kRht128PreLo = 0x8087f5ee1035997bULL;
constexpr uint64_t kRht128PreHi = 0x71132418ee2e4e1aULL;

void set_error(char* err, int err_cap, const char* msg) {
  if (err != nullptr && err_cap > 0) {
    std::strncpy(err, msg, static_cast<std::size_t>(err_cap - 1));
    err[err_cap - 1] = '\0';
  }
}

int check_cuda(cudaError_t status, const char* where, char* err, int err_cap) {
  if (status == cudaSuccess) return 0;
  char buf[512];
  std::snprintf(buf, sizeof(buf), "%s: %s", where, cudaGetErrorString(status));
  set_error(err, err_cap, buf);
  return 1;
}

template <typename T>
__device__ __forceinline__ float round_to_dtype(float v);

template <>
__device__ __forceinline__ float round_to_dtype<__nv_bfloat16>(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

template <>
__device__ __forceinline__ float round_to_dtype<__half>(float v) {
  return __half2float(__float2half_rn(v));
}

template <typename T>
__device__ __forceinline__ void load4(const T* p, float (&out)[4]);

template <>
__device__ __forceinline__ void load4<__nv_bfloat16>(const __nv_bfloat16* p, float (&out)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const auto* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(b[0]);
  const float2 f1 = __bfloat1622float2(b[1]);
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
}

template <>
__device__ __forceinline__ void load4<__half>(const __half* p, float (&out)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const auto* h = reinterpret_cast<const __half2*>(&raw);
  const float2 f0 = __half22float2(h[0]);
  const float2 f1 = __half22float2(h[1]);
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
}

template <typename T>
__device__ __forceinline__ void load16(const T* p, float (&v)[16]) {
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    float tmp[4];
    load4<T>(p + 4 * q, tmp);
    v[4 * q + 0] = tmp[0];
    v[4 * q + 1] = tmp[1];
    v[4 * q + 2] = tmp[2];
    v[4 * q + 3] = tmp[3];
  }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ int8_t quant_i8_127(float v, float inv_scale) {
  int q = __float2int_rn(v * inv_scale);
  q = max(-127, min(127, q));
  return static_cast<int8_t>(q);
}

__device__ __forceinline__ int32_t pack4_i8(int8_t q0, int8_t q1, int8_t q2, int8_t q3) {
  const uint32_t u0 = static_cast<uint8_t>(q0);
  const uint32_t u1 = static_cast<uint8_t>(q1);
  const uint32_t u2 = static_cast<uint8_t>(q2);
  const uint32_t u3 = static_cast<uint8_t>(q3);
  return static_cast<int32_t>(u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
}

// ============================================================================
// Kernel 1: Fused AdaLN / LayerNorm + ConvRot H256 + Rowwise INT8 Quantization
// ============================================================================
// Exact comfy_kitchen ConvRot H4 butterfly:
//   y0 = 0.5 * (a + b + c - d)
//   y1 = 0.5 * (a + b - c + d)
//   y2 = 0.5 * (a - b + c + d)
//   y3 = 0.5 * (-a + b + c + d)
__device__ __forceinline__ void convrot_h4(float& a, float& b, float& c, float& d) {
  const float s = __fadd_rn(a, b);
  const float t = __fadd_rn(a, -b);
  const float y0 = __fmul_rn(0.5f, __fadd_rn(__fadd_rn(s, c), -d));
  const float y1 = __fmul_rn(0.5f, __fadd_rn(__fadd_rn(s, -c), d));
  const float y2 = __fmul_rn(0.5f, __fadd_rn(__fadd_rn(t, c), d));
  const float y3 = __fmul_rn(0.5f, __fadd_rn(__fadd_rn(-t, c), d));
  a = y0;
  b = y1;
  c = y2;
  d = y3;
}

__device__ __forceinline__ void convrot_two_stages(float (&v)[16]) {
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    convrot_h4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    convrot_h4(v[r], v[r + 4], v[r + 8], v[r + 12]);
  }
}

__device__ __forceinline__ void convrot_hadamard256(float (&v)[16], float* tile, int h) {
  convrot_two_stages(v);
#pragma unroll
  for (int j = 0; j < 16; ++j) tile[h * kTileStride + j] = v[j];
  __syncwarp();
#pragma unroll
  for (int j = 0; j < 16; ++j) v[j] = tile[j * kTileStride + h];
  __syncwarp();
  convrot_two_stages(v);
}

template <typename T, int kPairsPerWarp>
__global__ void wan_adaln_convrot256_quant_kernel(
    const T* __restrict__ x,
    const T* __restrict__ scale,
    const T* __restrict__ shift,
    float eps,
    int add_one,
    int8_t* __restrict__ q_out,
    float* __restrict__ s_out,
    int k) {
  extern __shared__ float tiles[];  // warps * 2 * kHalfTileFloats
  __shared__ float warp_red[kMaxConvRotWarps];

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int warps = static_cast<int>(blockDim.x) >> 5;
  const int half = lane >> 4;
  const int h = lane & 15;
  const int groups = k / kConvRotGroup;
  const int64_t row = blockIdx.x;

  const T* xr = x + row * k;
  float* tile = tiles + (2 * warp + half) * kHalfTileFloats;

  auto group_of = [&](int i) { return 2 * (warp + i * warps) + half; };

  float v[kPairsPerWarp][16];
  float local_sum = 0.0f;

#pragma unroll
  for (int i = 0; i < kPairsPerWarp; ++i) {
    const int g = group_of(i);
    if (g < groups) {
      load16<T>(xr + g * kConvRotGroup + 16 * h, v[i]);
#pragma unroll
      for (int j = 0; j < 16; ++j) local_sum += v[i][j];
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) v[i][j] = 0.0f;
    }
  }

  local_sum = warp_reduce_sum(local_sum);
  if (lane == 0) warp_red[warp] = local_sum;
  __syncthreads();

  float total_sum = 0.0f;
  for (int w = 0; w < warps; ++w) total_sum += warp_red[w];
  const float mean = total_sum / static_cast<float>(k);

  float local_var = 0.0f;
#pragma unroll
  for (int i = 0; i < kPairsPerWarp; ++i) {
    const int g = group_of(i);
    if (g < groups) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float d = v[i][j] - mean;
        v[i][j] = d;
        local_var += d * d;
      }
    }
  }

  // Ensure all warps finished reading warp_red before overwriting it.
  __syncthreads();
  local_var = warp_reduce_sum(local_var);
  if (lane == 0) warp_red[warp] = local_var;
  __syncthreads();

  float total_var = 0.0f;
  for (int w = 0; w < warps; ++w) total_var += warp_red[w];
  const float rstd = rsqrtf(total_var / static_cast<float>(k) + eps);

  // Modulate + ConvRot H256
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kPairsPerWarp; ++i) {
    if (2 * (warp + i * warps) >= groups) continue;
    const int g = group_of(i);
    if (g < groups) {
      const int c0 = g * kConvRotGroup + 16 * h;
      float sc[16];
      float sh[16];
      if (scale != nullptr) {
        load16<T>(scale + c0, sc);
      }
      if (shift != nullptr) {
        load16<T>(shift + c0, sh);
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        float y = v[i][j] * rstd;
        if (scale != nullptr) {
          y *= (add_one ? (1.0f + sc[j]) : sc[j]);
        }
        if (shift != nullptr) {
          y += sh[j];
        }
        v[i][j] = round_to_dtype<T>(y);
      }
    }
    convrot_hadamard256(v[i], tile, h);
    if (g < groups) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        amax = fmaxf(amax, fabsf(v[i][j]));
      }
    }
  }

  __syncthreads();
  amax = warp_reduce_max(amax);
  if (lane == 0) warp_red[warp] = amax;
  __syncthreads();

  amax = warp_red[0];
  for (int w = 1; w < warps; ++w) amax = fmaxf(amax, warp_red[w]);

  const float s = fmaxf(__fmul_rn(fminf(amax, kBf16Max), kInv127), kMinConvRotScale);
  if (threadIdx.x == 0) s_out[row] = s;
  const float inv_s = 1.0f / s;

  int8_t* qr = q_out + row * k;
#pragma unroll
  for (int i = 0; i < kPairsPerWarp; ++i) {
    if (2 * (warp + i * warps) >= groups) continue;
    const int g = group_of(i);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float qv = nearbyintf(v[i][j] * inv_s);
      tile[j * kTileStride + h] = fminf(127.0f, fmaxf(-127.0f, qv));
    }
    __syncwarp();
    uint4 packed;
    auto* bytes = reinterpret_cast<int8_t*>(&packed);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      bytes[j] = static_cast<int8_t>(tile[h * kTileStride + j]);
    }
    __syncwarp();
    if (g < groups) {
      *reinterpret_cast<uint4*>(qr + g * kConvRotGroup + 16 * h) = packed;
    }
  }
}

template <typename T>
int launch_adaln_convrot256(
    const void* x, const void* scale, const void* shift,
    float eps, int add_one, void* q_out, float* s_out,
    int m, int k, cudaStream_t stream, char* err, int err_cap) {
  if (m <= 0) return 0;
  const int groups = k / kConvRotGroup;
  const int pairs = (groups + 1) / 2;
  int ppw = 4;
  int warps = (pairs + 3) / 4;
  for (int cand : {1, 2, 4}) {
    if ((pairs + cand - 1) / cand <= 8) {
      ppw = cand;
      warps = (pairs + cand - 1) / cand;
      break;
    }
  }
  if (warps > kMaxConvRotWarps) {
    set_error(err, err_cap, "wan_adaln_convrot256_quant: k exceeds max supported width");
    return 1;
  }
  const dim3 grid(static_cast<unsigned>(m));
  const dim3 block(static_cast<unsigned>(32 * warps));
  const std::size_t smem = sizeof(float) * 2 * kHalfTileFloats * static_cast<std::size_t>(warps);
  const auto* xp = static_cast<const T*>(x);
  const auto* scp = static_cast<const T*>(scale);
  const auto* shp = static_cast<const T*>(shift);
  auto* qp = static_cast<int8_t*>(q_out);

  if (ppw == 1) {
    wan_adaln_convrot256_quant_kernel<T, 1><<<grid, block, smem, stream>>>(xp, scp, shp, eps, add_one, qp, s_out, k);
  } else if (ppw == 2) {
    wan_adaln_convrot256_quant_kernel<T, 2><<<grid, block, smem, stream>>>(xp, scp, shp, eps, add_one, qp, s_out, k);
  } else {
    wan_adaln_convrot256_quant_kernel<T, 4><<<grid, block, smem, stream>>>(xp, scp, shp, eps, add_one, qp, s_out, k);
  }
  return check_cuda(cudaGetLastError(), "wan_adaln_convrot256_quant", err, err_cap);
}

// ============================================================================
// Shared RHT-128 / WHT-4 in-warp transform (32 lanes x 4 elements = 128 dims)
// ============================================================================
__device__ __forceinline__ void apply_rht128_or_wht4(float (&v)[4], int lane, int use_rht128) {
  if (use_rht128) {
    const uint64_t mask_word = (lane < 16) ? kRht128PreLo : kRht128PreHi;
    const int bit_base = (lane & 15) * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (((mask_word >> (bit_base + j)) & 1ULL) == 0ULL) {
        v[j] = -v[j];
      }
    }
    // Local WHT-4 (strides 1 and 2)
    float t0 = v[0] + v[1], t1 = v[0] - v[1];
    float t2 = v[2] + v[3], t3 = v[2] - v[3];
    v[0] = t0 + t2;
    v[1] = t1 + t3;
    v[2] = t0 - t2;
    v[3] = t1 - t3;

    // Warp-shuffle WHT stages across 32 lanes (strides 4, 8, 16, 32, 64)
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
      const bool high = (lane & mask) != 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float other = __shfl_xor_sync(0xffffffffu, v[j], mask);
        v[j] = high ? (other - v[j]) : (v[j] + other);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= kInvSqrt128;
  } else {
    float t0 = v[0] + v[1], t1 = v[0] - v[1];
    float t2 = v[2] + v[3], t3 = v[2] - v[3];
    v[0] = (t0 + t2) * 0.5f;
    v[1] = (t1 + t3) * 0.5f;
    v[2] = (t0 - t2) * 0.5f;
    v[3] = (t1 - t3) * 0.5f;
  }
}

__device__ __forceinline__ void apply_rope_2pairs(float (&v)[4], const float4& f0, const float4& f1) {
  const float a0 = v[0], a1 = v[1];
  v[0] = f0.x * a0 + f0.y * a1;
  v[1] = f0.z * a0 + f0.w * a1;
  const float b0 = v[2], b1 = v[3];
  v[2] = f1.x * b0 + f1.y * b1;
  v[3] = f1.z * b0 + f1.w * b1;
}

// ============================================================================
// Kernel 2: Single-Pass Fused RMSNorm(C) + 3D RoPE + RHT-128/WHT-4 + Q INT8 Quant
// ============================================================================
template <typename T, int kHeadsPerWarp>
__global__ void wan_q_rmsnorm_rope_int8_quant_kernel(
    const T* __restrict__ q_raw,
    const T* __restrict__ norm_w,
    float eps,
    const float* __restrict__ freqs,
    int64_t freqs_stride_b,
    int64_t freqs_stride_s,
    int8_t* __restrict__ q_int8,
    float* __restrict__ q_scale,
    int B,
    int H,
    int S,
    int use_rht128) {
  __shared__ float smem_sq[4][32];

  const int num_q_blocks = (S + 127) >> 7;
  const int blk = static_cast<int>(blockIdx.x) >> 5;
  const int sub = static_cast<int>(blockIdx.x) & 31;
  const int w_grp = sub >> 3;  // 0..3
  const int g_grp = sub & 7;   // 0..7
  const int b = static_cast<int>(blockIdx.y);

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int num_warps = static_cast<int>(blockDim.x) >> 5;
  const int C = H * 128;

  int tok[4];
  bool valid[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    tok[t] = (blk << 7) + (w_grp << 5) + g_grp + (t << 3);
    valid[t] = tok[t] < S;
  }

  // Fast exit if the entire 4-token group lies past S.
  if (!valid[0]) {
    if (lane == 0) {
#pragma unroll
      for (int hi = 0; hi < kHeadsPerWarp; ++hi) {
        const int h = warp + hi * num_warps;
        if (h < H) {
          q_scale[(static_cast<int64_t>(b * H + h) * num_q_blocks + blk) * 32 + sub] = kQkScaleEps;
        }
      }
    }
    return;
  }

  float v[kHeadsPerWarp][4][4];
  float sq_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
  for (int t = 0; t < 4; ++t) {
    if (valid[t]) {
      const T* row_ptr = q_raw + (static_cast<int64_t>(b) * S + tok[t]) * C;
#pragma unroll
      for (int hi = 0; hi < kHeadsPerWarp; ++hi) {
        const int h = warp + hi * num_warps;
        if (h < H) {
          load4<T>(row_ptr + h * 128 + lane * 4, v[hi][t]);
#pragma unroll
          for (int j = 0; j < 4; ++j) sq_sum[t] += v[hi][t][j] * v[hi][t][j];
        }
      }
    }
  }

  // Full-dim RMSNorm(C) across all warps in the CTA.
  if (norm_w != nullptr) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (valid[t]) {
        const float ws = warp_reduce_sum(sq_sum[t]);
        if (lane == 0) smem_sq[t][warp] = ws;
      }
    }
    __syncthreads();

    float rstd[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (valid[t]) {
        float tot = 0.0f;
        for (int wi = 0; wi < num_warps; ++wi) tot += smem_sq[t][wi];
        rstd[t] = rsqrtf(tot / static_cast<float>(C) + eps);
      } else {
        rstd[t] = 0.0f;
      }
    }

#pragma unroll
    for (int hi = 0; hi < kHeadsPerWarp; ++hi) {
      const int h = warp + hi * num_warps;
      if (h < H) {
        float nw[4];
        load4<T>(norm_w + h * 128 + lane * 4, nw);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (valid[t]) {
            const float rs = rstd[t];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[hi][t][j] *= rs * nw[j];
          }
        }
      }
    }
  }

  // Apply 3D RoPE (freqs loaded once per token and reused across heads/warps via L1).
  if (freqs != nullptr) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (valid[t]) {
        const float* fp = freqs + b * freqs_stride_b + static_cast<int64_t>(tok[t]) * freqs_stride_s + lane * 8;
        const float4 f0 = *reinterpret_cast<const float4*>(fp);
        const float4 f1 = *reinterpret_cast<const float4*>(fp + 4);
#pragma unroll
        for (int hi = 0; hi < kHeadsPerWarp; ++hi) {
          const int h = warp + hi * num_warps;
          if (h < H) {
            apply_rope_2pairs(v[hi][t], f0, f1);
          }
        }
      }
    }
  }

  // RHT-128 / WHT-4 + per-thread q_scale reduction + coalesced int8 store.
#pragma unroll
  for (int hi = 0; hi < kHeadsPerWarp; ++hi) {
    const int h = warp + hi * num_warps;
    if (h >= H) continue;

    float amax = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (valid[t]) {
        apply_rht128_or_wht4(v[hi][t], lane, use_rht128);
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[hi][t][j]));
      }
    }

    amax = warp_reduce_max(amax);
    const float sc = amax * kInv127 + kQkScaleEps;
    const float inv_sc = 1.0f / sc;
    if (lane == 0) {
      q_scale[(static_cast<int64_t>(b * H + h) * num_q_blocks + blk) * 32 + sub] = sc;
    }

    int8_t* head_out = q_int8 + static_cast<int64_t>(b * H + h) * S * 128;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (valid[t]) {
        const int32_t packed = pack4_i8(
            quant_i8_127(v[hi][t][0], inv_sc),
            quant_i8_127(v[hi][t][1], inv_sc),
            quant_i8_127(v[hi][t][2], inv_sc),
            quant_i8_127(v[hi][t][3], inv_sc));
        *reinterpret_cast<int32_t*>(head_out + static_cast<int64_t>(tok[t]) * 128 + lane * 4) = packed;
      }
    }
  }
}

template <typename T>
int launch_q_rmsnorm_rope_int8(
    const void* q_raw, const void* norm_w, float eps,
    const float* freqs, int64_t freqs_stride_b, int64_t freqs_stride_s,
    void* q_int8, float* q_scale, int B, int H, int S, int use_rht128,
    cudaStream_t stream, char* err, int err_cap) {
  if (B <= 0 || H <= 0 || S <= 0) return 0;
  const int num_q_blocks = (S + 127) >> 7;
  const dim3 grid(static_cast<unsigned>(num_q_blocks * 32), static_cast<unsigned>(B));
  const auto* qp = static_cast<const T*>(q_raw);
  const auto* nwp = static_cast<const T*>(norm_w);
  auto* qout = static_cast<int8_t*>(q_int8);

  if (H <= 32) {
    const dim3 block(static_cast<unsigned>(32 * H));
    wan_q_rmsnorm_rope_int8_quant_kernel<T, 1><<<grid, block, 0, stream>>>(
        qp, nwp, eps, freqs, freqs_stride_b, freqs_stride_s, qout, q_scale, B, H, S, use_rht128);
  } else if (H <= 64) {
    const int warps = (H + 1) / 2;
    const dim3 block(static_cast<unsigned>(32 * warps));
    wan_q_rmsnorm_rope_int8_quant_kernel<T, 2><<<grid, block, 0, stream>>>(
        qp, nwp, eps, freqs, freqs_stride_b, freqs_stride_s, qout, q_scale, B, H, S, use_rht128);
  } else if (H <= 128) {
    const int warps = (H + 3) / 4;
    const dim3 block(static_cast<unsigned>(32 * warps));
    wan_q_rmsnorm_rope_int8_quant_kernel<T, 4><<<grid, block, 0, stream>>>(
        qp, nwp, eps, freqs, freqs_stride_b, freqs_stride_s, qout, q_scale, B, H, S, use_rht128);
  } else {
    set_error(err, err_cap, "wan_q_rmsnorm_rope_int8_quant: H > 128 not supported");
    return 1;
  }
  return check_cuda(cudaGetLastError(), "wan_q_rmsnorm_rope_int8_quant", err, err_cap);
}

// ============================================================================
// Kernel 3: 2-Stage Fused RMSNorm(C) + 3D RoPE + RHT-128/WHT-4 + K INT8 Quant
// ============================================================================
template <typename T>
__global__ void wan_k_rstd_only_kernel(
    const T* __restrict__ k_raw,
    float eps,
    float* __restrict__ rstd_out,
    int C) {
  __shared__ float warp_sq[8];

  const int64_t row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);  // 0..255 (8 warps)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const T* row_ptr = k_raw + row * C;

  float sq = 0.0f;
  // Vectorized 8-element (16-byte) coalesced loads along C (C is a multiple of 128).
  for (int col = tid * 8; col < C; col += 256 * 8) {
    float v0[4], v1[4];
    load4<T>(row_ptr + col, v0);
    load4<T>(row_ptr + col + 4, v1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      sq += v0[j] * v0[j] + v1[j] * v1[j];
    }
  }

  sq = warp_reduce_sum(sq);
  if (lane == 0) warp_sq[warp] = sq;
  __syncthreads();

  if (tid == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += warp_sq[w];
    rstd_out[row] = rsqrtf(tot / static_cast<float>(C) + eps);
  }
}

template <typename T, int kCtaK>
__global__ void wan_k_quant_kernel(
    const T* __restrict__ k_raw,
    const T* __restrict__ norm_w,
    const float* __restrict__ rstd_buf,
    const float* __restrict__ freqs,
    int64_t freqs_stride_b,
    int64_t freqs_stride_s,
    int8_t* __restrict__ k_int8,
    float* __restrict__ k_scale,
    int B,
    int H,
    int S,
    int use_rht128) {
  static_assert(kCtaK == 64 || kCtaK == 128, "cta_k must be 64 or 128");
  constexpr int kRowsPerWarp = (kCtaK / 4) / 4;  // 8 for cta_k=128, 4 for cta_k=64

  __shared__ float warp_amax[4];

  const int num_k_blocks = (S + kCtaK - 1) / kCtaK;
  const int blk = static_cast<int>(blockIdx.x) >> 2;
  const int g = static_cast<int>(blockIdx.x) & 3;
  const int h = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int warp = static_cast<int>(threadIdx.x) >> 5;  // 0..3
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int C = H * 128;

  // Fast exit if the first token of this scale group is out of bounds.
  const int first_tok = blk * kCtaK + (g << 1);
  if (first_tok >= S) {
    if (threadIdx.x == 0) {
      k_scale[(static_cast<int64_t>(b * H + h) * num_k_blocks + blk) * 4 + g] = kQkScaleEps;
    }
    return;
  }

  float nw[4];
  if (norm_w != nullptr) {
    load4<T>(norm_w + h * 128 + lane * 4, nw);
  }

  float v[kRowsPerWarp][4];
  float local_amax = 0.0f;
  const int base_s = blk * kCtaK + (g << 1);

#pragma unroll
  for (int t = 0; t < kRowsPerWarp; ++t) {
    const int idx = warp * kRowsPerWarp + t;
    const int s = base_s + ((idx >> 1) << 3) + (idx & 1);
    if (s < S) {
      load4<T>(k_raw + (static_cast<int64_t>(b) * S + s) * C + h * 128 + lane * 4, v[t]);
      if (norm_w != nullptr) {
        const float rs = rstd_buf[static_cast<int64_t>(b) * S + s];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[t][j] *= rs * nw[j];
      }
      if (freqs != nullptr) {
        const float* fp = freqs + b * freqs_stride_b + static_cast<int64_t>(s) * freqs_stride_s + lane * 8;
        const float4 f0 = *reinterpret_cast<const float4*>(fp);
        const float4 f1 = *reinterpret_cast<const float4*>(fp + 4);
        apply_rope_2pairs(v[t], f0, f1);
      }
      apply_rht128_or_wht4(v[t], lane, use_rht128);
#pragma unroll
      for (int j = 0; j < 4; ++j) local_amax = fmaxf(local_amax, fabsf(v[t][j]));
    }
  }

  local_amax = warp_reduce_max(local_amax);
  if (lane == 0) warp_amax[warp] = local_amax;
  __syncthreads();

  const float amax = fmaxf(fmaxf(warp_amax[0], warp_amax[1]), fmaxf(warp_amax[2], warp_amax[3]));
  const float sc = amax * kInv127 + kQkScaleEps;
  const float inv_sc = 1.0f / sc;
  if (threadIdx.x == 0) {
    k_scale[(static_cast<int64_t>(b * H + h) * num_k_blocks + blk) * 4 + g] = sc;
  }

  int8_t* head_out = k_int8 + static_cast<int64_t>(b * H + h) * S * 128;
#pragma unroll
  for (int t = 0; t < kRowsPerWarp; ++t) {
    const int idx = warp * kRowsPerWarp + t;
    const int s = base_s + ((idx >> 1) << 3) + (idx & 1);
    if (s < S) {
      const int32_t packed = pack4_i8(
          quant_i8_127(v[t][0], inv_sc),
          quant_i8_127(v[t][1], inv_sc),
          quant_i8_127(v[t][2], inv_sc),
          quant_i8_127(v[t][3], inv_sc));
      *reinterpret_cast<int32_t*>(head_out + static_cast<int64_t>(s) * 128 + lane * 4) = packed;
    }
  }
}

template <typename T>
int launch_k_rmsnorm_rope_int8(
    const void* k_raw, const void* norm_w, float eps,
    const float* freqs, int64_t freqs_stride_b, int64_t freqs_stride_s,
    float* rstd_buf, float* /*k_mean_buf*/,
    void* k_int8, float* k_scale,
    int B, int H, int S, int cta_k, int use_rht128,
    cudaStream_t stream, char* err, int err_cap) {
  if (B <= 0 || H <= 0 || S <= 0) return 0;
  if (cta_k != 64 && cta_k != 128) {
    set_error(err, err_cap, "wan_k_rmsnorm_rope_int8_quant: cta_k must be 64 or 128");
    return 1;
  }
  const auto* kp = static_cast<const T*>(k_raw);
  const auto* nwp = static_cast<const T*>(norm_w);
  auto* kout = static_cast<int8_t*>(k_int8);

  if (nwp != nullptr) {
    const dim3 grid1(static_cast<unsigned>(B * S));
    const dim3 block1(256);
    wan_k_rstd_only_kernel<T><<<grid1, block1, 0, stream>>>(kp, eps, rstd_buf, H * 128);
    if (check_cuda(cudaGetLastError(), "wan_k_rstd_only_kernel", err, err_cap)) return 1;
  }

  const int num_k_blocks = (S + cta_k - 1) / cta_k;
  const dim3 grid2(static_cast<unsigned>(num_k_blocks * 4),
                   static_cast<unsigned>(H),
                   static_cast<unsigned>(B));
  const dim3 block2(128);
  if (cta_k == 128) {
    wan_k_quant_kernel<T, 128><<<grid2, block2, 0, stream>>>(
        kp, nwp, rstd_buf, freqs, freqs_stride_b, freqs_stride_s,
        kout, k_scale, B, H, S, use_rht128);
  } else {
    wan_k_quant_kernel<T, 64><<<grid2, block2, 0, stream>>>(
        kp, nwp, rstd_buf, freqs, freqs_stride_b, freqs_stride_s,
        kout, k_scale, B, H, S, use_rht128);
  }
  return check_cuda(cudaGetLastError(), "wan_k_quant_kernel", err, err_cap);
}

// ============================================================================
// Kernel 4: Coalesced 2-Stage Per-Channel V Quantizer + 16-Elem MMA Permutation
// ============================================================================
template <typename T>
__global__ void wan_v_absmax_kernel(
    const T* __restrict__ v_raw,
    float* __restrict__ v_amax,
    int B,
    int H,
    int S,
    int chunk_s) {
  __shared__ float smem_max[4][128];

  const int h = static_cast<int>(blockIdx.x);
  const int chunk = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);  // 0..127 (4 warps x 32 lanes)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int C = H * 128;

  const int s_start = chunk * chunk_s;
  const int s_end = min(s_start + chunk_s, S);
  if (s_start >= s_end) return;

  float amax[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int ch_off = h * 128 + lane * 4;
  const T* row_base = v_raw + static_cast<int64_t>(b) * S * C + ch_off;

  for (int s = s_start + warp; s < s_end; s += 4) {
    float vals[4];
    load4<T>(row_base + static_cast<int64_t>(s) * C, vals);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      amax[j] = fmaxf(amax[j], fabsf(vals[j]));
    }
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    smem_max[warp][lane * 4 + j] = amax[j];
  }
  __syncthreads();

  const float m = fmaxf(
      fmaxf(smem_max[0][tid], smem_max[1][tid]),
      fmaxf(smem_max[2][tid], smem_max[3][tid]));
  const int64_t out_idx = static_cast<int64_t>(b * H + h) * 128 + tid;
  atomicMax(reinterpret_cast<unsigned int*>(v_amax + out_idx), __float_as_uint(m));
}

template <typename T>
__global__ void wan_v_transpose_quant_kernel(
    const T* __restrict__ v_raw,
    const float* __restrict__ v_amax,
    int8_t* __restrict__ v_int8,
    float* __restrict__ v_scale,
    int B,
    int H,
    int S,
    int padded_k) {
  __shared__ float inv_sc[64];
  __shared__ int8_t tile[64][68];

  const int s_base = static_cast<int>(blockIdx.x) * 64;
  const int h_half = static_cast<int>(blockIdx.y);  // 0 .. 2*H - 1
  const int h = h_half >> 1;
  const int d_base = (h_half & 1) * 64;
  const int b = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);  // 0..255
  const int C = H * 128;

  const int64_t ch_global_base = static_cast<int64_t>(b * H + h) * 128 + d_base;

  if (tid < 64) {
    const float sc = fmaxf(v_amax[ch_global_base + tid] * kInv127, kMinVScale);
    inv_sc[tid] = 1.0f / sc;
    if (blockIdx.x == 0) {
      v_scale[ch_global_base + tid] = sc;
    }
  }
  __syncthreads();

  // Coalesced read: 16 rows x 16 cols (4 elements/thread = 8B -> 16*8B = 128B full cache line).
  const int ty = tid >> 4;  // 0..15
  const int tx = tid & 15;  // 0..15
  const int d_off = tx * 4;
  const float isc0 = inv_sc[d_off + 0];
  const float isc1 = inv_sc[d_off + 1];
  const float isc2 = inv_sc[d_off + 2];
  const float isc3 = inv_sc[d_off + 3];

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = ty + it * 16;  // 0..63
    const int s = s_base + r;
    const int c_perm = (r & ~15) | ((r & 6) << 1) | ((r & 8) >> 2) | (r & 1);
    if (s < S) {
      float vals[4];
      load4<T>(v_raw + (static_cast<int64_t>(b) * S + s) * C + h * 128 + d_base + d_off, vals);
      tile[d_off + 0][c_perm] = quant_i8_127(vals[0], isc0);
      tile[d_off + 1][c_perm] = quant_i8_127(vals[1], isc1);
      tile[d_off + 2][c_perm] = quant_i8_127(vals[2], isc2);
      tile[d_off + 3][c_perm] = quant_i8_127(vals[3], isc3);
    } else {
      tile[d_off + 0][c_perm] = 0;
      tile[d_off + 1][c_perm] = 0;
      tile[d_off + 2][c_perm] = 0;
      tile[d_off + 3][c_perm] = 0;
    }
  }
  __syncthreads();

  // Coalesced 16-byte vectorized write: 64 channels x 4 chunks of 16 bytes = 256 threads.
  const int d = tid >> 2;   // 0..63
  const int c4 = tid & 3;   // 0..3
  const int col = c4 * 16;
  uint4 packed;
  auto* dst_bytes = reinterpret_cast<int8_t*>(&packed);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    dst_bytes[j] = tile[d][col + j];
  }
  *reinterpret_cast<uint4*>(v_int8 + (ch_global_base + d) * padded_k + s_base + col) = packed;
}

template <typename T>
int launch_v_int8_quant(
    const void* v_raw, float* v_amax_buf, void* v_int8, float* v_scale,
    int B, int H, int S, int padded_k, cudaStream_t stream, char* err, int err_cap) {
  if (B <= 0 || H <= 0 || S <= 0) return 0;
  if (padded_k % 64 != 0 || padded_k < S) {
    set_error(err, err_cap, "wan_v_int8_quant: padded_k must be >= S and multiple of 64");
    return 1;
  }
  const auto* vp = static_cast<const T*>(v_raw);
  auto* vout = static_cast<int8_t*>(v_int8);

  cudaError_t st = cudaMemsetAsync(
      v_amax_buf, 0, sizeof(float) * static_cast<std::size_t>(B) * H * 128, stream);
  if (check_cuda(st, "wan_v_int8_quant memset", err, err_cap)) return 1;

  int num_chunks = (S + 255) / 256;
  if (num_chunks > 64) num_chunks = 64;
  if (num_chunks < 1) num_chunks = 1;
  const int chunk_s = (S + num_chunks - 1) / num_chunks;

  const dim3 grid1(static_cast<unsigned>(H), static_cast<unsigned>(num_chunks), static_cast<unsigned>(B));
  const dim3 block1(128);
  wan_v_absmax_kernel<T><<<grid1, block1, 0, stream>>>(vp, v_amax_buf, B, H, S, chunk_s);
  if (check_cuda(cudaGetLastError(), "wan_v_absmax_kernel", err, err_cap)) return 1;

  const dim3 grid2(static_cast<unsigned>(padded_k / 64), static_cast<unsigned>(H * 2), static_cast<unsigned>(B));
  const dim3 block2(256);
  wan_v_transpose_quant_kernel<T><<<grid2, block2, 0, stream>>>(vp, v_amax_buf, vout, v_scale, B, H, S, padded_k);
  return check_cuda(cudaGetLastError(), "wan_v_transpose_quant_kernel", err, err_cap);
}

}  // namespace

#ifdef _WIN32
#define WAN_EXPORT __declspec(dllexport)
#else
#define WAN_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

// dtype_code: 1 = float16, 2 = bfloat16
WAN_EXPORT int wan_adaln_convrot256_quant(
    const void* x,
    const void* scale,
    const void* shift,
    float eps,
    int add_one,
    void* q_out,
    float* s_out,
    int m,
    int k,
    int dtype_code,
    void* stream,
    char* err,
    int err_cap) {
  if (k <= 0 || (k % kConvRotGroup) != 0) {
    set_error(err, err_cap, "wan_adaln_convrot256_quant: k must be a positive multiple of 256");
    return 1;
  }
  auto s = static_cast<cudaStream_t>(stream);
  if (dtype_code == 2) {
    return launch_adaln_convrot256<__nv_bfloat16>(x, scale, shift, eps, add_one, q_out, s_out, m, k, s, err, err_cap);
  }
  if (dtype_code == 1) {
    return launch_adaln_convrot256<__half>(x, scale, shift, eps, add_one, q_out, s_out, m, k, s, err, err_cap);
  }
  set_error(err, err_cap, "wan_adaln_convrot256_quant: unsupported dtype_code (expected 1=fp16 or 2=bf16)");
  return 1;
}

WAN_EXPORT int wan_q_rmsnorm_rope_int8_quant(
    const void* q_raw,
    const void* norm_w,
    float eps,
    const float* freqs,
    int64_t freqs_stride_b,
    int64_t freqs_stride_s,
    void* q_int8,
    float* q_scale,
    int B,
    int H,
    int S,
    int use_rht128,
    int dtype_code,
    void* stream,
    char* err,
    int err_cap) {
  auto s = static_cast<cudaStream_t>(stream);
  if (dtype_code == 2) {
    return launch_q_rmsnorm_rope_int8<__nv_bfloat16>(
        q_raw, norm_w, eps, freqs, freqs_stride_b, freqs_stride_s, q_int8, q_scale, B, H, S, use_rht128, s, err, err_cap);
  }
  if (dtype_code == 1) {
    return launch_q_rmsnorm_rope_int8<__half>(
        q_raw, norm_w, eps, freqs, freqs_stride_b, freqs_stride_s, q_int8, q_scale, B, H, S, use_rht128, s, err, err_cap);
  }
  set_error(err, err_cap, "wan_q_rmsnorm_rope_int8_quant: unsupported dtype_code");
  return 1;
}

WAN_EXPORT int wan_k_rmsnorm_rope_int8_quant(
    const void* k_raw,
    const void* norm_w,
    float eps,
    const float* freqs,
    int64_t freqs_stride_b,
    int64_t freqs_stride_s,
    float* rstd_buf,
    float* k_mean_buf,
    void* k_int8,
    float* k_scale,
    int B,
    int H,
    int S,
    int cta_k,
    int use_rht128,
    int dtype_code,
    void* stream,
    char* err,
    int err_cap) {
  auto s = static_cast<cudaStream_t>(stream);
  if (dtype_code == 2) {
    return launch_k_rmsnorm_rope_int8<__nv_bfloat16>(
        k_raw, norm_w, eps, freqs, freqs_stride_b, freqs_stride_s,
        rstd_buf, k_mean_buf, k_int8, k_scale, B, H, S, cta_k, use_rht128, s, err, err_cap);
  }
  if (dtype_code == 1) {
    return launch_k_rmsnorm_rope_int8<__half>(
        k_raw, norm_w, eps, freqs, freqs_stride_b, freqs_stride_s,
        rstd_buf, k_mean_buf, k_int8, k_scale, B, H, S, cta_k, use_rht128, s, err, err_cap);
  }
  set_error(err, err_cap, "wan_k_rmsnorm_rope_int8_quant: unsupported dtype_code");
  return 1;
}

WAN_EXPORT int wan_v_int8_quant(
    const void* v_raw,
    float* v_amax_buf,
    void* v_int8,
    float* v_scale,
    int B,
    int H,
    int S,
    int padded_k,
    int dtype_code,
    void* stream,
    char* err,
    int err_cap) {
  auto s = static_cast<cudaStream_t>(stream);
  if (dtype_code == 2) {
    return launch_v_int8_quant<__nv_bfloat16>(v_raw, v_amax_buf, v_int8, v_scale, B, H, S, padded_k, s, err, err_cap);
  }
  if (dtype_code == 1) {
    return launch_v_int8_quant<__half>(v_raw, v_amax_buf, v_int8, v_scale, B, H, S, padded_k, s, err, err_cap);
  }
  set_error(err, err_cap, "wan_v_int8_quant: unsupported dtype_code");
  return 1;
}

}  // extern "C"
