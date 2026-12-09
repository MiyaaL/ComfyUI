// Fused CUDA kernels for WanVAE (NDHWC / channels_last_3d & NCDHW):
//   1. wan_rms_norm_silu_pad3d:
//        Single-pass RMS_norm (F.normalize * sqrt(C) * gamma + bias) + SiLU
//        + CausalConv3d temporal zero/cache concat + spatial zero-padding
//        + optional cache_out extraction of last T_cache_out frames.
//        Also supports apply_norm=0, apply_silu=0 (pure pad+cache+cache_out)
//        and standalone 2D/3D RMS_norm (apply_norm=1, apply_silu=0, zero pads).
//   2. wan_upsample_pad2d_ndhwc:
//        Fused optional temporal channel-to-time interleave (upsample3d: 2*C -> 2*T)
//        + 2x nearest-exact spatial upsample (or 1x copy)
//        + spatial zero-padding directly in NDHWC layout.
//
// C ABI for ctypes loading (zero PyTorch/libtorch C++ ABI dependency).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

void set_error(char* err, std::size_t cap, const char* msg) {
  if (err != nullptr && cap > 0) {
    std::strncpy(err, msg, cap - 1);
    err[cap - 1] = '\0';
  }
}

void set_cuda_error(char* err, std::size_t cap, const char* where, cudaError_t code) {
  if (err != nullptr && cap > 0) {
    std::snprintf(err, cap, "%s: %s (%d)", where, cudaGetErrorString(code), static_cast<int>(code));
  }
}

__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_float(float v) { return v; }

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
  return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ float from_float<float>(float v) {
  return v;
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

// Vectorized 8-element pack/unpack for __half and __nv_bfloat16 (16 bytes = uint4).
template <typename T>
struct Vec8Traits;

template <>
struct Vec8Traits<__half> {
  __device__ __forceinline__ static void unpack(const uint4& u, float out[8]) {
    const __half2* h2 = reinterpret_cast<const __half2*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(h2[i]);
      out[2 * i] = f.x;
      out[2 * i + 1] = f.y;
    }
  }

  __device__ __forceinline__ static uint4 pack(const float in[8]) {
    uint4 u;
    __half2* h2 = reinterpret_cast<__half2*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      h2[i] = __float22half2_rn(make_float2(in[2 * i], in[2 * i + 1]));
    }
    return u;
  }
};

template <>
struct Vec8Traits<__nv_bfloat16> {
  __device__ __forceinline__ static void unpack(const uint4& u, float out[8]) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(b2[i]);
      out[2 * i] = f.x;
      out[2 * i + 1] = f.y;
    }
  }

  __device__ __forceinline__ static uint4 pack(const float in[8]) {
    uint4 u;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      b2[i] = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1]));
    }
    return u;
  }
};

// ============================================================================
// Kernel 1a: NDHWC vectorized fast path for FP16 / BF16 (C % 8 == 0, C <= 1024)
// SUBWARP_SIZE = 16 (for C <= 128, MAX_ITERS=1) or 32 (for C <= 1024, MAX_ITERS=1,2,4)
// ============================================================================
template <typename T, int SUBWARP_SIZE, int MAX_ITERS>
__global__ void rms_norm_silu_pad3d_ndhwc_vec8_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gamma,
    const T* __restrict__ bias,
    const T* __restrict__ cache_x,
    T* __restrict__ out,
    T* __restrict__ cache_out,
    int64_t B,
    int64_t C,
    int64_t T_in,
    int64_t H_in,
    int64_t W_in,
    int64_t T_cache,
    int64_t pad_front,
    int64_t pad_top,
    int64_t pad_bottom,
    int64_t pad_left,
    int64_t pad_right,
    int64_t T_cache_out,
    int64_t x_b_stride,
    int64_t cache_b_stride,
    int apply_norm,
    int apply_silu,
    float eps,
    float scale_sqrt_c) {
  constexpr int SUBWARPS_PER_BLOCK = 256 / SUBWARP_SIZE;
  const int subwarp_id = threadIdx.x / SUBWARP_SIZE;
  const int lane = threadIdx.x & (SUBWARP_SIZE - 1);
  const int64_t pixel_idx = static_cast<int64_t>(blockIdx.x) * SUBWARPS_PER_BLOCK + subwarp_id;

  const int64_t T_out = pad_front + T_cache + T_in;
  const int64_t H_out = H_in + pad_top + pad_bottom;
  const int64_t W_out = W_in + pad_left + pad_right;
  const int64_t total_pixels = B * T_out * H_out * W_out;
  if (pixel_idx >= total_pixels) {
    return;
  }

  const int vec_count = static_cast<int>(C >> 3);  // C / 8
  int64_t rem = pixel_idx;
  const int64_t w_out = rem % W_out;
  rem /= W_out;
  const int64_t h_out = rem % H_out;
  rem /= H_out;
  const int64_t t_out = rem % T_out;
  const int64_t b = rem / T_out;

  uint4* out_v = reinterpret_cast<uint4*>(out + pixel_idx * C);
  const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);

  const int64_t h_in = h_out - pad_top;
  const int64_t w_in = w_out - pad_left;

  // Spatial border or temporal front zero-pad
  if (t_out < pad_front || h_in < 0 || h_in >= H_in || w_in < 0 || w_in >= W_in) {
    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
      const int v = lane + it * SUBWARP_SIZE;
      if (v < vec_count) {
        out_v[v] = zero_v;
      }
    }
    return;
  }

  // Copy from cache_x
  if (t_out < pad_front + T_cache) {
    const int64_t t_c = t_out - pad_front;
    const int64_t c_offset = b * cache_b_stride + ((t_c * H_in + h_in) * W_in + w_in) * C;
    const uint4* cache_v = reinterpret_cast<const uint4*>(cache_x + c_offset);
    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
      const int v = lane + it * SUBWARP_SIZE;
      if (v < vec_count) {
        out_v[v] = cache_v[v];
      }
    }
    return;
  }

  // Current frame from x
  const int64_t t_in = t_out - pad_front - T_cache;
  const int64_t x_offset = b * x_b_stride + ((t_in * H_in + h_in) * W_in + w_in) * C;
  const uint4* x_v = reinterpret_cast<const uint4*>(x + x_offset);

  uint4* co_v = nullptr;
  if (cache_out != nullptr && T_cache_out > 0 && t_in >= (T_in - T_cache_out)) {
    const int64_t t_co = t_in - (T_in - T_cache_out);
    const int64_t co_offset = (((b * T_cache_out + t_co) * H_in + h_in) * W_in + w_in) * C;
    co_v = reinterpret_cast<uint4*>(cache_out + co_offset);
  }

  if (!apply_norm && !apply_silu) {
    #pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
      const int v = lane + it * SUBWARP_SIZE;
      if (v < vec_count) {
        const uint4 val = x_v[v];
        out_v[v] = val;
        if (co_v != nullptr) {
          co_v[v] = val;
        }
      }
    }
    return;
  }

  // Load into registers & accumulate sum of squares in FP32
  float vals[MAX_ITERS][8];
  float ss = 0.0f;

  #pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int v = lane + it * SUBWARP_SIZE;
    if (v < vec_count) {
      Vec8Traits<T>::unpack(x_v[v], vals[it]);
      if (apply_norm) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          ss += vals[it][k] * vals[it][k];
        }
      }
    }
  }

  float factor = 1.0f;
  if (apply_norm) {
    const unsigned mask = (SUBWARP_SIZE == 32)
                              ? 0xffffffffu
                              : (((threadIdx.x & 16) != 0) ? 0xffff0000u : 0x0000ffffu);
    #pragma unroll
    for (int offset = SUBWARP_SIZE >> 1; offset > 0; offset >>= 1) {
      ss += __shfl_xor_sync(mask, ss, offset, SUBWARP_SIZE);
    }
    const float denom = fmaxf(sqrtf(ss), eps);
    factor = scale_sqrt_c / denom;
  }

  const uint4* gamma_v = (apply_norm && gamma != nullptr) ? reinterpret_cast<const uint4*>(gamma) : nullptr;
  const uint4* bias_v = (apply_norm && bias != nullptr) ? reinterpret_cast<const uint4*>(bias) : nullptr;

  #pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int v = lane + it * SUBWARP_SIZE;
    if (v < vec_count) {
      if (apply_norm) {
        float g[8];
        if (gamma_v != nullptr) {
          Vec8Traits<T>::unpack(__ldg(&gamma_v[v]), g);
        }
        float bi[8];
        if (bias_v != nullptr) {
          Vec8Traits<T>::unpack(__ldg(&bias_v[v]), bi);
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          float y = vals[it][k] * factor;
          if (gamma_v != nullptr) y *= g[k];
          if (bias_v != nullptr) y += bi[k];
          if (apply_silu) y = silu_f32(y);
          vals[it][k] = y;
        }
      } else if (apply_silu) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          vals[it][k] = silu_f32(vals[it][k]);
        }
      }
      const uint4 packed = Vec8Traits<T>::pack(vals[it]);
      out_v[v] = packed;
      if (co_v != nullptr) {
        co_v[v] = packed;
      }
    }
  }
}

// ============================================================================
// Kernel 1b: NDHWC general scalar fallback (any C, any alignment, FP16/BF16/FP32)
// 1 warp (32 threads) per pixel.
// ============================================================================
template <typename T>
__global__ void rms_norm_silu_pad3d_ndhwc_generic_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gamma,
    const T* __restrict__ bias,
    const T* __restrict__ cache_x,
    T* __restrict__ out,
    T* __restrict__ cache_out,
    int64_t B,
    int64_t C,
    int64_t T_in,
    int64_t H_in,
    int64_t W_in,
    int64_t T_cache,
    int64_t pad_front,
    int64_t pad_top,
    int64_t pad_bottom,
    int64_t pad_left,
    int64_t pad_right,
    int64_t T_cache_out,
    int64_t x_b_stride,
    int64_t cache_b_stride,
    int apply_norm,
    int apply_silu,
    float eps,
    float scale_sqrt_c) {
  constexpr int WARPS_PER_BLOCK = 8;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t pixel_idx = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;

  const int64_t T_out = pad_front + T_cache + T_in;
  const int64_t H_out = H_in + pad_top + pad_bottom;
  const int64_t W_out = W_in + pad_left + pad_right;
  const int64_t total_pixels = B * T_out * H_out * W_out;
  if (pixel_idx >= total_pixels) {
    return;
  }

  int64_t rem = pixel_idx;
  const int64_t w_out = rem % W_out;
  rem /= W_out;
  const int64_t h_out = rem % H_out;
  rem /= H_out;
  const int64_t t_out = rem % T_out;
  const int64_t b = rem / T_out;

  T* out_ptr = out + pixel_idx * C;
  const int64_t h_in = h_out - pad_top;
  const int64_t w_in = w_out - pad_left;

  if (t_out < pad_front || h_in < 0 || h_in >= H_in || w_in < 0 || w_in >= W_in) {
    const T z = from_float<T>(0.0f);
    for (int64_t c = lane; c < C; c += 32) {
      out_ptr[c] = z;
    }
    return;
  }

  if (t_out < pad_front + T_cache) {
    const int64_t t_c = t_out - pad_front;
    const T* c_ptr = cache_x + b * cache_b_stride + ((t_c * H_in + h_in) * W_in + w_in) * C;
    for (int64_t c = lane; c < C; c += 32) {
      out_ptr[c] = c_ptr[c];
    }
    return;
  }

  const int64_t t_in = t_out - pad_front - T_cache;
  const T* x_ptr = x + b * x_b_stride + ((t_in * H_in + h_in) * W_in + w_in) * C;

  T* co_ptr = nullptr;
  if (cache_out != nullptr && T_cache_out > 0 && t_in >= (T_in - T_cache_out)) {
    const int64_t t_co = t_in - (T_in - T_cache_out);
    co_ptr = cache_out + (((b * T_cache_out + t_co) * H_in + h_in) * W_in + w_in) * C;
  }

  if (!apply_norm && !apply_silu) {
    for (int64_t c = lane; c < C; c += 32) {
      const T val = x_ptr[c];
      out_ptr[c] = val;
      if (co_ptr != nullptr) co_ptr[c] = val;
    }
    return;
  }

  float factor = 1.0f;
  if (apply_norm) {
    float ss = 0.0f;
    for (int64_t c = lane; c < C; c += 32) {
      const float v = to_float(x_ptr[c]);
      ss += v * v;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      ss += __shfl_xor_sync(0xffffffffu, ss, offset, 32);
    }
    factor = scale_sqrt_c / fmaxf(sqrtf(ss), eps);
  }

  for (int64_t c = lane; c < C; c += 32) {
    float y = to_float(x_ptr[c]);
    if (apply_norm) {
      y *= factor;
      if (gamma != nullptr) y *= to_float(gamma[c]);
      if (bias != nullptr) y += to_float(bias[c]);
    }
    if (apply_silu) {
      y = silu_f32(y);
    }
    const T res = from_float<T>(y);
    out_ptr[c] = res;
    if (co_ptr != nullptr) co_ptr[c] = res;
  }
}

// ============================================================================
// Kernel 1c: NCDHW layout path (1 thread per output spatial-temporal pixel)
// ============================================================================
template <typename T>
__global__ void rms_norm_silu_pad3d_ncdhw_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gamma,
    const T* __restrict__ bias,
    const T* __restrict__ cache_x,
    T* __restrict__ out,
    T* __restrict__ cache_out,
    int64_t B,
    int64_t C,
    int64_t T_in,
    int64_t H_in,
    int64_t W_in,
    int64_t T_cache,
    int64_t pad_front,
    int64_t pad_top,
    int64_t pad_bottom,
    int64_t pad_left,
    int64_t pad_right,
    int64_t T_cache_out,
    int apply_norm,
    int apply_silu,
    float eps,
    float scale_sqrt_c) {
  const int64_t T_out = pad_front + T_cache + T_in;
  const int64_t H_out = H_in + pad_top + pad_bottom;
  const int64_t W_out = W_in + pad_left + pad_right;
  const int64_t total_pixels = B * T_out * H_out * W_out;
  const int64_t pixel_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pixel_idx >= total_pixels) {
    return;
  }

  int64_t rem = pixel_idx;
  const int64_t w_out = rem % W_out;
  rem /= W_out;
  const int64_t h_out = rem % H_out;
  rem /= H_out;
  const int64_t t_out = rem % T_out;
  const int64_t b = rem / T_out;

  const int64_t out_plane = T_out * H_out * W_out;
  const int64_t out_base = (b * C) * out_plane + (t_out * H_out + h_out) * W_out + w_out;

  const int64_t h_in = h_out - pad_top;
  const int64_t w_in = w_out - pad_left;

  if (t_out < pad_front || h_in < 0 || h_in >= H_in || w_in < 0 || w_in >= W_in) {
    const T z = from_float<T>(0.0f);
    for (int64_t c = 0; c < C; ++c) {
      out[out_base + c * out_plane] = z;
    }
    return;
  }

  if (t_out < pad_front + T_cache) {
    const int64_t t_c = t_out - pad_front;
    const int64_t c_plane = T_cache * H_in * W_in;
    const int64_t c_base = (b * C) * c_plane + (t_c * H_in + h_in) * W_in + w_in;
    for (int64_t c = 0; c < C; ++c) {
      out[out_base + c * out_plane] = cache_x[c_base + c * c_plane];
    }
    return;
  }

  const int64_t t_in = t_out - pad_front - T_cache;
  const int64_t x_plane = T_in * H_in * W_in;
  const int64_t x_base = (b * C) * x_plane + (t_in * H_in + h_in) * W_in + w_in;

  const bool write_co = (cache_out != nullptr && T_cache_out > 0 && t_in >= (T_in - T_cache_out));
  const int64_t co_plane = T_cache_out * H_in * W_in;
  const int64_t t_co = t_in - (T_in - T_cache_out);
  const int64_t co_base = write_co ? ((b * C) * co_plane + (t_co * H_in + h_in) * W_in + w_in) : 0;

  float factor = 1.0f;
  if (apply_norm) {
    float ss = 0.0f;
    for (int64_t c = 0; c < C; ++c) {
      const float v = to_float(x[x_base + c * x_plane]);
      ss += v * v;
    }
    factor = scale_sqrt_c / fmaxf(sqrtf(ss), eps);
  }

  for (int64_t c = 0; c < C; ++c) {
    float y = to_float(x[x_base + c * x_plane]);
    if (apply_norm) {
      y *= factor;
      if (gamma != nullptr) y *= to_float(gamma[c]);
      if (bias != nullptr) y += to_float(bias[c]);
    }
    if (apply_silu) {
      y = silu_f32(y);
    }
    const T res = from_float<T>(y);
    out[out_base + c * out_plane] = res;
    if (write_co) {
      cache_out[co_base + c * co_plane] = res;
    }
  }
}

// ============================================================================
// Kernel 2: Fused optional temporal interleave (upsample3d) + 2x/1x nearest-exact
//           spatial upsample + spatial zero-pad in NDHWC layout.
// ============================================================================
template <typename T, int SUBWARP_SIZE>
__global__ void upsample_pad2d_ndhwc_vec8_kernel(
    const T* __restrict__ x,
    T* __restrict__ out,
    int64_t B,
    int64_t C_out,
    int64_t T_in,
    int64_t H_in,
    int64_t W_in,
    int64_t x_b_stride,
    int interleave_t,
    int scale_hw,
    int64_t pad_top,
    int64_t pad_bottom,
    int64_t pad_left,
    int64_t pad_right) {
  constexpr int SUBWARPS_PER_BLOCK = 256 / SUBWARP_SIZE;
  const int subwarp_id = threadIdx.x / SUBWARP_SIZE;
  const int lane = threadIdx.x & (SUBWARP_SIZE - 1);
  const int64_t pixel_idx = static_cast<int64_t>(blockIdx.x) * SUBWARPS_PER_BLOCK + subwarp_id;

  const int64_t T_out = interleave_t ? (T_in * 2) : T_in;
  const int64_t H_up = H_in * scale_hw;
  const int64_t W_up = W_in * scale_hw;
  const int64_t H_out = H_up + pad_top + pad_bottom;
  const int64_t W_out = W_up + pad_left + pad_right;
  const int64_t total_pixels = B * T_out * H_out * W_out;
  if (pixel_idx >= total_pixels) {
    return;
  }

  int64_t rem = pixel_idx;
  const int64_t w_out = rem % W_out;
  rem /= W_out;
  const int64_t h_out = rem % H_out;
  rem /= H_out;
  const int64_t t_out = rem % T_out;
  const int64_t b = rem / T_out;

  const int vec_count = static_cast<int>(C_out >> 3);
  uint4* out_v = reinterpret_cast<uint4*>(out + pixel_idx * C_out);

  const int64_t h_up = h_out - pad_top;
  const int64_t w_up = w_out - pad_left;

  if (h_up < 0 || h_up >= H_up || w_up < 0 || w_up >= W_up) {
    const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);
    for (int v = lane; v < vec_count; v += SUBWARP_SIZE) {
      out_v[v] = zero_v;
    }
    return;
  }

  const int64_t h_in = (scale_hw == 2) ? (h_up >> 1) : (h_up / scale_hw);
  const int64_t w_in = (scale_hw == 2) ? (w_up >> 1) : (w_up / scale_hw);
  const int64_t t_in = interleave_t ? (t_out >> 1) : t_out;
  const int64_t C_in = interleave_t ? (C_out * 2) : C_out;
  const int64_t c_off = interleave_t ? ((t_out & 1) * C_out) : 0;

  const int64_t in_offset = b * x_b_stride + ((t_in * H_in + h_in) * W_in + w_in) * C_in + c_off;
  const uint4* in_v = reinterpret_cast<const uint4*>(x + in_offset);
  for (int v = lane; v < vec_count; v += SUBWARP_SIZE) {
    out_v[v] = __ldg(&in_v[v]);
  }
}

template <typename T>
__global__ void upsample_pad2d_ndhwc_generic_kernel(
    const T* __restrict__ x,
    T* __restrict__ out,
    int64_t B,
    int64_t C_out,
    int64_t T_in,
    int64_t H_in,
    int64_t W_in,
    int64_t x_b_stride,
    int interleave_t,
    int scale_hw,
    int64_t pad_top,
    int64_t pad_bottom,
    int64_t pad_left,
    int64_t pad_right) {
  constexpr int WARPS_PER_BLOCK = 8;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t pixel_idx = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;

  const int64_t T_out = interleave_t ? (T_in * 2) : T_in;
  const int64_t H_up = H_in * scale_hw;
  const int64_t W_up = W_in * scale_hw;
  const int64_t H_out = H_up + pad_top + pad_bottom;
  const int64_t W_out = W_up + pad_left + pad_right;
  const int64_t total_pixels = B * T_out * H_out * W_out;
  if (pixel_idx >= total_pixels) {
    return;
  }

  int64_t rem = pixel_idx;
  const int64_t w_out = rem % W_out;
  rem /= W_out;
  const int64_t h_out = rem % H_out;
  rem /= H_out;
  const int64_t t_out = rem % T_out;
  const int64_t b = rem / T_out;

  T* out_ptr = out + pixel_idx * C_out;
  const int64_t h_up = h_out - pad_top;
  const int64_t w_up = w_out - pad_left;

  if (h_up < 0 || h_up >= H_up || w_up < 0 || w_up >= W_up) {
    const T z = from_float<T>(0.0f);
    for (int64_t c = lane; c < C_out; c += 32) {
      out_ptr[c] = z;
    }
    return;
  }

  const int64_t h_in = (scale_hw == 2) ? (h_up >> 1) : (h_up / scale_hw);
  const int64_t w_in = (scale_hw == 2) ? (w_up >> 1) : (w_up / scale_hw);
  const int64_t t_in = interleave_t ? (t_out >> 1) : t_out;
  const int64_t C_in = interleave_t ? (C_out * 2) : C_out;
  const int64_t c_off = interleave_t ? ((t_out & 1) * C_out) : 0;

  const T* in_ptr = x + b * x_b_stride + ((t_in * H_in + h_in) * W_in + w_in) * C_in + c_off;
  for (int64_t c = lane; c < C_out; c += 32) {
    out_ptr[c] = in_ptr[c];
  }
}

bool ptr_aligned16(const void* p) {
  return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

template <typename T>
cudaError_t launch_rms_norm_silu_pad3d_typed(
    const void* x,
    const void* gamma,
    const void* bias,
    const void* cache_x,
    void* out,
    void* cache_out,
    int64_t B,
    int64_t C,
    int64_t T_in,
    int64_t H_in,
    int64_t W_in,
    int64_t T_cache,
    int64_t pad_front,
    int64_t pad_top,
    int64_t pad_bottom,
    int64_t pad_left,
    int64_t pad_right,
    int64_t T_cache_out,
    int64_t x_b_stride,
    int64_t cache_b_stride,
    int layout,
    int apply_norm,
    int apply_silu,
    float eps,
    cudaStream_t stream) {
  const int64_t T_out = pad_front + T_cache + T_in;
  const int64_t H_out = H_in + pad_top + pad_bottom;
  const int64_t W_out = W_in + pad_left + pad_right;
  const int64_t total_pixels = B * T_out * H_out * W_out;
  if (total_pixels <= 0 || C <= 0) {
    return cudaSuccess;
  }
  const float scale_sqrt_c = std::sqrt(static_cast<float>(C));

  const auto* x_t = static_cast<const T*>(x);
  const auto* g_t = static_cast<const T*>(gamma);
  const auto* b_t = static_cast<const T*>(bias);
  const auto* cx_t = static_cast<const T*>(cache_x);
  auto* out_t = static_cast<T*>(out);
  auto* co_t = static_cast<T*>(cache_out);

  if (layout == 1) {
    constexpr int BLOCK = 256;
    const unsigned int grid = static_cast<unsigned int>((total_pixels + BLOCK - 1) / BLOCK);
    rms_norm_silu_pad3d_ncdhw_kernel<T><<<grid, BLOCK, 0, stream>>>(
        x_t, g_t, b_t, cx_t, out_t, co_t,
        B, C, T_in, H_in, W_in, T_cache,
        pad_front, pad_top, pad_bottom, pad_left, pad_right, T_cache_out,
        apply_norm, apply_silu, eps, scale_sqrt_c);
    return cudaGetLastError();
  }

  // NDHWC layout (layout == 0)
  if constexpr (sizeof(T) == 2) {
    const bool aligned = (C % 8 == 0) && (C <= 1024) &&
                         (x_b_stride % 8 == 0) && (cache_b_stride % 8 == 0) &&
                         ptr_aligned16(x) && ptr_aligned16(gamma) && ptr_aligned16(bias) &&
                         ptr_aligned16(cache_x) && ptr_aligned16(out) && ptr_aligned16(cache_out);
    if (aligned) {
      if (C <= 128) {
        constexpr int SUBWARPS = 16;  // 256 / 16
        const unsigned int grid = static_cast<unsigned int>((total_pixels + SUBWARPS - 1) / SUBWARPS);
        rms_norm_silu_pad3d_ndhwc_vec8_kernel<T, 16, 1><<<grid, 256, 0, stream>>>(
            x_t, g_t, b_t, cx_t, out_t, co_t,
            B, C, T_in, H_in, W_in, T_cache,
            pad_front, pad_top, pad_bottom, pad_left, pad_right, T_cache_out,
            x_b_stride, cache_b_stride, apply_norm, apply_silu, eps, scale_sqrt_c);
        return cudaGetLastError();
      } else if (C <= 256) {
        constexpr int SUBWARPS = 8;  // 256 / 32
        const unsigned int grid = static_cast<unsigned int>((total_pixels + SUBWARPS - 1) / SUBWARPS);
        rms_norm_silu_pad3d_ndhwc_vec8_kernel<T, 32, 1><<<grid, 256, 0, stream>>>(
            x_t, g_t, b_t, cx_t, out_t, co_t,
            B, C, T_in, H_in, W_in, T_cache,
            pad_front, pad_top, pad_bottom, pad_left, pad_right, T_cache_out,
            x_b_stride, cache_b_stride, apply_norm, apply_silu, eps, scale_sqrt_c);
        return cudaGetLastError();
      } else if (C <= 512) {
        constexpr int SUBWARPS = 8;
        const unsigned int grid = static_cast<unsigned int>((total_pixels + SUBWARPS - 1) / SUBWARPS);
        rms_norm_silu_pad3d_ndhwc_vec8_kernel<T, 32, 2><<<grid, 256, 0, stream>>>(
            x_t, g_t, b_t, cx_t, out_t, co_t,
            B, C, T_in, H_in, W_in, T_cache,
            pad_front, pad_top, pad_bottom, pad_left, pad_right, T_cache_out,
            x_b_stride, cache_b_stride, apply_norm, apply_silu, eps, scale_sqrt_c);
        return cudaGetLastError();
      } else {
        constexpr int SUBWARPS = 8;
        const unsigned int grid = static_cast<unsigned int>((total_pixels + SUBWARPS - 1) / SUBWARPS);
        rms_norm_silu_pad3d_ndhwc_vec8_kernel<T, 32, 4><<<grid, 256, 0, stream>>>(
            x_t, g_t, b_t, cx_t, out_t, co_t,
            B, C, T_in, H_in, W_in, T_cache,
            pad_front, pad_top, pad_bottom, pad_left, pad_right, T_cache_out,
            x_b_stride, cache_b_stride, apply_norm, apply_silu, eps, scale_sqrt_c);
        return cudaGetLastError();
      }
    }
  }

  constexpr int WARPS = 8;
  const unsigned int grid = static_cast<unsigned int>((total_pixels + WARPS - 1) / WARPS);
  rms_norm_silu_pad3d_ndhwc_generic_kernel<T><<<grid, 256, 0, stream>>>(
      x_t, g_t, b_t, cx_t, out_t, co_t,
      B, C, T_in, H_in, W_in, T_cache,
      pad_front, pad_top, pad_bottom, pad_left, pad_right, T_cache_out,
      x_b_stride, cache_b_stride, apply_norm, apply_silu, eps, scale_sqrt_c);
  return cudaGetLastError();
}

template <typename T>
cudaError_t launch_upsample_pad2d_ndhwc_typed(
    const void* x,
    void* out,
    int64_t B,
    int64_t C_out,
    int64_t T_in,
    int64_t H_in,
    int64_t W_in,
    int64_t x_b_stride,
    int interleave_t,
    int scale_hw,
    int64_t pad_top,
    int64_t pad_bottom,
    int64_t pad_left,
    int64_t pad_right,
    cudaStream_t stream) {
  const int64_t T_out = interleave_t ? (T_in * 2) : T_in;
  const int64_t H_out = H_in * scale_hw + pad_top + pad_bottom;
  const int64_t W_out = W_in * scale_hw + pad_left + pad_right;
  const int64_t total_pixels = B * T_out * H_out * W_out;
  if (total_pixels <= 0 || C_out <= 0) {
    return cudaSuccess;
  }

  const auto* x_t = static_cast<const T*>(x);
  auto* out_t = static_cast<T*>(out);

  if constexpr (sizeof(T) == 2) {
    const bool aligned = (C_out % 8 == 0) && (x_b_stride % 8 == 0) &&
                         ptr_aligned16(x) && ptr_aligned16(out);
    if (aligned) {
      if (C_out <= 128) {
        constexpr int SUBWARPS = 16;
        const unsigned int grid = static_cast<unsigned int>((total_pixels + SUBWARPS - 1) / SUBWARPS);
        upsample_pad2d_ndhwc_vec8_kernel<T, 16><<<grid, 256, 0, stream>>>(
            x_t, out_t, B, C_out, T_in, H_in, W_in, x_b_stride,
            interleave_t, scale_hw, pad_top, pad_bottom, pad_left, pad_right);
        return cudaGetLastError();
      } else {
        constexpr int SUBWARPS = 8;
        const unsigned int grid = static_cast<unsigned int>((total_pixels + SUBWARPS - 1) / SUBWARPS);
        upsample_pad2d_ndhwc_vec8_kernel<T, 32><<<grid, 256, 0, stream>>>(
            x_t, out_t, B, C_out, T_in, H_in, W_in, x_b_stride,
            interleave_t, scale_hw, pad_top, pad_bottom, pad_left, pad_right);
        return cudaGetLastError();
      }
    }
  }

  constexpr int WARPS = 8;
  const unsigned int grid = static_cast<unsigned int>((total_pixels + WARPS - 1) / WARPS);
  upsample_pad2d_ndhwc_generic_kernel<T><<<grid, 256, 0, stream>>>(
      x_t, out_t, B, C_out, T_in, H_in, W_in, x_b_stride,
      interleave_t, scale_hw, pad_top, pad_bottom, pad_left, pad_right);
  return cudaGetLastError();
}

}  // namespace

#ifdef _WIN32
#define WAN_EXPORT __declspec(dllexport)
#else
#define WAN_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

WAN_EXPORT int wan_rms_norm_silu_pad3d(
    const void* x,
    const void* gamma,
    const void* bias,
    const void* cache_x,
    void* out,
    void* cache_out,
    int64_t B,
    int64_t C,
    int64_t T_in,
    int64_t H_in,
    int64_t W_in,
    int64_t T_cache,
    int64_t pad_front,
    int64_t pad_top,
    int64_t pad_bottom,
    int64_t pad_left,
    int64_t pad_right,
    int64_t T_cache_out,
    int64_t x_b_stride,
    int64_t cache_b_stride,
    int dtype_code,
    int layout,
    int apply_norm,
    int apply_silu,
    float eps,
    void* stream,
    char* err,
    std::size_t err_cap) {
  if (x == nullptr || out == nullptr) {
    set_error(err, err_cap, "wan_rms_norm_silu_pad3d: null x or out pointer");
    return 1;
  }
  if (T_cache > 0 && cache_x == nullptr) {
    set_error(err, err_cap, "wan_rms_norm_silu_pad3d: T_cache > 0 but cache_x is null");
    return 1;
  }
  if (T_cache_out > T_in || T_cache_out < 0 || pad_front < 0 ||
      pad_top < 0 || pad_bottom < 0 || pad_left < 0 || pad_right < 0) {
    set_error(err, err_cap, "wan_rms_norm_silu_pad3d: invalid padding or T_cache_out");
    return 1;
  }
  if (layout != 0 && layout != 1) {
    set_error(err, err_cap, "wan_rms_norm_silu_pad3d: layout must be 0 (NDHWC) or 1 (NCDHW)");
    return 1;
  }

  auto cu_stream = static_cast<cudaStream_t>(stream);
  cudaError_t status = cudaSuccess;
  switch (dtype_code) {
    case 0:
      status = launch_rms_norm_silu_pad3d_typed<__half>(
          x, gamma, bias, cache_x, out, cache_out,
          B, C, T_in, H_in, W_in, T_cache,
          pad_front, pad_top, pad_bottom, pad_left, pad_right, T_cache_out,
          x_b_stride, cache_b_stride, layout, apply_norm, apply_silu, eps, cu_stream);
      break;
    case 1:
      status = launch_rms_norm_silu_pad3d_typed<__nv_bfloat16>(
          x, gamma, bias, cache_x, out, cache_out,
          B, C, T_in, H_in, W_in, T_cache,
          pad_front, pad_top, pad_bottom, pad_left, pad_right, T_cache_out,
          x_b_stride, cache_b_stride, layout, apply_norm, apply_silu, eps, cu_stream);
      break;
    case 2:
      status = launch_rms_norm_silu_pad3d_typed<float>(
          x, gamma, bias, cache_x, out, cache_out,
          B, C, T_in, H_in, W_in, T_cache,
          pad_front, pad_top, pad_bottom, pad_left, pad_right, T_cache_out,
          x_b_stride, cache_b_stride, layout, apply_norm, apply_silu, eps, cu_stream);
      break;
    default:
      set_error(err, err_cap, "wan_rms_norm_silu_pad3d: unsupported dtype_code (0=fp16,1=bf16,2=fp32)");
      return 1;
  }
  if (status != cudaSuccess) {
    set_cuda_error(err, err_cap, "wan_rms_norm_silu_pad3d", status);
    return 2;
  }
  return 0;
}

WAN_EXPORT int wan_upsample_pad2d_ndhwc(
    const void* x,
    void* out,
    int64_t B,
    int64_t C_out,
    int64_t T_in,
    int64_t H_in,
    int64_t W_in,
    int64_t x_b_stride,
    int interleave_t,
    int scale_hw,
    int64_t pad_top,
    int64_t pad_bottom,
    int64_t pad_left,
    int64_t pad_right,
    int dtype_code,
    void* stream,
    char* err,
    std::size_t err_cap) {
  if (x == nullptr || out == nullptr) {
    set_error(err, err_cap, "wan_upsample_pad2d_ndhwc: null x or out pointer");
    return 1;
  }
  if (scale_hw < 1 || pad_top < 0 || pad_bottom < 0 || pad_left < 0 || pad_right < 0) {
    set_error(err, err_cap, "wan_upsample_pad2d_ndhwc: invalid scale or pad");
    return 1;
  }
  auto cu_stream = static_cast<cudaStream_t>(stream);
  cudaError_t status = cudaSuccess;
  switch (dtype_code) {
    case 0:
      status = launch_upsample_pad2d_ndhwc_typed<__half>(
          x, out, B, C_out, T_in, H_in, W_in, x_b_stride,
          interleave_t, scale_hw, pad_top, pad_bottom, pad_left, pad_right, cu_stream);
      break;
    case 1:
      status = launch_upsample_pad2d_ndhwc_typed<__nv_bfloat16>(
          x, out, B, C_out, T_in, H_in, W_in, x_b_stride,
          interleave_t, scale_hw, pad_top, pad_bottom, pad_left, pad_right, cu_stream);
      break;
    case 2:
      status = launch_upsample_pad2d_ndhwc_typed<float>(
          x, out, B, C_out, T_in, H_in, W_in, x_b_stride,
          interleave_t, scale_hw, pad_top, pad_bottom, pad_left, pad_right, cu_stream);
      break;
    default:
      set_error(err, err_cap, "wan_upsample_pad2d_ndhwc: unsupported dtype_code (0=fp16,1=bf16,2=fp32)");
      return 1;
  }
  if (status != cudaSuccess) {
    set_cuda_error(err, err_cap, "wan_upsample_pad2d_ndhwc", status);
    return 2;
  }
  return 0;
}

}  // extern "C"
