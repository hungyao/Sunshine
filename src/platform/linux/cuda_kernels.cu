/**
 * @file src/platform/linux/cuda_kernels.cu
 * @brief Device-only CUDA color conversion kernels compiled to PTX.
 *
 * Compiles with either `nvcc --ptx` or `clang++ -x cuda --cuda-device-only --nocudalib --nocudainc`.
 */
// standard includes
#include <cstddef>
#include <cstdint>

#if defined(__clang__) && defined(__CUDA__) && !defined(__CUDACC__)
  #define __global__ __attribute__((global))
  #define __device__ __attribute__((device))
  #define __host__ __attribute__((host))

  using cudaTextureObject_t = unsigned long long;

  struct alignas(8) float2 {
    float x;
    float y;
  };

  struct float3 {
    float x;
    float y;
    float z;
  };

  struct alignas(16) float4 {
    float x;
    float y;
    float z;
    float w;
  };

  __device__ inline float2 make_float2(float x, float y) {
    return {x, y};
  }

  __device__ inline float3 make_float3(float x, float y, float z) {
    return {x, y, z};
  }

  __device__ inline float3 make_float3(float4 v) {
    return {v.x, v.y, v.z};
  }

  __device__ inline float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
  }

  __device__ inline int tid_x() {
    return __nvvm_read_ptx_sreg_tid_x();
  }

  __device__ inline int tid_y() {
    return __nvvm_read_ptx_sreg_tid_y();
  }

  __device__ inline int ntid_x() {
    return __nvvm_read_ptx_sreg_ntid_x();
  }

  __device__ inline int ntid_y() {
    return __nvvm_read_ptx_sreg_ntid_y();
  }

  __device__ inline int ctaid_x() {
    return __nvvm_read_ptx_sreg_ctaid_x();
  }

  __device__ inline int ctaid_y() {
    return __nvvm_read_ptx_sreg_ctaid_y();
  }

  __device__ inline float4 sample_tex2d_float4(cudaTextureObject_t tex, float x, float y) {
    float4 res;
    asm("tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}];"
        : "=f"(res.x), "=f"(res.y), "=f"(res.z), "=f"(res.w)
        : "l"(tex), "f"(x), "f"(y));
    return res;
  }
#else
  #include <helper_math.h>

  __device__ inline int tid_x() {
    return threadIdx.x;
  }

  __device__ inline int tid_y() {
    return threadIdx.y;
  }

  __device__ inline int ntid_x() {
    return blockDim.x;
  }

  __device__ inline int ntid_y() {
    return blockDim.y;
  }

  __device__ inline int ctaid_x() {
    return blockIdx.x;
  }

  __device__ inline int ctaid_y() {
    return blockIdx.y;
  }

  __device__ inline float4 sample_tex2d_float4(cudaTextureObject_t tex, float x, float y) {
    return tex2D<float4>(tex, x, y);
  }
#endif

// local includes
#include "cuda_color.h"

namespace {
  struct alignas(16) cuda_color_t {
    float4 color_vec_y;
    float4 color_vec_u;
    float4 color_vec_v;
    float2 range_y;
    float2 range_uv;
  };

  __device__ inline float3 bgra_to_rgb(float4 vec) {
    return make_float3(vec.z, vec.y, vec.x);
  }

  __device__ inline float2 calcUV(float3 pixel, const cuda_color_t *const color_matrix) {
    float4 vec_u = color_matrix->color_vec_u;
    float4 vec_v = color_matrix->color_vec_v;

    float u = dot(pixel, make_float3(vec_u)) + vec_u.w;
    float v = dot(pixel, make_float3(vec_v)) + vec_v.w;

    u = u * color_matrix->range_uv.x + color_matrix->range_uv.y;
    v = v * color_matrix->range_uv.x + color_matrix->range_uv.y;

    return make_float2(u, v);
  }

  __device__ inline float calcY(float3 pixel, const cuda_color_t *const color_matrix) {
    float4 vec_y = color_matrix->color_vec_y;

    return (dot(pixel, make_float3(vec_y)) + vec_y.w) * color_matrix->range_y.x + color_matrix->range_y.y;
  }

  __device__ inline float calcU(float3 pixel, const cuda_color_t *const color_matrix) {
    float4 vec_u = color_matrix->color_vec_u;

    return (dot(pixel, make_float3(vec_u)) + vec_u.w) * color_matrix->range_uv.x + color_matrix->range_uv.y;
  }

  __device__ inline float calcV(float3 pixel, const cuda_color_t *const color_matrix) {
    float4 vec_v = color_matrix->color_vec_v;

    return (dot(pixel, make_float3(vec_v)) + vec_v.w) * color_matrix->range_uv.x + color_matrix->range_uv.y;
  }
}  // namespace

extern "C" __global__ void RGBA_to_NV12(
  cudaTextureObject_t srcImage,
  std::uint8_t *dstY,
  std::uint8_t *dstUV,
  std::uint32_t dstPitchY,
  std::uint32_t dstPitchUV,
  float scale,
  int viewportWidth,
  int viewportHeight,
  int viewportOffsetX,
  int viewportOffsetY,
  const cuda_color_t *const color_matrix
) {
  int idX = (tid_x() + ntid_x() * ctaid_x()) * 2;
  int idY = (tid_y() + ntid_y() * ctaid_y()) * 2;

  if (idX >= viewportWidth) {
    return;
  }
  if (idY >= viewportHeight) {
    return;
  }

  float x = idX * scale;
  float y = idY * scale;

  idX += viewportOffsetX;
  idY += viewportOffsetY;

  std::uint8_t *dstY0 = dstY + idX + static_cast<std::size_t>(idY) * dstPitchY;
  std::uint8_t *dstY1 = dstY + idX + static_cast<std::size_t>(idY + 1) * dstPitchY;
  dstUV = dstUV + idX + static_cast<std::size_t>(idY / 2) * dstPitchUV;

  float3 rgb_lt = bgra_to_rgb(sample_tex2d_float4(srcImage, x, y));
  float3 rgb_rt = bgra_to_rgb(sample_tex2d_float4(srcImage, x + scale, y));
  float3 rgb_lb = bgra_to_rgb(sample_tex2d_float4(srcImage, x, y + scale));
  float3 rgb_rb = bgra_to_rgb(sample_tex2d_float4(srcImage, x + scale, y + scale));

  float2 uv_lt = calcUV(rgb_lt, color_matrix);
  float2 uv_rt = calcUV(rgb_rt, color_matrix);
  float2 uv_lb = calcUV(rgb_lb, color_matrix);
  float2 uv_rb = calcUV(rgb_rb, color_matrix);

  dstUV[0] = cuda::nv12_chroma_sample(uv_lt.x, uv_rt.x, uv_lb.x, uv_rb.x);
  dstUV[1] = cuda::nv12_chroma_sample(uv_lt.y, uv_rt.y, uv_lb.y, uv_rb.y);
  dstY0[0] = cuda::nv12_luma_sample(calcY(rgb_lt, color_matrix));
  dstY0[1] = cuda::nv12_luma_sample(calcY(rgb_rt, color_matrix));
  dstY1[0] = cuda::nv12_luma_sample(calcY(rgb_lb, color_matrix));
  dstY1[1] = cuda::nv12_luma_sample(calcY(rgb_rb, color_matrix));
}

extern "C" __global__ void RGBA_to_YUV444(
  cudaTextureObject_t srcImage,
  std::uint8_t *dstY,
  std::uint8_t *dstU,
  std::uint8_t *dstV,
  std::uint32_t dstPitchY,
  float scale,
  int viewportWidth,
  int viewportHeight,
  int viewportOffsetX,
  int viewportOffsetY,
  const cuda_color_t *const color_matrix
) {
  int idX = tid_x() + ntid_x() * ctaid_x();
  int idY = tid_y() + ntid_y() * ctaid_y();

  if (idX >= viewportWidth) {
    return;
  }
  if (idY >= viewportHeight) {
    return;
  }

  float x = idX * scale;
  float y = idY * scale;

  idX += viewportOffsetX;
  idY += viewportOffsetY;

  const auto offset = static_cast<std::size_t>(idX) + static_cast<std::size_t>(idY) * dstPitchY;
  dstY += offset;
  dstU += offset;
  dstV += offset;

  float3 rgb = bgra_to_rgb(sample_tex2d_float4(srcImage, x, y));

  dstY[0] = cuda::clamp_to_uint8(calcY(rgb, color_matrix) * 255.0f);
  dstU[0] = cuda::clamp_to_uint8(calcU(rgb, color_matrix) * 255.0f);
  dstV[0] = cuda::clamp_to_uint8(calcV(rgb, color_matrix) * 255.0f);
}
