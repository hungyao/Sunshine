/**
 * @file src/platform/linux/cuda_driver.cpp
 * @brief Pure CUDA Driver API implementation for Linux color conversion and texture management.
 *
 * Drop-in replacement for `cuda.cu` that uses `ffnvcodec/dynlink_loader.h` (`libcuda.so.1`)
 * and build-time generated PTX instead of linking `libcudart` or invoking `nvcc` on host code.
 */
// standard includes
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

// lib includes
#include <ffnvcodec/dynlink_loader.h>

// local includes
#include "cuda.h"
#include "src/platform/common.h"

using namespace std::literals;

#define SUNSHINE_STRINGVIEW_HELPER(x) x##sv
#define SUNSHINE_STRINGVIEW(x) SUNSHINE_STRINGVIEW_HELPER(x)

#define CU_DRV_CHECK(x, y) \
  if (check_cu((x), SUNSHINE_STRINGVIEW(y ": "))) \
  return -1

#define CU_DRV_CHECK_PTR(x, y) \
  if (check_cu((x), SUNSHINE_STRINGVIEW(y ": "))) \
  return nullptr

#define CU_DRV_CHECK_OPT(x, y) \
  if (check_cu((x), SUNSHINE_STRINGVIEW(y ": "))) \
  return std::nullopt

#define CU_DRV_CHECK_IGNORE(x, y) \
  check_cu((x), SUNSHINE_STRINGVIEW(y ": "))

namespace cuda {
  void pass_error(const std::string_view &sv, const char *name, const char *description);

  namespace {
    static_assert(sizeof(CUdeviceptr) == sizeof(void *), "CUdeviceptr must fit in void*");

    constexpr auto INVALID_TEXTURE = std::numeric_limits<cudaTextureObject_t>::max();
    constexpr auto CU_DEV_ATTR_MAX_THREADS_PER_BLOCK = static_cast<CUdevice_attribute>(1);
    constexpr auto CU_DEV_ATTR_MAX_THREADS_PER_MP = static_cast<CUdevice_attribute>(39);
    constexpr auto CU_DEV_ATTR_MAX_BLOCKS_PER_MP = static_cast<CUdevice_attribute>(106);

    // Embedded null-terminated PTX generated at build time from cuda_kernels.cu
    constexpr char kCudaKernelsPtx[] =
#include "cuda_kernels/cuda_kernels.ptx.inc"
      ;

    template<class T>
    inline T div_align(T l, T r) {
      return (l + r - 1) / r;
    }

    inline const CudaFunctions *get_cu() {
      const auto *cu = driver_functions();
      if (!cu) {
        if (init() != 0) {
          return nullptr;
        }
        cu = driver_functions();
      }
      return cu;
    }

    inline int check_cu(CUresult result, const std::string_view &sv) {
      if (result != CUDA_SUCCESS) {
        const char *name = "Unknown CUDA error";
        const char *description = "No error description available";
        if (const auto *cu = driver_functions()) {
          const char *looked_up_name = nullptr;
          const char *looked_up_desc = nullptr;
          if (cu->cuGetErrorName(result, &looked_up_name) == CUDA_SUCCESS && looked_up_name) {
            name = looked_up_name;
          }
          if (cu->cuGetErrorString(result, &looked_up_desc) == CUDA_SUCCESS && looked_up_desc) {
            description = looked_up_desc;
          }
        }
        pass_error(sv, name, description);
        return -1;
      }
      return 0;
    }

    /**
     * @brief Ensure the current thread has a bound CUDA context, matching libcudart's implicit primary context behavior.
     *
     * NvFBC requires a CUDA context bound on the capture thread prior to NvFBCToCudaSetUp(),
     * and FFmpeg uses AV_CUDA_USE_PRIMARY_CONTEXT on device 0.
     */
    CUcontext ensure_primary_context() {
      const auto *cu = get_cu();
      if (!cu) {
        return nullptr;
      }

      CUcontext ctx = nullptr;
      if (check_cu(cu->cuCtxGetCurrent(&ctx), "Couldn't get current CUDA context: "sv)) {
        return nullptr;
      }
      if (ctx) {
        return ctx;
      }

      static std::mutex primary_ctx_mutex;
      static CUcontext primary_ctx = nullptr;
      {
        std::scoped_lock lock {primary_ctx_mutex};
        if (!primary_ctx) {
          CUdevice device = 0;
          if (check_cu(cu->cuDeviceGet(&device, 0), "Couldn't get CUDA device 0: "sv)) {
            return nullptr;
          }
          if (check_cu(cu->cuDevicePrimaryCtxRetain(&primary_ctx, device), "Couldn't retain primary CUDA context: "sv)) {
            return nullptr;
          }
        }
      }

      if (check_cu(cu->cuCtxPushCurrent(primary_ctx), "Couldn't bind primary CUDA context: "sv)) {
        return nullptr;
      }

      return primary_ctx;
    }

    struct kernel_module_t {
      CUcontext ctx = nullptr;
      CUmodule module = nullptr;
      CUfunction rgba_to_nv12 = nullptr;
      CUfunction rgba_to_yuv444 = nullptr;
    };

    const kernel_module_t *get_kernels(CUcontext ctx) {
      const auto *cu = get_cu();
      if (!cu || !ctx) {
        return nullptr;
      }

      static std::mutex module_mutex;
      static kernel_module_t loaded {};
      std::scoped_lock lock {module_mutex};

      if (loaded.ctx == ctx && loaded.rgba_to_nv12 && loaded.rgba_to_yuv444) {
        return &loaded;
      }

      CUmodule mod = nullptr;
      auto load_status = cu->cuModuleLoadData(&mod, kCudaKernelsPtx);
      if (load_status != CUDA_SUCCESS) {
        // Attempt JIT link with an error log buffer so any PTX diagnostic is logged clearly.
        std::array<char, 4096> error_log {};
        std::size_t error_log_size = error_log.size();
        CUjit_option options[] = {
          CU_JIT_ERROR_LOG_BUFFER,
          CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        };
        void *option_values[] = {
          error_log.data(),
          reinterpret_cast<void *>(error_log_size),
        };
        CUlinkState link_state = nullptr;
        if (cu->cuLinkCreate(2, options, option_values, &link_state) == CUDA_SUCCESS) {
          cu->cuLinkAddData(
            link_state,
            CU_JIT_INPUT_PTX,
            const_cast<char *>(kCudaKernelsPtx),
            sizeof(kCudaKernelsPtx) - 1,
            "cuda_kernels.ptx",
            0,
            nullptr,
            nullptr
          );
          cu->cuLinkDestroy(link_state);
          if (error_log[0] != '\0') {
            pass_error("CUDA PTX JIT log: "sv, "PTXJIT", error_log.data());
          }
        }
        check_cu(load_status, "Couldn't load CUDA PTX module: "sv);
        return nullptr;
      }

      CUfunction fn_nv12 = nullptr;
      if (check_cu(cu->cuModuleGetFunction(&fn_nv12, mod, "RGBA_to_NV12"), "Couldn't resolve RGBA_to_NV12 kernel: "sv)) {
        cu->cuModuleUnload(mod);
        return nullptr;
      }

      CUfunction fn_yuv444 = nullptr;
      if (check_cu(cu->cuModuleGetFunction(&fn_yuv444, mod, "RGBA_to_YUV444"), "Couldn't resolve RGBA_to_YUV444 kernel: "sv)) {
        cu->cuModuleUnload(mod);
        return nullptr;
      }

      loaded.ctx = ctx;
      loaded.module = mod;
      loaded.rgba_to_nv12 = fn_nv12;
      loaded.rgba_to_yuv444 = fn_yuv444;
      return &loaded;
    }

    template<class T>
    ptr_t make_ptr() {
      if (!ensure_primary_context()) {
        return nullptr;
      }
      const auto *cu = get_cu();
      CUdeviceptr p = 0;
      CU_DRV_CHECK_PTR(cu->cuMemAlloc(&p, sizeof(T)), "Couldn't allocate color matrix");
      return ptr_t {reinterpret_cast<void *>(p)};
    }
  }  // namespace

  void freeCudaPtr_t::operator()(void *ptr) {
    if (!ptr) {
      return;
    }
    if (!ensure_primary_context()) {
      return;
    }
    CU_DRV_CHECK_IGNORE(get_cu()->cuMemFree(reinterpret_cast<CUdeviceptr>(ptr)), "Couldn't free cuda device pointer");
  }

  void freeCudaStream_t::operator()(cudaStream_t ptr) {
    if (!ptr) {
      return;
    }
    if (!ensure_primary_context()) {
      return;
    }
    CU_DRV_CHECK_IGNORE(get_cu()->cuStreamDestroy(ptr), "Couldn't free cuda stream");
  }

  stream_t make_stream(int flags) {
    if (!ensure_primary_context()) {
      return nullptr;
    }
    CUstream stream = nullptr;
    CU_DRV_CHECK_PTR(get_cu()->cuStreamCreate(&stream, static_cast<unsigned int>(flags)), "Couldn't create cuda stream");
    return stream_t {stream};
  }

  int tex_t::copy(std::uint8_t *src, int height, int pitch) {
    if (!ensure_primary_context()) {
      return -1;
    }
    CUDA_MEMCPY2D cpy {};
    cpy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    cpy.srcDevice = reinterpret_cast<CUdeviceptr>(src);
    cpy.srcPitch = static_cast<std::size_t>(pitch);
    cpy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    cpy.dstArray = reinterpret_cast<CUarray>(array);
    cpy.WidthInBytes = static_cast<std::size_t>(pitch);
    cpy.Height = static_cast<std::size_t>(height);

    CU_DRV_CHECK(get_cu()->cuMemcpy2D(&cpy), "Couldn't copy to cuda array from deviceptr");
    return 0;
  }

  std::optional<tex_t> tex_t::make(int height, int pitch) {
    tex_t tex;

    if (height <= 0 || pitch <= 0 || pitch % 4 != 0) {
      return std::nullopt;
    }

    if (!ensure_primary_context()) {
      return std::nullopt;
    }
    const auto *cu = get_cu();

    CUDA_ARRAY_DESCRIPTOR arr_desc {};
    arr_desc.Width = static_cast<std::size_t>(pitch / 4);
    arr_desc.Height = static_cast<std::size_t>(height);
    arr_desc.Format = CU_AD_FORMAT_UNSIGNED_INT8;
    arr_desc.NumChannels = 4;

    CUarray arr = nullptr;
    CU_DRV_CHECK_OPT(cu->cuArrayCreate(&arr, &arr_desc), "Couldn't allocate cuda array");
    tex.array = reinterpret_cast<cudaArray_t>(arr);

    CUDA_RESOURCE_DESC res {};
    res.resType = CU_RESOURCE_TYPE_ARRAY;
    res.res.array.hArray = arr;

    CUDA_TEXTURE_DESC desc {};
    desc.addressMode[0] = CU_TR_ADDRESS_MODE_CLAMP;
    desc.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
    desc.addressMode[2] = CU_TR_ADDRESS_MODE_CLAMP;
    desc.filterMode = CU_TR_FILTER_MODE_POINT;
    desc.flags = 0;  // Normalized float read mode, unnormalized float coordinates

    CU_DRV_CHECK_OPT(cu->cuTexObjectCreate(&tex.texture.point, &res, &desc, nullptr), "Couldn't create cuda texture that uses point interpolation");

    desc.filterMode = CU_TR_FILTER_MODE_LINEAR;

    CU_DRV_CHECK_OPT(cu->cuTexObjectCreate(&tex.texture.linear, &res, &desc, nullptr), "Couldn't create cuda texture that uses linear interpolation");

    return tex;
  }

  tex_t::tex_t():
      array {},
      texture {INVALID_TEXTURE, INVALID_TEXTURE} {
  }

  tex_t::tex_t(tex_t &&other) noexcept:
      array {other.array},
      texture {other.texture} {
    other.array = nullptr;
    other.texture.point = INVALID_TEXTURE;
    other.texture.linear = INVALID_TEXTURE;
  }

  tex_t &tex_t::operator=(tex_t &&other) noexcept {
    std::swap(array, other.array);
    std::swap(texture, other.texture);
    return *this;
  }

  tex_t::~tex_t() {
    if (texture.point == INVALID_TEXTURE && texture.linear == INVALID_TEXTURE && !array) {
      return;
    }

    if (!ensure_primary_context()) {
      return;
    }
    const auto *cu = get_cu();

    if (texture.point != INVALID_TEXTURE) {
      CU_DRV_CHECK_IGNORE(cu->cuTexObjectDestroy(texture.point), "Couldn't deallocate cuda texture that uses point interpolation");
      texture.point = INVALID_TEXTURE;
    }

    if (texture.linear != INVALID_TEXTURE) {
      CU_DRV_CHECK_IGNORE(cu->cuTexObjectDestroy(texture.linear), "Couldn't deallocate cuda texture that uses linear interpolation");
      texture.linear = INVALID_TEXTURE;
    }

    if (array) {
      CU_DRV_CHECK_IGNORE(cu->cuArrayDestroy(reinterpret_cast<CUarray>(array)), "Couldn't deallocate cuda array");
      array = nullptr;
    }
  }

  sws_t::sws_t(int in_width, int in_height, int out_width, int out_height, int pitch, int threadsPerBlock, ptr_t &&color_matrix):
      color_matrix {std::move(color_matrix)},
      threadsPerBlock {threadsPerBlock} {
    viewport = make_viewport(in_width, in_height, out_width, out_height, scale);
  }

  std::optional<sws_t> sws_t::make(int in_width, int in_height, int out_width, int out_height, int pitch) {
    auto ctx = ensure_primary_context();
    if (!ctx) {
      return std::nullopt;
    }
    const auto *cu = get_cu();

    // Preload PTX module eagerly so any JIT/PTX failure is detected at setup time.
    if (!get_kernels(ctx)) {
      return std::nullopt;
    }

    CUdevice device = 0;
    CU_DRV_CHECK_OPT(cu->cuCtxGetDevice(&device), "Couldn't get cuda device");

    int max_threads_per_block = 512;
    cu->cuDeviceGetAttribute(&max_threads_per_block, CU_DEV_ATTR_MAX_THREADS_PER_BLOCK, device);

    int max_threads_per_mp = 0;
    int max_blocks_per_mp = 0;
    int threads_per_block = 128;
    if (cu->cuDeviceGetAttribute(&max_threads_per_mp, CU_DEV_ATTR_MAX_THREADS_PER_MP, device) == CUDA_SUCCESS &&
        cu->cuDeviceGetAttribute(&max_blocks_per_mp, CU_DEV_ATTR_MAX_BLOCKS_PER_MP, device) == CUDA_SUCCESS &&
        max_blocks_per_mp > 0 && max_threads_per_mp > 0) {
      threads_per_block = max_threads_per_mp / max_blocks_per_mp;
    }
    threads_per_block = std::clamp(threads_per_block, 32, std::max(32, max_threads_per_block));

    auto ptr = make_ptr<video::color_t>();
    if (!ptr) {
      return std::nullopt;
    }

    return std::make_optional<sws_t>(in_width, in_height, out_width, out_height, pitch, threads_per_block, std::move(ptr));
  }

  int sws_t::convert_nv12(std::uint8_t *Y, std::uint8_t *UV, std::uint32_t pitchY, std::uint32_t pitchUV, cudaTextureObject_t texture, stream_t::pointer stream) {
    return convert_nv12(Y, UV, pitchY, pitchUV, texture, stream, viewport);
  }

  int sws_t::convert_nv12(std::uint8_t *Y, std::uint8_t *UV, std::uint32_t pitchY, std::uint32_t pitchUV, cudaTextureObject_t texture, stream_t::pointer stream, const viewport_t &vp) {
    int threadsX = vp.width / 2;
    int threadsY = vp.height / 2;
    if (threadsX <= 0 || threadsY <= 0) {
      return 0;
    }

    auto ctx = ensure_primary_context();
    const auto *kernels = get_kernels(ctx);
    if (!kernels) {
      return -1;
    }

    CUtexObject tex = texture;
    auto dst_y = reinterpret_cast<CUdeviceptr>(Y);
    auto dst_uv = reinterpret_cast<CUdeviceptr>(UV);
    std::uint32_t p_y = pitchY;
    std::uint32_t p_uv = pitchUV;
    float sc = scale;
    int vp_w = vp.width;
    int vp_h = vp.height;
    int vp_ox = vp.offsetX;
    int vp_oy = vp.offsetY;
    auto cm = reinterpret_cast<CUdeviceptr>(color_matrix.get());

    void *params[] = {
      &tex,
      &dst_y,
      &dst_uv,
      &p_y,
      &p_uv,
      &sc,
      &vp_w,
      &vp_h,
      &vp_ox,
      &vp_oy,
      &cm,
    };

    const unsigned int grid_x = static_cast<unsigned int>(div_align(threadsX, threadsPerBlock));
    const unsigned int grid_y = static_cast<unsigned int>(threadsY);

    return CU_DRV_CHECK_IGNORE(
      get_cu()->cuLaunchKernel(
        kernels->rgba_to_nv12,
        grid_x,
        grid_y,
        1,
        static_cast<unsigned int>(threadsPerBlock),
        1,
        1,
        0,
        stream,
        params,
        nullptr
      ),
      "RGBA_to_NV12 failed"
    );
  }

  int sws_t::convert_yuv444(std::uint8_t *Y, std::uint8_t *U, std::uint8_t *V, std::uint32_t pitch, cudaTextureObject_t texture, stream_t::pointer stream) {
    return convert_yuv444(Y, U, V, pitch, texture, stream, viewport);
  }

  int sws_t::convert_yuv444(std::uint8_t *Y, std::uint8_t *U, std::uint8_t *V, std::uint32_t pitch, cudaTextureObject_t texture, stream_t::pointer stream, const viewport_t &vp) {
    int threadsX = vp.width;
    int threadsY = vp.height;
    if (threadsX <= 0 || threadsY <= 0) {
      return 0;
    }

    auto ctx = ensure_primary_context();
    const auto *kernels = get_kernels(ctx);
    if (!kernels) {
      return -1;
    }

    CUtexObject tex = texture;
    auto dst_y = reinterpret_cast<CUdeviceptr>(Y);
    auto dst_u = reinterpret_cast<CUdeviceptr>(U);
    auto dst_v = reinterpret_cast<CUdeviceptr>(V);
    std::uint32_t p_y = pitch;
    float sc = scale;
    int vp_w = vp.width;
    int vp_h = vp.height;
    int vp_ox = vp.offsetX;
    int vp_oy = vp.offsetY;
    auto cm = reinterpret_cast<CUdeviceptr>(color_matrix.get());

    void *params[] = {
      &tex,
      &dst_y,
      &dst_u,
      &dst_v,
      &p_y,
      &sc,
      &vp_w,
      &vp_h,
      &vp_ox,
      &vp_oy,
      &cm,
    };

    const unsigned int grid_x = static_cast<unsigned int>(div_align(threadsX, threadsPerBlock));
    const unsigned int grid_y = static_cast<unsigned int>(threadsY);

    return CU_DRV_CHECK_IGNORE(
      get_cu()->cuLaunchKernel(
        kernels->rgba_to_yuv444,
        grid_x,
        grid_y,
        1,
        static_cast<unsigned int>(threadsPerBlock),
        1,
        1,
        0,
        stream,
        params,
        nullptr
      ),
      "RGBA_to_YUV444 failed"
    );
  }

  void sws_t::apply_colorspace(const video::sunshine_colorspace_t &colorspace) {
    if (!ensure_primary_context()) {
      return;
    }
    auto color_p = video::color_vectors_from_colorspace(colorspace, true);
    CU_DRV_CHECK_IGNORE(
      get_cu()->cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(color_matrix.get()), color_p, sizeof(video::color_t)),
      "Couldn't copy color matrix to cuda"
    );
  }

  int sws_t::load_ram(platf::img_t &img, cudaArray_t array) {
    if (!ensure_primary_context()) {
      return -1;
    }
    CUDA_MEMCPY2D cpy {};
    cpy.srcMemoryType = CU_MEMORYTYPE_HOST;
    cpy.srcHost = img.data;
    cpy.srcPitch = static_cast<std::size_t>(img.row_pitch);
    cpy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    cpy.dstArray = reinterpret_cast<CUarray>(array);
    cpy.WidthInBytes = static_cast<std::size_t>(img.width) * static_cast<std::size_t>(img.pixel_pitch);
    cpy.Height = static_cast<std::size_t>(img.height);

    return CU_DRV_CHECK_IGNORE(get_cu()->cuMemcpy2D(&cpy), "Couldn't copy to cuda array");
  }

#ifdef SUNSHINE_TESTS
  namespace test {
    bool has_device() {
      const auto *cu = get_cu();
      if (!cu) {
        return false;
      }
      int count = 0;
      return cu->cuDeviceGetCount(&count) == CUDA_SUCCESS && count > 0;
    }

    std::optional<std::array<std::size_t, 2>> texture_extent(int height, int pitch) {
      auto tex = tex_t::make(height, pitch);
      if (!tex) {
        return std::nullopt;
      }

      CUDA_ARRAY3D_DESCRIPTOR desc {};
      CU_DRV_CHECK_OPT(get_cu()->cuArray3DGetDescriptor(&desc, reinterpret_cast<CUarray>(tex->array)), "Couldn't query CUDA array extent");
      return std::array {desc.Width, desc.Height};
    }

    std::optional<nv12_planes_t> convert_to_nv12(const std::vector<std::uint8_t> &bgra, int width, int height, const video::sunshine_colorspace_t &colorspace) {
      const int pitch = width * 4;
      if (width <= 0 || height <= 0 || width % 2 != 0 || height % 2 != 0 || bgra.size() != static_cast<std::size_t>(pitch) * height) {
        return std::nullopt;
      }

      auto tex = tex_t::make(height, pitch);
      auto sws = sws_t::make(width, height, width, height, pitch);
      if (!tex || !sws) {
        return std::nullopt;
      }
      sws->apply_colorspace(colorspace);

      CUDA_MEMCPY2D cpy {};
      cpy.srcMemoryType = CU_MEMORYTYPE_HOST;
      cpy.srcHost = bgra.data();
      cpy.srcPitch = static_cast<std::size_t>(pitch);
      cpy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
      cpy.dstArray = reinterpret_cast<CUarray>(tex->array);
      cpy.WidthInBytes = static_cast<std::size_t>(pitch);
      cpy.Height = static_cast<std::size_t>(height);
      CU_DRV_CHECK_OPT(get_cu()->cuMemcpy2D(&cpy), "Couldn't copy test frame to cuda array");

      nv12_planes_t planes {
        std::vector<std::uint8_t>(static_cast<std::size_t>(width) * height),
        std::vector<std::uint8_t>(static_cast<std::size_t>(width) * height / 2),
      };

      CUdeviceptr luma_dev = 0;
      CU_DRV_CHECK_OPT(get_cu()->cuMemAlloc(&luma_dev, planes.y.size()), "Couldn't allocate test luma plane");
      ptr_t luma {reinterpret_cast<void *>(luma_dev)};

      CUdeviceptr chroma_dev = 0;
      CU_DRV_CHECK_OPT(get_cu()->cuMemAlloc(&chroma_dev, planes.uv.size()), "Couldn't allocate test chroma plane");
      ptr_t chroma {reinterpret_cast<void *>(chroma_dev)};

      if (sws->convert_nv12(reinterpret_cast<std::uint8_t *>(luma_dev), reinterpret_cast<std::uint8_t *>(chroma_dev), width, width, tex->texture.point, nullptr)) {
        return std::nullopt;
      }

      CU_DRV_CHECK_OPT(get_cu()->cuMemcpyDtoH(planes.y.data(), luma_dev, planes.y.size()), "Couldn't copy test luma plane");
      CU_DRV_CHECK_OPT(get_cu()->cuMemcpyDtoH(planes.uv.data(), chroma_dev, planes.uv.size()), "Couldn't copy test chroma plane");

      return planes;
    }
  }  // namespace test
#endif

}  // namespace cuda
