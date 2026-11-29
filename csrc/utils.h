#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <memory>
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <c10/xpu/XPUFunctions.h>
#include <sycl/sycl.hpp>

#define CHECK_DEVICE(x) TORCH_CHECK(x.is_xpu(), #x " must be on XPU")
#define CHECK_CONTIGUOUS(x) \
  TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
// Xe2 2D block load/store requires the contiguous (stride==1) dimension
// to be 16-byte aligned. For the flash-attention tensors here that is
// the last dim (head_size), so we only need to check
// size(-1) * element_size % 16 == 0.
#define CHECK_STRIDE_ALIGNMENT(x)                                      \
  do {                                                                 \
    const int _es = (x).element_size();                                \
    const auto _last = (x).size(-1);                                   \
    TORCH_CHECK(                                                       \
        (x).stride(-1) == 1,                                           \
        #x " expects the last dim to be contiguous (stride==1), got ", \
        (x).stride(-1));                                               \
    TORCH_CHECK(                                                       \
        _last * _es % 16 == 0,                                         \
        #x " last dim size=",                                          \
        _last,                                                         \
        " (",                                                          \
        _last * _es,                                                   \
        " bytes) is not 16-byte aligned (element_size=",               \
        _es,                                                           \
        "). Xe2 2D block requires the contiguous dim to be 16-byte "   \
        "aligned.");                                                   \
  } while (0)

namespace vllm {
namespace xpu {

static inline sycl::queue& vllmGetQueue(at::DeviceIndex device_index = -1) {
  auto current_stream = c10::xpu::getCurrentXPUStream(device_index);
  auto& queue = current_stream.queue();
  return queue;
}

namespace syclex = sycl::ext::oneapi::experimental;

static inline syclex::architecture
get_device_architecture(at::DeviceIndex device_index = -1) {
  auto device_id =
      (device_index == -1) ? c10::xpu::current_device() : device_index;
  auto raw_device = c10::xpu::get_raw_device(device_id);
  return raw_device.get_info<syclex::info::device::architecture>();
}

static inline bool is_bmg_g21(at::DeviceIndex device_index = -1) {
  return get_device_architecture(device_index) ==
         syclex::architecture::intel_gpu_bmg_g21;
}

static inline bool is_bmg_g31(at::DeviceIndex device_index = -1) {
  return get_device_architecture(device_index) ==
         syclex::architecture::intel_gpu_bmg_g31;
}

static inline bool is_bmg(at::DeviceIndex device_index = -1) {
  return is_bmg_g21(device_index) || is_bmg_g31(device_index);
}

static inline bool is_pvc(at::DeviceIndex device_index = -1) {
  return get_device_architecture(device_index) ==
         syclex::architecture::intel_gpu_pvc;
}

static inline bool is_xe2_arch(at::DeviceIndex device_index = -1) {
  auto arch = get_device_architecture(device_index);
  return arch == syclex::architecture::intel_gpu_bmg_g21 ||
         arch == syclex::architecture::intel_gpu_bmg_g31 ||
         arch == syclex::architecture::intel_gpu_lnl_m ||
         arch == syclex::architecture::intel_gpu_pvc;
}

static inline bool is_xe3_arch(at::DeviceIndex device_index = -1) {
  auto arch = get_device_architecture(device_index);
  return arch == syclex::architecture::intel_gpu_ptl_h ||
         arch == syclex::architecture::intel_gpu_ptl_u ||
         arch == syclex::architecture::intel_gpu_wcl;
}

// Individual Xe3p parts. intel_gpu_cri only exists on CRI-enabled oneAPI
// toolchains, so is_cri() reports false when the toolchain lacks it.
static inline bool is_cri(at::DeviceIndex device_index = -1) {
#ifdef VLLM_XPU_HAS_INTEL_GPU_CRI
  return get_device_architecture(device_index) ==
         syclex::architecture::intel_gpu_cri;
#else
  (void)device_index;
  return false;
#endif
}

// intel_gpu_nvl_p landed in oneAPI ~2026; trellis/omix 2025.3 lacks it.
// CMake sets VLLM_XPU_HAS_INTEL_GPU_NVL_P when the toolchain enumerates it.
static inline bool is_nvl_p(at::DeviceIndex device_index = -1) {
#ifdef VLLM_XPU_HAS_INTEL_GPU_NVL_P
  return get_device_architecture(device_index) ==
         syclex::architecture::intel_gpu_nvl_p;
#else
  (void)device_index;
  return false;
#endif
}

// Xe3p (CRI / Nova Lake P) architecture check used to dispatch the XE3
// attention kernels. Both intel_gpu_cri and intel_gpu_nvl_p are optional
// enumerators — CMake probes the SYCL arch .def and sets
// VLLM_XPU_HAS_INTEL_GPU_{CRI,NVL_P} when present.
static inline bool is_xe3p_arch(at::DeviceIndex device_index = -1) {
#if defined(VLLM_XPU_HAS_INTEL_GPU_CRI) || defined(VLLM_XPU_HAS_INTEL_GPU_NVL_P)
  auto arch = get_device_architecture(device_index);
  return
#ifdef VLLM_XPU_HAS_INTEL_GPU_CRI
      arch == syclex::architecture::intel_gpu_cri ||
#endif
#ifdef VLLM_XPU_HAS_INTEL_GPU_NVL_P
      arch == syclex::architecture::intel_gpu_nvl_p ||
#endif
      false;
#else
  (void)device_index;
  return false;
#endif
}

// is_xe3p_arch cached per device, for host dispatch on every op call: the
// device architecture never changes.
static inline bool is_xe3p_arch_cached(at::DeviceIndex device_index = -1) {
  if (device_index == -1) device_index = c10::xpu::current_device();
  constexpr int kMaxDevices = 64;
  // 0 = unknown, 1 = not Xe3p, 2 = Xe3p.
  static std::array<std::atomic<int8_t>, kMaxDevices> cache{};
  if (device_index < 0 || device_index >= kMaxDevices)
    return is_xe3p_arch(device_index);
  int8_t state = cache[device_index].load(std::memory_order_relaxed);
  if (state == 0) {
    state = is_xe3p_arch(device_index) ? 2 : 1;
    cache[device_index].store(state, std::memory_order_relaxed);
  }
  return state == 2;
}

static inline std::optional<std::string> getEnv(const char* name) {
  if (const char* val = std::getenv(name)) return val;
  return std::nullopt;
}

// Set FORCE_XE3P_KERNEL to 1/ON/TRUE/YES/Y to bypass architecture dispatch.
static inline bool force_xe3p_kernel() {
  auto env_value = getEnv("FORCE_XE3P_KERNEL");
  if (!env_value.has_value()) return false;

  auto value = env_value.value();
  std::transform(
      value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
      });
  return value == "1" || value == "ON" || value == "TRUE" || value == "YES" ||
         value == "Y";
}

// Control whether MHC kernels use the TF32 DPAS GEMM path (split-K).
// Default: enabled (1). Set VLLM_MHC_USE_TF32=0 to force the vector path.
static inline bool mhc_use_tf32() {
  auto env_val = getEnv("VLLM_MHC_USE_TF32");
  if (env_val.has_value()) {
    return env_val.value() != "0" && env_val.value() != "false" &&
           env_val.value() != "FALSE";
  }
  return true;
}

/// Env flag: missing → ``default_on``; "0"/"false"/"off"/"no" → false; else true.
static inline bool env_flag(const char* name, bool default_on) {
  auto env_val = getEnv(name);
  if (!env_val.has_value()) return default_on;
  auto value = env_val.value();
  return !(value == "0" || value == "false" || value == "FALSE" ||
           value == "off" || value == "OFF" || value == "no" || value == "NO");
}

/// R4/R5 Int4KV feature gates.
/// TILE_FE: 0=scalar+hoist, 1=alias of 0 (default tip KEEP),
/// 2=STOP_TILE_ROW (clamped→1), 3=R5 packed needed-byte FE (opt-in).
/// PACKED_FE=1 aliases level 3. LSC/SPLITK default OFF.
static inline int fa_int4_tile_fe_level() {
  auto env_val = getEnv("VLLM_XPU_FA_INT4_TILE_FE");
  if (!env_val.has_value()) return 1;  // default tip = scalar alias
  auto const& v = env_val.value();
  if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF" ||
      v == "no" || v == "NO")
    return 0;
  if (v == "3") return 3;  // R5 Phase A packed FE
  // "2" retired (JOB8 STOP_TILE_ROW); treat as KEY-safe alias of 1.
  return 1;
}
/// True when level != 0 (legacy bool callers).
static inline bool fa_int4_tile_fe() { return fa_int4_tile_fe_level() != 0; }
/// R5 Phase A: needed-byte u32 vector FE (not full-row). Default OFF.
static inline bool fa_int4_packed_fe() {
  if (fa_int4_tile_fe_level() >= 3) return true;
  return env_flag("VLLM_XPU_FA_INT4_PACKED_FE", /*default_on=*/false);
}
static inline bool fa_int4_lsc_prefetch() {
  return env_flag("VLLM_XPU_FA_INT4_LSC_PREFETCH", /*default_on=*/false);
}
static inline bool fa_int4_splitk() {
  return env_flag("VLLM_XPU_FA_INT4_SPLITK", /*default_on=*/false);
}

template <typename T>
struct SyclTypeTrait {
  using Type = T;
};

template <>
struct SyclTypeTrait<c10::Half> {
  using Type = sycl::half;
};

template <>
struct SyclTypeTrait<c10::BFloat16> {
  using Type = sycl::ext::oneapi::bfloat16;
};

template <typename T>
struct AccumulateType {
 private:
  static constexpr bool is_narrow_float =
      std::is_same_v<T, at::Half> || std::is_same_v<T, at::BFloat16> ||
      std::is_same_v<T, c10::Float8_e4m3fn> ||
      std::is_same_v<T, c10::Float8_e5m2>;

  static constexpr bool is_integer =
      std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t> ||
      std::is_same_v<T, char> || std::is_same_v<T, int16_t> ||
      std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t>;

  static constexpr bool is_complex = std::is_same_v<T, c10::complex<float>> ||
                                     std::is_same_v<T, c10::complex<double>>;

 public:
  using type = std::conditional_t<
      is_narrow_float,
      float,
      std::conditional_t<
          std::is_floating_point_v<T>,
          T,
          std::conditional_t<
              is_integer,
              int64_t,
              std::conditional_t<is_complex, T, T>>>>;
};

template <typename T>
using acc_type = typename AccumulateType<T>::type;

// aligned vector generates vectorized load/store on XPU
template <typename scalar_t, int vec_size>
struct alignas(sizeof(scalar_t) * vec_size) aligned_vec {
  scalar_t val[vec_size];

  scalar_t& operator[](int index) { return val[index]; }

  scalar_t const& operator[](int index) const { return val[index]; }
};

// From float to float.
inline void from_float(float& dst, float src) { dst = src; }
// From float32 to float16.
inline void from_float(sycl::half& dst, float src) { dst = sycl::half(src); }
// From float32 to bfloat16.
inline void from_float(sycl::ext::oneapi::bfloat16& dst, float src) {
  dst = sycl::ext::oneapi::bfloat16(src);
}

// From float to float.
inline float to_float(float u) { return u; }
// From float16 to float32.
inline float to_float(sycl::half u) { return float(u); }
// From bfloat16 to float32.
inline float to_float(sycl::ext::oneapi::bfloat16 u) { return float(u); }

}  // namespace xpu

}  // namespace vllm
