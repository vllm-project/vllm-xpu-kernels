#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>
#include <type_traits>
#include <utility>

// Central SYCL kernel submission layer.
//
// Every kernel launch in this project should go through
// vllm::xpu::sycl_kernel_submit() instead of calling queue::submit(),
// handler::parallel_for() or the enqueue-functions entry points directly.
// Funnelling all launches through one header means the submission mechanism
// can be changed project-wide in a single place: today that is
// sycl_ext_oneapi_enqueue_functions (handler-free nd_launch), tomorrow it may
// be free function kernels, a profiling wrapper, or a graph recorder.
//
// Backend selection:
//   VLLM_XPU_USE_ENQUEUE_FUNCTIONS=1  handler-free nd_launch / parallel_for
//   VLLM_XPU_USE_ENQUEUE_FUNCTIONS=0  classic queue::submit + parallel_for
// It defaults to the extension when the toolchain advertises it, and can be
// forced either way from the build system for A/B comparison.

#if !defined(VLLM_XPU_USE_ENQUEUE_FUNCTIONS)
  #if defined(SYCL_EXT_ONEAPI_ENQUEUE_FUNCTIONS)
    #define VLLM_XPU_USE_ENQUEUE_FUNCTIONS 1
  #else
    #define VLLM_XPU_USE_ENQUEUE_FUNCTIONS 0
  #endif
#endif

// A kernel launched with any kernel property can no longer rely on the
// [[sycl::reqd_sub_group_size(N)]] attribute: the compiler warns that the
// attribute is ignorable once properties are present. Every scratch kernel is
// launched with properties, so it must state its sub-group size this way
// instead. The generated device code is identical.
#define VLLM_SUB_GROUP_SIZE_PROP(N) \
  sycl::ext::oneapi::experimental::sub_group_size<(N)>

namespace vllm {
namespace xpu {

namespace syclext = sycl::ext::oneapi;
namespace syclexp = sycl::ext::oneapi::experimental;

// Tag for kernels that need command-group-scoped setup, the usual case being
// a sycl::local_accessor for shared local memory. Such kernels cannot be
// launched handler-free, so derive the functor from this tag and give it
//
//   void sycl_ker_config_convention(sycl::handler& cgh);
//
// sycl_kernel_submit() then routes it through queue::submit() while leaving
// every other kernel on the cheaper handler-free path. Keeping these kernels
// on the same entry point means they can be moved to
// work_group_scratch_memory later without touching the call sites.
struct SyclKernelConfigConvention {};

// Tag for kernels whose only command-group need is dynamically sized shared
// local memory. Derive the functor from this tag and give it
//
//   size_t sycl_ker_scratch_bytes() const;
//
// then read the memory inside operator() with vllm::xpu::scratch_ptr<T>().
// Unlike SyclKernelConfigConvention these kernels still launch handler-free:
// work-group scratch is a launch property, not an accessor, so no
// queue::submit() round trip is required. Prefer this tag over
// SyclKernelConfigConvention whenever a kernel only needs local_accessor.
struct SyclKernelScratchConvention {};

// Base address of this work-group's scratch memory, offset by byte_offset.
// Only callable from inside a kernel launched with
// SyclKernelScratchConvention. Use ScratchPlan to lay out several arrays in
// the one scratch block so host sizing and device offsets cannot drift.
template <typename T>
inline T* scratch_ptr(size_t byte_offset = 0) {
  return reinterpret_cast<T*>(
      static_cast<char*>(syclexp::get_work_group_scratch_memory()) +
      byte_offset);
}

// Bump allocator that assigns byte offsets within a scratch block. Run the
// same sequence of add<T>(n) calls when reporting sycl_ker_scratch_bytes()
// and when deriving pointers in operator(), so both agree on the layout.
class ScratchPlan {
 public:
  template <typename T>
  constexpr size_t add(size_t count) {
    constexpr size_t kAlign = alignof(T);
    bytes_ = (bytes_ + kAlign - 1) & ~(kAlign - 1);
    const size_t offset = bytes_;
    bytes_ += count * sizeof(T);
    return offset;
  }

  constexpr size_t bytes() const { return bytes_; }

 private:
  size_t bytes_ = 0;
};

namespace detail {

template <typename T>
inline constexpr bool needs_handler_v =
    std::is_base_of_v<SyclKernelConfigConvention, std::decay_t<T>>;

template <typename T>
inline constexpr bool uses_scratch_v =
    std::is_base_of_v<SyclKernelScratchConvention, std::decay_t<T>>;

// A kernel that asks for scratch memory but forgets the convention tag still
// compiles: sycl_ker_scratch_bytes() is simply never called and the launch
// requests no scratch, leaving scratch_ptr() pointing at nothing. That is a
// silent out-of-bounds access at runtime, so catch the mismatch here instead.
template <typename T, typename = void>
inline constexpr bool declares_scratch_bytes_v = false;

template <typename T>
inline constexpr bool declares_scratch_bytes_v<
    T,
    std::void_t<decltype(std::declval<const std::decay_t<T>&>()
                             .sycl_ker_scratch_bytes())>> = true;

template <typename T>
struct is_nd_range : std::false_type {};

template <int Dims>
struct is_nd_range<sycl::nd_range<Dims>> : std::true_type {};

// The one function that decides how a kernel actually reaches the device.
// Every public overload below funnels into it.
// Wraps a scratch-using kernel so the classic queue::submit() path can pass
// work_group_scratch_size through the kernel functor, which is the
// replacement for the deprecated parallel_for(range, properties, kernel)
// overload.
template <typename T, typename = void>
inline constexpr bool has_kernel_props_v = false;

template <typename T>
inline constexpr bool has_kernel_props_v<
    T,
    std::void_t<decltype(std::declval<const T&>().get(
        std::declval<syclexp::properties_tag>()))>> = true;

// Appends one property to an existing property list. The kernel's own
// properties must survive, otherwise wrapping would silently drop things
// like the GRF-size request.
template <typename PropsT, typename NewPropT>
struct append_property;

template <typename... Ps, typename NewPropT>
struct append_property<
    syclexp::properties<syclexp::detail::properties_type_list<Ps...>>,
    NewPropT> {
  static auto apply(
      const syclexp::properties<syclexp::detail::properties_type_list<Ps...>>&
          props,
      NewPropT value) {
    return syclexp::properties{
        value,
        static_cast<Ps>(props.template get_property<typename Ps::key_t>())...};
  }
};

template <typename KernelT>
struct KernelWithScratch {
  KernelT kernel;
  size_t bytes;

  template <typename ItemT>
  auto operator()(ItemT item) const -> decltype(kernel(item)) {
    return kernel(item);
  }

  auto get(syclexp::properties_tag tag) const {
    const auto scratch = syclexp::work_group_scratch_size(bytes);
    if constexpr (has_kernel_props_v<KernelT>) {
      const auto own = kernel.get(tag);
      return append_property<std::decay_t<decltype(own)>, decltype(scratch)>::
          apply(own, scratch);
    } else {
      return syclexp::properties{scratch};
    }
  }
};

template <typename KernelName, typename RangeT, typename KernelT>
inline void
launch_impl(sycl::queue queue, const RangeT& range, KernelT kernel) {
  constexpr bool named = !std::is_void_v<KernelName>;

  static_assert(
      uses_scratch_v<KernelT> || !declares_scratch_bytes_v<KernelT>,
      "kernel declares sycl_ker_scratch_bytes() but does not derive from "
      "vllm::xpu::SyclKernelScratchConvention, so it would be launched "
      "without any scratch memory");

#if VLLM_XPU_USE_ENQUEUE_FUNCTIONS
  if constexpr (!needs_handler_v<KernelT>) {
    if constexpr (uses_scratch_v<KernelT>) {
      // Scratch is a launch property, so these stay on the handler-free path.
      static_assert(
          is_nd_range<RangeT>::value,
          "work-group scratch memory requires an nd_range launch");
      const syclexp::launch_config config{
          range,
          syclexp::properties{syclexp::work_group_scratch_size(
              kernel.sycl_ker_scratch_bytes())}};
      if constexpr (named) {
        syclexp::nd_launch<KernelName>(queue, config, kernel);
      } else {
        syclexp::nd_launch(queue, config, kernel);
      }
    } else if constexpr (is_nd_range<RangeT>::value) {
      if constexpr (named) {
        syclexp::nd_launch<KernelName>(queue, range, kernel);
      } else {
        syclexp::nd_launch(queue, range, kernel);
      }
    } else {
      if constexpr (named) {
        syclexp::parallel_for<KernelName>(queue, range, kernel);
      } else {
        syclexp::parallel_for(queue, range, kernel);
      }
    }
  } else
#endif
  {
    // Only reached for kernels the handler-free path cannot launch. Keeping
    // this in the discarded constexpr branch stops scratch kernels from also
    // instantiating KernelWithScratch, which would compile them twice.
    queue.submit([&](sycl::handler& cgh) {
      if constexpr (needs_handler_v<KernelT>) {
        kernel.sycl_ker_config_convention(cgh);
      }
      if constexpr (uses_scratch_v<KernelT>) {
        const KernelWithScratch<KernelT> wrapped{
            kernel, kernel.sycl_ker_scratch_bytes()};
        if constexpr (named) {
          cgh.parallel_for<KernelName>(range, wrapped);
        } else {
          cgh.parallel_for(range, wrapped);
        }
      } else if constexpr (named) {
        cgh.parallel_for<KernelName>(range, kernel);
      } else {
        cgh.parallel_for(range, kernel);
      }
    });
  }
}

// Attaches compile-time kernel properties (sub_group_size, grf_size, ...) to
// an otherwise property-less kernel. The positional parallel_for overload
// that takes a property list is deprecated, so properties are instead exposed
// through the kernel functor itself, which both submission backends accept.
template <typename KernelT, typename PropsT>
struct KernelWithProps {
  KernelT kernel;

  // SFINAE-correct forwarding: the wrapper must advertise exactly the same
  // call signatures as the wrapped kernel, otherwise the runtime's arity
  // detection picks a form the kernel cannot accept (for example passing a
  // kernel_handler to a kernel that does not take one).
  template <typename... ArgsT>
  auto operator()(ArgsT&&... args) const
      -> decltype(std::declval<const KernelT&>()(
          std::forward<ArgsT>(args)...)) {
    return kernel(std::forward<ArgsT>(args)...);
  }

  auto get(syclexp::properties_tag) const { return PropsT{}; }
};

}  // namespace detail

// Launch over a sycl::nd_range or a plain sycl::range.
//
// KernelName is optional and only needed when a kernel must be nameable, for
// instance to query it with sycl::info::kernel_device_specific. Lambdas and
// functors are otherwise named implicitly.
template <typename KernelName = void, typename RangeT, typename KernelT>
inline void sycl_kernel_submit(
    sycl::queue queue, const RangeT& range, const KernelT& kernel) {
  detail::launch_impl<KernelName>(queue, range, kernel);
}

// Same, with a compile-time kernel property list such as
//   syclexp::properties{syclexp::sub_group_size<16>}
template <
    typename KernelName = void,
    typename RangeT,
    typename PropsT,
    typename KernelT,
    typename = std::enable_if_t<syclexp::is_property_list_v<PropsT>>>
inline void sycl_kernel_submit(
    sycl::queue queue,
    const RangeT& range,
    PropsT props,
    const KernelT& kernel) {
  (void)props;
  detail::launch_impl<KernelName>(
      queue, range, detail::KernelWithProps<KernelT, PropsT>{kernel});
}

// Launch over an nd_range built from separate global and local ranges.
template <typename KernelName = void, int Dims, typename KernelT>
inline void sycl_kernel_submit(
    sycl::queue queue,
    sycl::range<Dims> global,
    sycl::range<Dims> local,
    const KernelT& kernel) {
  detail::launch_impl<KernelName>(
      queue, sycl::nd_range<Dims>(global, local), kernel);
}

// 1-D convenience overload. global is the total number of work items, not the
// number of work groups.
template <typename KernelName = void, typename KernelT>
inline void sycl_kernel_submit(
    sycl::queue queue, int64_t global, int64_t local, const KernelT& kernel) {
  detail::launch_impl<KernelName>(
      queue,
      sycl::nd_range<1>(
          sycl::range<1>(static_cast<size_t>(global)),
          sycl::range<1>(static_cast<size_t>(local))),
      kernel);
}

#if VLLM_XPU_USE_ENQUEUE_FUNCTIONS

// Launch a free function kernel, that is a plain function annotated with
//
//   SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<Dims>))
//
// which reads its index space through syclext::this_work_item::get_nd_item.
// Free function kernels take their arguments by value rather than through a
// captured functor, and request shared local memory with slm_bytes instead of
// a local_accessor. See
// sycl_ext_oneapi_free_function_kernels in the DPC++ extension docs.
template <auto* KPtr, int Dims, typename... KArgs>
inline void sycl_kernel_submit_fn(
    sycl::queue queue,
    sycl::range<Dims> global,
    sycl::range<Dims> local,
    size_t slm_bytes,
    KArgs&&... args) {
  const sycl::nd_range<Dims> range(global, local);
  if (slm_bytes != 0) {
    syclexp::launch_config config{
        range,
        syclexp::properties{syclexp::work_group_scratch_size(slm_bytes)}};
    syclexp::nd_launch(
        queue,
        config,
        syclexp::kernel_function<KPtr>,
        std::forward<KArgs>(args)...);
  } else {
    syclexp::nd_launch(
        queue,
        range,
        syclexp::kernel_function<KPtr>,
        std::forward<KArgs>(args)...);
  }
}

// 1-D convenience overload for free function kernels.
template <auto* KPtr, typename... KArgs>
inline void sycl_kernel_submit_fn(
    sycl::queue queue,
    int64_t global,
    int64_t local,
    size_t slm_bytes,
    KArgs&&... args) {
  sycl_kernel_submit_fn<KPtr, 1>(
      queue,
      sycl::range<1>(static_cast<size_t>(global)),
      sycl::range<1>(static_cast<size_t>(local)),
      slm_bytes,
      std::forward<KArgs>(args)...);
}

#endif  // VLLM_XPU_USE_ENQUEUE_FUNCTIONS

}  // namespace xpu
}  // namespace vllm
