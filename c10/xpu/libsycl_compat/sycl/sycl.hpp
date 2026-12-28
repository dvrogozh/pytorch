// Overlay for upstream LLVM libsycl. Put in front of the real SYCL headers when
// XPU_SYCL_COMPILER=clang, it adds the parts of SYCL 2020 and of the DPC++
// extensions which PyTorch needs to compile and which libsycl does not have
// yet.
//
// - Entities which can be implemented correctly are implemented.
// - Host APIs which can't be implemented throw feature_not_supported.
// - Missing class members and enumerators can't be added from outside. Call
//   sites check the SYCL_EXT_* feature macro, or PYTORCH_LIBSYCL_COMPAT if
//   DPC++ does not define one.
//
// Once libsycl implements an entity from this file the build fails with a
// redefinition or an ambiguity error: just drop the entity from here.
#pragma once

#include_next <sycl/sycl.hpp>

#define PYTORCH_LIBSYCL_COMPAT 1

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#ifdef __SYCL_DEVICE_ONLY__
// libsycl has no device assert, unresolved __assert_fail breaks JIT of the
// whole module. Make asserts in kernels no-op as if they are built with NDEBUG.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnonportable-sycl"
#pragma clang diagnostic ignored "-Winvalid-noreturn"
extern "C" [[clang::sycl_external]] __attribute__((weak)) void __assert_fail(
    const char*,
    const char*,
    unsigned int,
    const char*) noexcept {}
#pragma clang diagnostic pop
#endif

namespace sycl {

namespace pytorch_compat {
[[noreturn]] inline void unsupported(const char* what) {
  throw exception(
      make_error_code(errc::feature_not_supported),
      std::string(what) + " is not supported by libsycl");
}
} // namespace pytorch_compat

// ---- Scalar types and bit operations

using std::bit_cast;

class half {
 public:
  half() = default;
  constexpr half(float value) : value_(static_cast<_Float16>(value)) {}
  constexpr operator float() const {
    return static_cast<float>(value_);
  }
  friend constexpr half operator-(half x) {
    return half(-static_cast<float>(x));
  }

 private:
  _Float16 value_;
};
static_assert(sizeof(half) == 2 && std::is_trivially_copyable_v<half>);

inline uint32_t clz(uint32_t x) {
  return x == 0 ? 32 : __builtin_clz(x);
}

inline uint32_t mul_hi(uint32_t x, uint32_t y) {
  return static_cast<uint32_t>((static_cast<uint64_t>(x) * y) >> 32);
}

// ---- Math functions: OpenCL builtins on device, libm on host

#define _COMPAT_MATH_1(_) \
  _(acos)                 \
  _(acosh)                \
  _(asin)                 \
  _(asinh)                \
  _(atan)                 \
  _(atanh)                \
  _(ceil)                 \
  _(cos)                  \
  _(cosh)                 \
  _(erf)                  \
  _(erfc)                 \
  _(exp)                  \
  _(exp2)                 \
  _(expm1)                \
  _(fabs)                 \
  _(floor)                \
  _(lgamma)               \
  _(log)                  \
  _(log10)                \
  _(log1p)                \
  _(log2)                 \
  _(rint)                 \
  _(rsqrt)                \
  _(sin)                  \
  _(sinh)                 \
  _(sqrt)                 \
  _(tan)                  \
  _(tanh)                 \
  _(trunc)

#define _COMPAT_MATH_2(_) \
  _(copysign)             \
  _(fmax)                 \
  _(fmin)                 \
  _(pow)

#ifdef __SYCL_DEVICE_ONLY__
} // namespace sycl
#define _COMPAT_DECLARE_1(name)                             \
  [[clang::sycl_external]] float __spirv_ocl_##name(float); \
  [[clang::sycl_external]] double __spirv_ocl_##name(double);
#define _COMPAT_DECLARE_2(name)                                    \
  [[clang::sycl_external]] float __spirv_ocl_##name(float, float); \
  [[clang::sycl_external]] double __spirv_ocl_##name(double, double);
_COMPAT_MATH_1(_COMPAT_DECLARE_1)
_COMPAT_MATH_2(_COMPAT_DECLARE_2)
[[clang::sycl_external]] float __spirv_ocl_hypot(float, float);
[[clang::sycl_external]] double __spirv_ocl_hypot(double, double);
[[clang::sycl_external]] float __spirv_ocl_frexp(float, int*);
[[clang::sycl_external]] double __spirv_ocl_frexp(double, int*);
#undef _COMPAT_DECLARE_1
#undef _COMPAT_DECLARE_2

// std::abs(std::complex) calls these, there is no libm on device.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnonportable-sycl"
extern "C" [[clang::sycl_external]]
__attribute__((weak)) float cabsf(float _Complex z) noexcept {
  return __spirv_ocl_hypot(__real__ z, __imag__ z);
}
extern "C" [[clang::sycl_external]] __attribute__((weak)) double cabs(
    double _Complex z) noexcept {
  return __spirv_ocl_hypot(__real__ z, __imag__ z);
}
#pragma clang diagnostic pop

namespace sycl {
#define _COMPAT_IMPL(name) ::__spirv_ocl_##name
#else
namespace pytorch_compat::host {
using namespace ::std;
template <typename T>
T rsqrt(T x) {
  return T(1) / std::sqrt(x);
}
} // namespace pytorch_compat::host
#define _COMPAT_IMPL(name) pytorch_compat::host::name
#endif

#define _COMPAT_DEFINE_1(name)                \
  inline float name(float x) {                \
    return _COMPAT_IMPL(name)(x);             \
  }                                           \
  inline double name(double x) {              \
    return _COMPAT_IMPL(name)(x);             \
  }                                           \
  inline half name(half x) {                  \
    return half(name(static_cast<float>(x))); \
  }
#define _COMPAT_DEFINE_2(name)                                       \
  inline float name(float x, float y) {                              \
    return _COMPAT_IMPL(name)(x, y);                                 \
  }                                                                  \
  inline double name(double x, double y) {                           \
    return _COMPAT_IMPL(name)(x, y);                                 \
  }                                                                  \
  inline half name(half x, half y) {                                 \
    return half(name(static_cast<float>(x), static_cast<float>(y))); \
  }
#define _COMPAT_DEFINE_PREDICATE(name)  \
  inline bool name(float x) {           \
    return __builtin_##name(x);         \
  }                                     \
  inline bool name(double x) {          \
    return __builtin_##name(x);         \
  }                                     \
  inline bool name(half x) {            \
    return name(static_cast<float>(x)); \
  }

_COMPAT_MATH_1(_COMPAT_DEFINE_1)
_COMPAT_MATH_2(_COMPAT_DEFINE_2)
_COMPAT_DEFINE_PREDICATE(isinf)
_COMPAT_DEFINE_PREDICATE(isnan)
_COMPAT_DEFINE_PREDICATE(signbit)

inline float frexp(float x, int* exp) {
  return _COMPAT_IMPL(frexp)(x, exp);
}
inline double frexp(double x, int* exp) {
  return _COMPAT_IMPL(frexp)(x, exp);
}
inline half frexp(half x, int* exp) {
  return half(frexp(static_cast<float>(x), exp));
}

namespace native {
using sycl::exp;
using sycl::log;
using sycl::tan;
} // namespace native

#undef _COMPAT_MATH_1
#undef _COMPAT_MATH_2
#undef _COMPAT_IMPL
#undef _COMPAT_DEFINE_1
#undef _COMPAT_DEFINE_2
#undef _COMPAT_DEFINE_PREDICATE

// ---- Local memory and atomics: declarations only, any use fails to compile

enum class memory_order { relaxed, acquire, release, acq_rel, seq_cst };

namespace access {
enum class address_space {
  global_space,
  local_space,
  private_space,
  generic_space
};
} // namespace access

template <typename T, int Dims = 1>
class local_accessor;
template <typename T>
class local_ptr;
template <typename T>
class global_ptr;
template <typename T, memory_order, memory_scope, access::address_space>
class atomic_ref;

// ---- USM pointer queries

inline usm::alloc get_pointer_type(const void*, const context&) {
  pytorch_compat::unsupported("sycl::get_pointer_type");
}
inline device get_pointer_device(const void*, const context&) {
  pytorch_compat::unsupported("sycl::get_pointer_device");
}

// ---- Info descriptors

namespace info {
enum class event_command_status { submitted, running, complete };
enum class global_mem_cache_type { none, read_only, read_write };
enum class local_mem_type { none, local, global };

namespace event {
struct command_execution_status
    : sycl::detail::info_desc_tag<command_execution_status, sycl::event> {
  using return_type = event_command_status;
};
} // namespace event
} // namespace info

// Status can't be polled, so wait for the event to make the answer correct.
template <>
inline info::event_command_status event::get_info<
    info::event::command_execution_status>() const {
  event(*this).wait();
  return info::event_command_status::complete;
}

// Device properties libsycl can't query. PyTorch reads all of them eagerly, so
// report a neutral value instead of throwing.
#define _COMPAT_DEVICE_INFO(name, type, ...)                 \
  namespace info::device {                                   \
  struct name : sycl::detail::DeviceInfoDesc<name, type> {}; \
  }                                                          \
  template <>                                                \
  inline type device::get_info<info::device::name>() const { \
    return __VA_ARGS__;                                      \
  }

_COMPAT_DEVICE_INFO(version, std::string, "")
_COMPAT_DEVICE_INFO(is_available, bool, true)
_COMPAT_DEVICE_INFO(max_parameter_size, size_t, 0)
_COMPAT_DEVICE_INFO(max_num_sub_groups, uint32_t, 0)
_COMPAT_DEVICE_INFO(mem_base_addr_align, uint32_t, 0)
_COMPAT_DEVICE_INFO(
    global_mem_cache_type,
    info::global_mem_cache_type,
    info::global_mem_cache_type::none)
_COMPAT_DEVICE_INFO(global_mem_cache_size, uint64_t, 0)
_COMPAT_DEVICE_INFO(global_mem_cache_line_size, uint32_t, 0)
_COMPAT_DEVICE_INFO(
    local_mem_type,
    info::local_mem_type,
    info::local_mem_type::none)
_COMPAT_DEVICE_INFO(partition_max_sub_devices, uint32_t, 0)
_COMPAT_DEVICE_INFO(profiling_timer_resolution, size_t, 0)
// Used to size work-groups. 16 and 32 are supported by all Xe GPUs.
_COMPAT_DEVICE_INFO(sub_group_sizes, std::vector<size_t>, {16, 32})

#undef _COMPAT_DEVICE_INFO

// ---- DPC++ extensions

namespace ext::intel::info::device {
// Guarded by SYCL_EXT_INTEL_DEVICE_INFO at the call sites, only types matter.
struct gpu_eu_count {
  using return_type = uint32_t;
};
struct gpu_eu_count_per_subslice {
  using return_type = uint32_t;
};
struct gpu_eu_simd_width {
  using return_type = uint32_t;
};
struct gpu_hw_threads_per_eu {
  using return_type = uint32_t;
};
struct device_id {
  using return_type = uint32_t;
};
struct uuid {
  using return_type = std::array<unsigned char, 16>;
};
struct memory_clock_rate {
  using return_type = uint32_t;
};
struct memory_bus_width {
  using return_type = uint32_t;
};
} // namespace ext::intel::info::device

namespace ext::oneapi::experimental {

enum class architecture : uint64_t {
  unknown,
  intel_gpu_acm_g10,
  intel_gpu_pvc,
  intel_gpu_pvc_vg,
  intel_gpu_bmg_g21,
  intel_gpu_bmg_g31,
};
namespace info::device {
struct architecture {
  using return_type = experimental::architecture;
};
} // namespace info::device

enum class queue_state { executing, recording };
enum class graph_state { modifiable, executable };
template <graph_state>
class command_graph {};

struct properties_tag {};

// sycl_ext_oneapi_virtual_mem
enum class granularity_mode { minimum, recommended };
enum class address_access_mode { none, read, read_write };
inline size_t get_mem_granularity(
    const device&,
    const context&,
    granularity_mode) {
  pytorch_compat::unsupported("sycl_ext_oneapi_virtual_mem");
}
inline uintptr_t reserve_virtual_mem(size_t, const context&) {
  pytorch_compat::unsupported("sycl_ext_oneapi_virtual_mem");
}
inline void free_virtual_mem(uintptr_t, size_t, const context&) {
  pytorch_compat::unsupported("sycl_ext_oneapi_virtual_mem");
}
inline void unmap(const void*, size_t, const context&) {
  pytorch_compat::unsupported("sycl_ext_oneapi_virtual_mem");
}
class physical_mem {
 public:
  physical_mem(const device&, const context&, size_t) {
    pytorch_compat::unsupported("sycl_ext_oneapi_virtual_mem");
  }
  void* map(uintptr_t, size_t, address_access_mode, size_t = 0) const {
    pytorch_compat::unsupported("sycl_ext_oneapi_virtual_mem");
  }
};

// sycl_ext_oneapi_inter_process_communication
namespace ipc_memory {
using handle_data_t = std::vector<std::byte>;
struct handle {
  handle_data_t data() const {
    return {};
  }
};
inline handle get(void*, const context&) {
  pytorch_compat::unsupported("sycl_ext_oneapi_inter_process_communication");
}
inline void* open(const handle_data_t&, const context&, const device&) {
  pytorch_compat::unsupported("sycl_ext_oneapi_inter_process_communication");
}
inline void close(void*, const context&) {
  pytorch_compat::unsupported("sycl_ext_oneapi_inter_process_communication");
}
} // namespace ipc_memory

} // namespace ext::oneapi::experimental
} // namespace sycl
