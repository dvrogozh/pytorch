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
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <type_traits>
#include <utility>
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

template <std::integral T>
T abs(T x) {
  return x < 0 ? -x : x;
}

using std::max;
using std::min;

template <typename T>
T clamp(T x, T low, T high) {
  return min(max(x, low), high);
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
  _(atan2)                \
  _(copysign)             \
  _(fmax)                 \
  _(fmin)                 \
  _(fmod)                 \
  _(hypot)                \
  _(nextafter)            \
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
[[clang::sycl_external]] float __spirv_ocl_frexp(float, int*);
[[clang::sycl_external]] double __spirv_ocl_frexp(double, int*);
#undef _COMPAT_DECLARE_1
#undef _COMPAT_DECLARE_2

// Host code called from kernels uses these, there is no libm on device.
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
extern "C" [[clang::sycl_external]] __attribute__((weak)) float erff(
    float x) noexcept {
  return __spirv_ocl_erf(x);
}
extern "C" [[clang::sycl_external]] __attribute__((weak)) float erfcf(
    float x) noexcept {
  return __spirv_ocl_erfc(x);
}
extern "C" [[clang::sycl_external]] __attribute__((weak)) float expm1f(
    float x) noexcept {
  return __spirv_ocl_expm1(x);
}
extern "C" [[clang::sycl_external]] __attribute__((weak)) float lgammaf(
    float x) noexcept {
  return __spirv_ocl_lgamma(x);
}
extern "C" [[clang::sycl_external]] __attribute__((weak)) float log1pf(
    float x) noexcept {
  return __spirv_ocl_log1p(x);
}
extern "C" [[clang::sycl_external]] __attribute__((weak)) float hypotf(
    float x,
    float y) noexcept {
  return __spirv_ocl_hypot(x, y);
}
extern "C" [[clang::sycl_external]] __attribute__((weak)) float nextafterf(
    float x,
    float y) noexcept {
  return __spirv_ocl_nextafter(x, y);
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
_COMPAT_DEFINE_PREDICATE(isfinite)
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

template <typename T>
T fma(T x, T y, T z) {
  return __builtin_elementwise_fma(x, y, z);
}

template <typename T>
T pown(T x, int n) {
  return pow(x, static_cast<T>(n));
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

// ---- Atomics

enum class memory_order { relaxed, acquire, release, acq_rel, seq_cst };

namespace access {
enum class address_space {
  global_space,
  local_space,
  private_space,
  generic_space
};
enum class decorated { no, yes, legacy };
} // namespace access

template <
    typename T,
    memory_order Order,
    memory_scope Scope,
    access::address_space = access::address_space::generic_space>
class atomic_ref;

// Used by kernels only, gcc does not have scoped atomics.
#ifdef __clang__
namespace pytorch_compat {
constexpr int atomic_order(memory_order order) {
  switch (order) {
    case memory_order::relaxed:
      return __ATOMIC_RELAXED;
    case memory_order::acquire:
      return __ATOMIC_ACQUIRE;
    case memory_order::release:
      return __ATOMIC_RELEASE;
    case memory_order::acq_rel:
      return __ATOMIC_ACQ_REL;
    default:
      return __ATOMIC_SEQ_CST;
  }
}
constexpr int atomic_scope(memory_scope scope) {
  switch (scope) {
    case memory_scope::work_item:
      return __MEMORY_SCOPE_SINGLE;
    case memory_scope::sub_group:
      return __MEMORY_SCOPE_WVFRNT;
    case memory_scope::work_group:
      return __MEMORY_SCOPE_WRKGRP;
    case memory_scope::device:
      return __MEMORY_SCOPE_DEVICE;
    default:
      return __MEMORY_SCOPE_SYSTEM;
  }
}
} // namespace pytorch_compat

template <
    typename T,
    memory_order Order,
    memory_scope Scope,
    access::address_space Space>
class atomic_ref {
  static_assert(sizeof(T) == 4 || sizeof(T) == 8);
  using bits_t = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
  static constexpr int order_ = pytorch_compat::atomic_order(Order);
  static constexpr int scope_ = pytorch_compat::atomic_scope(Scope);

 public:
  explicit atomic_ref(T& ref) : ptr_(&ref) {}

  bool compare_exchange_strong(T& expected, T desired) const {
    constexpr int failure_order = pytorch_compat::atomic_order(
        Order == memory_order::acq_rel       ? memory_order::acquire
            : Order == memory_order::release ? memory_order::relaxed
                                             : Order);
    return __scoped_atomic_compare_exchange_n(
        reinterpret_cast<bits_t*>(ptr_),
        reinterpret_cast<bits_t*>(&expected),
        bit_cast<bits_t>(desired),
        false,
        order_,
        failure_order,
        scope_);
  }
  // clang does not enable SPIR-V extensions for floating point atomics.
  T fetch_add(T value, memory_order = Order)
      const requires std::floating_point<T> {
    T expected = *ptr_;
    while (!compare_exchange_strong(expected, expected + value)) {
    }
    return expected;
  }

#define _COMPAT_ATOMIC_FETCH(name)                                    \
  T fetch_##name(T value) const requires std::integral<T> {           \
    return __scoped_atomic_fetch_##name(ptr_, value, order_, scope_); \
  }                                                                   \
  T fetch_##name(T value, memory_order order)                         \
      const requires std::integral<T> {                               \
    return __scoped_atomic_fetch_##name(                              \
        ptr_, value, pytorch_compat::atomic_order(order), scope_);    \
  }
  _COMPAT_ATOMIC_FETCH(add)
  _COMPAT_ATOMIC_FETCH(max)
  _COMPAT_ATOMIC_FETCH(min)
#undef _COMPAT_ATOMIC_FETCH

 private:
  T* ptr_;
};

#endif // __clang__

// ---- Local memory
//
// libsycl can't launch kernels with local memory of a dynamic size. Place all
// local accessors of a kernel in an array of a fixed size instead. Kernels
// which use it occupy the whole array regardless of how much they asked for.

template <typename T, int Dims = 1>
class local_accessor;

namespace pytorch_compat {
constexpr uint32_t local_memory_size = 64 * 1024;
constexpr uint32_t local_memory_align = 64;

#ifdef __SYCL_DEVICE_ONLY__
// 3 is the SPIR-V target number of the local address space.
alignas(local_memory_align) inline
    __attribute__((address_space(3))) char local_memory[local_memory_size];

struct LocalAllocation {
  uint32_t offset;
};
#else
// Accessors of a kernel are created on a thread which submits it and are alive
// till the kernel is submitted. Start from the beginning of the array once the
// last of them is gone.
struct LocalAllocation {
  static constexpr uint32_t unbound = ~0u;
  static inline thread_local uint32_t live = 0;
  static inline thread_local size_t used = 0;

  uint32_t offset = unbound;

  LocalAllocation() = default;
  explicit LocalAllocation(size_t size) {
    const size_t begin = live == 0 ? 0 : used;
    if (size > local_memory_size - begin) {
      throw exception(
          make_error_code(errc::memory_allocation),
          "Local memory of a kernel is limited to 64 KB with libsycl");
    }
    offset = begin;
    used = (begin + size + local_memory_align - 1) & -local_memory_align;
    ++live;
  }
  LocalAllocation(const LocalAllocation& other) : offset(other.offset) {
    live += offset != unbound;
  }
  LocalAllocation& operator=(LocalAllocation other) {
    std::swap(offset, other.offset);
    return *this;
  }
  ~LocalAllocation() {
    live -= offset != unbound;
  }
};
#endif
} // namespace pytorch_compat

template <
    typename T,
    access::address_space Space,
    access::decorated = access::decorated::legacy>
class multi_ptr {
 public:
  multi_ptr() = default;
  explicit multi_ptr(T* ptr) : ptr_(ptr) {}
  template <int Dims>
  requires(Space == access::address_space::local_space)
      multi_ptr(const local_accessor<T, Dims>& acc)
      : ptr_(acc.data()) {}
  template <access::decorated D>
  requires(!std::is_void_v<T>) explicit multi_ptr(
      const multi_ptr<void, Space, D>& other)
      : ptr_(static_cast<T*>(other.get())) {}

  T* get() const {
    return ptr_;
  }
  operator T*() const {
    return ptr_;
  }
  operator multi_ptr<void, Space>() const requires(!std::is_void_v<T>) {
    return multi_ptr<void, Space>(ptr_);
  }
  T* operator->() const {
    return ptr_;
  }
  multi_ptr operator+(std::ptrdiff_t n) const {
    return multi_ptr(ptr_ + n);
  }

 private:
  T* ptr_ = nullptr;
};

template <typename T>
using local_ptr = multi_ptr<T, access::address_space::local_space>;
template <typename T>
using global_ptr = multi_ptr<T, access::address_space::global_space>;

template <typename T, int Dims>
class local_accessor {
  static_assert(alignof(T) <= pytorch_compat::local_memory_align);

 public:
  local_accessor() = default;
  local_accessor(range<Dims> size, handler&)
      : range_(size), allocation_(size.size() * sizeof(T)) {}

  T& operator[](size_t index) const requires(Dims == 1) {
    return data()[index];
  }
  T* operator[](size_t index) const requires(Dims == 2) {
    return data() + index * range_[1];
  }
  T& operator[](id<Dims> index) const {
    size_t linear = index[0];
    for (int i = 1; i < Dims; ++i) {
      linear = linear * range_[i] + index[i];
    }
    return data()[linear];
  }
  size_t size() const {
    return range_.size();
  }
  range<Dims> get_range() const {
    return range_;
  }
  template <access::decorated D>
  multi_ptr<T, access::address_space::local_space, D> get_multi_ptr() const {
    return multi_ptr<T, access::address_space::local_space, D>(data());
  }
  T* data() const {
#ifdef __SYCL_DEVICE_ONLY__
    char* memory = (char*)pytorch_compat::local_memory;
    return reinterpret_cast<T*>(memory + allocation_.offset);
#else
    pytorch_compat::unsupported("Access to local memory on host");
#endif
  }

 private:
  range<Dims> range_;
  pytorch_compat::LocalAllocation allocation_;
};

// ---- Sub-group functions

template <typename T = void>
using plus = std::plus<T>;

#ifdef __SYCL_DEVICE_ONLY__
} // namespace sycl
template <typename T>
[[clang::sycl_external]] extern T __spirv_GroupNonUniformShuffleDown(
    int scope,
    T value,
    uint32_t delta);
template <typename T>
[[clang::sycl_external]] extern T __spirv_GroupNonUniformShuffleUp(
    int scope,
    T value,
    uint32_t delta);
template <typename T>
[[clang::sycl_external]] extern T __spirv_GroupIAdd(
    int scope,
    int operation,
    T value);
template <typename T>
[[clang::sycl_external]] extern T __spirv_GroupFAdd(
    int scope,
    int operation,
    T value);
namespace sycl {
#endif

namespace pytorch_compat {
constexpr int subgroup_scope = 3;

// Shuffles are defined for scalars only, so pass other types by parts.
template <typename T, typename Shuffle>
T shuffle_by_parts(const T& value, Shuffle shuffle) {
  static_assert(std::is_trivially_copyable_v<T>);
  using part_t = std::conditional_t<
      sizeof(T) % 8 == 0,
      uint64_t,
      std::conditional_t<
          sizeof(T) % 4 == 0,
          uint32_t,
          std::conditional_t<sizeof(T) % 2 == 0, uint16_t, uint8_t>>>;
  constexpr size_t num_parts = sizeof(T) / sizeof(part_t);
  part_t parts[num_parts];
  __builtin_memcpy(parts, &value, sizeof(T));
  for (size_t i = 0; i < num_parts; ++i) {
    parts[i] = shuffle(parts[i]);
  }
  T result;
  __builtin_memcpy(&result, parts, sizeof(T));
  return result;
}
} // namespace pytorch_compat

template <typename T>
T shift_group_left(sub_group, T value, uint32_t delta = 1) {
#ifdef __SYCL_DEVICE_ONLY__
  return pytorch_compat::shuffle_by_parts(value, [delta](auto part) {
    return __spirv_GroupNonUniformShuffleDown(
        pytorch_compat::subgroup_scope, part, delta);
  });
#else
  pytorch_compat::unsupported("sycl::shift_group_left on host");
#endif
}

template <typename T>
T shift_group_right(sub_group, T value, uint32_t delta = 1) {
#ifdef __SYCL_DEVICE_ONLY__
  return pytorch_compat::shuffle_by_parts(value, [delta](auto part) {
    return __spirv_GroupNonUniformShuffleUp(
        pytorch_compat::subgroup_scope, part, delta);
  });
#else
  pytorch_compat::unsupported("sycl::shift_group_right on host");
#endif
}

template <typename T>
T reduce_over_group(sub_group, T value, plus<T>) {
#ifdef __SYCL_DEVICE_ONLY__
  constexpr int reduce = 0;
  if constexpr (std::is_floating_point_v<T>) {
    return __spirv_GroupFAdd(pytorch_compat::subgroup_scope, reduce, value);
  } else {
    return __spirv_GroupIAdd(pytorch_compat::subgroup_scope, reduce, value);
  }
#else
  pytorch_compat::unsupported("sycl::reduce_over_group on host");
#endif
}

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
