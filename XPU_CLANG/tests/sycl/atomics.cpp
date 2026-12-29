// sycl::atomic_ref: concurrent updates of the same value.
#include <sycl/sycl.hpp>

#include <concepts>

#include "check.h"

template <typename T>
using atomic = sycl::atomic_ref<
    T,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;

template <typename T>
class Kernel;

template <typename T>
void test(sycl::queue& q, const char* type) {
  constexpr int n = 4096;
  T* p = sycl::malloc_shared<T>(4, q);
  p[0] = p[1] = 0;
  p[2] = p[3] = 5;
  q.submit([&](sycl::handler& h) {
     h.parallel_for<Kernel<T>>(sycl::range<1>(n), [=](sycl::item<1> item) {
       T value = static_cast<T>(item.get_linear_id());
       atomic<T>(p[0]).fetch_add(T(1));
       T expected = p[1];
       while (!atomic<T>(p[1]).compare_exchange_strong(
           expected, expected + T(1))) {
       }
       if constexpr (std::integral<T>) {
         atomic<T>(p[2]).fetch_max(value);
         atomic<T>(p[3]).fetch_min(value);
       }
     });
   }).wait();
  bool ok = p[0] == n && p[1] == n;
  if constexpr (std::integral<T>) {
    ok &= p[2] == n - 1 && p[3] == 0;
  }
  check(type, ok);
}

int main() {
  sycl::queue q;
  test<int>(q, "int");
  test<unsigned>(q, "unsigned");
  test<long>(q, "long");
  test<unsigned long>(q, "unsigned long");
  test<float>(q, "float");
  test<double>(q, "double");
  return failures;
}
