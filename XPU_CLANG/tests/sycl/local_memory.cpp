// sycl::local_accessor: sizes, dimensions, assignment and the size limit.
#include <sycl/sycl.hpp>

#include "check.h"

template <int>
class Kernel;

// Kernels of torch-xpu-ops assign accessors after construction like this
struct Rotate {
  static constexpr int size = 256;
  sycl::local_accessor<int> slm;
  int* out;

  void operator()(sycl::nd_item<1> item) const {
    sycl::local_ptr<void> untyped = sycl::local_ptr<int>(slm);
    sycl::local_ptr<int> p(untyped);
    int i = item.get_local_id(0);
    p[i] = i;
    sycl::group_barrier(item.get_group());
    out[item.get_global_id(0)] = p[(i + 1) % size];
  }
};

void test_few_accessors(sycl::queue& q) {
  constexpr int size = 1024, groups = 200, n = size * groups;
  auto* out = sycl::malloc_shared<long long>(n, q);
  auto* out2 = sycl::malloc_shared<double>(n, q);
  q.submit([&](sycl::handler& h) {
     sycl::local_accessor<char> c({1}, h);
     sycl::local_accessor<long long> a(sycl::range<1>(size), h);
     sycl::local_accessor<double, 2> b(sycl::range<2>(2, size), h);
     h.parallel_for<Kernel<0>>(
         sycl::nd_range<1>(n, size), [=](sycl::nd_item<1> item) {
           size_t i = item.get_local_id(0), g = item.get_global_id(0);
           if (i == 0) {
             c[0] = item.get_group(0) % 100;
           }
           a[i] = g;
           b[sycl::id<2>(1, i)] = g * 0.5;
           b[sycl::id<2>(0, i)] = -1;
           sycl::group_barrier(item.get_group());
           out[g] = a[size - 1 - i] * 100 + c[0];
           out2[g] = b[sycl::id<2>(1, size - 1 - i)];
         });
   }).wait();
  bool ok = true;
  for (int i = 0; i < n; i++) {
    long long expected = (i / size) * size + size - 1 - i % size;
    ok &= out[i] == expected * 100 + (i / size) % 100;
    ok &= out2[i] == expected * 0.5;
  }
  check("few accessors in a kernel", ok);
}

void test_assigned_accessor(sycl::queue& q) {
  constexpr int n = 4 * Rotate::size;
  int* out = sycl::malloc_shared<int>(n, q);
  for (int i = 0; i < 500; i++) {
    Rotate kernel{{}, out};
    q.submit([&](sycl::handler& h) {
      kernel.slm = sycl::local_accessor<int>(Rotate::size, h);
      h.parallel_for<Kernel<1>>(sycl::nd_range<1>(n, Rotate::size), kernel);
    });
  }
  q.wait();
  bool ok = true;
  for (int i = 0; i < n; i++) {
    ok &= out[i] == (i + 1) % Rotate::size;
  }
  check("assigned accessor, 500 kernels", ok);
}

#ifdef PYTORCH_LIBSYCL_COMPAT
// Drop with local_accessor in the overlay header.
bool submit_bytes(sycl::queue& q, size_t bytes) {
  char* out = sycl::malloc_shared<char>(1, q);
  try {
    q.submit([&](sycl::handler& h) {
       sycl::local_accessor<char> a(bytes, h);
       h.parallel_for<Kernel<2>>(
           sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> item) {
             if (item.get_local_id(0) == 0) {
               a[bytes - 1] = 1;
               out[0] = a[bytes - 1];
             }
           });
     }).wait();
  } catch (const sycl::exception&) {
    return false;
  }
  return out[0] == 1;
}

void test_limit(sycl::queue& q) {
  constexpr size_t limit = 64 * 1024;
  check("64 KB", submit_bytes(q, limit));
  check("more than 64 KB throws", !submit_bytes(q, limit + 1));
  check("64 KB after the exception", submit_bytes(q, limit));
}
#else
void test_limit(sycl::queue&) {}
#endif

int main() {
  sycl::queue q;
  test_few_accessors(q);
  test_assigned_accessor(q);
  test_limit(q);
  return failures;
}
