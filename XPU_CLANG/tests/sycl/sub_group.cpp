// Sub-group shifts and reductions.
#include <sycl/sycl.hpp>

#include <complex>
#include <cstdint>

#include "check.h"

struct Pair {
  long long value;
  int index;
};
struct Bytes {
  char data[3];
};

template <typename T>
bool check_sum(sycl::sub_group sg, int value, int expected) {
  return sycl::reduce_over_group(sg, static_cast<T>(value), sycl::plus<T>()) ==
      static_cast<T>(expected);
}

class Kernel;

int main() {
  constexpr const char* names[] = {
      "shift_group_left, struct",
      "shift_group_right, 3 bytes",
      "shift_group_left, bool",
      "shift_group_left, complex<double>",
      "reduce_over_group, int",
      "reduce_over_group, long long",
      "reduce_over_group, float",
      "reduce_over_group, double",
      "reduce_over_group, int8_t",
      "reduce_over_group, int16_t"};
  constexpr int tests = sizeof(names) / sizeof(names[0]), n = 256;
  sycl::queue q;
  bool* ok = sycl::malloc_shared<bool>(tests * n, q);
  q.submit([&](sycl::handler& h) {
     h.parallel_for<Kernel>(
         sycl::nd_range<1>(n, n), [=](sycl::nd_item<1> item) {
           auto sg = item.get_sub_group();
           int g = item.get_global_id(0), i = sg.get_local_id()[0],
               size = sg.get_local_range()[0];
           bool* r = ok + g * tests;

           Pair p = sycl::shift_group_left(sg, Pair{g * 10LL, g}, 1);
           *r++ =
               i + 1 >= size || (p.value == (g + 1) * 10 && p.index == g + 1);
           Bytes b = sycl::shift_group_right(sg, Bytes{{1, 2, char(i)}}, 1);
           *r++ = i < 1 ||
               (b.data[0] == 1 && b.data[1] == 2 && b.data[2] == i - 1);
           bool even = sycl::shift_group_left(sg, i % 2 == 0, 2);
           *r++ = i + 2 >= size || even == (i % 2 == 0);
           auto z = sycl::shift_group_left(sg, std::complex<double>(g, -g), 4);
           *r++ = i + 4 >= size || (z.real() == g + 4 && z.imag() == -g - 4);

           int sum = size * (g - i) + size * (size - 1) / 2;
           *r++ = check_sum<int>(sg, g, sum);
           *r++ = check_sum<long long>(sg, g, sum);
           *r++ = check_sum<float>(sg, g, sum);
           *r++ = check_sum<double>(sg, g, sum);
           *r++ = check_sum<int8_t>(sg, 1, size);
           *r++ = check_sum<int16_t>(sg, g, sum);
         });
   }).wait();
  for (int t = 0; t < tests; t++) {
    bool all = true;
    for (int g = 0; g < n; g++) {
      all &= ok[g * tests + t];
    }
    check(names[t], all);
  }
  return failures;
}
