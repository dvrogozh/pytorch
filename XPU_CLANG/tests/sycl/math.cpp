// Compares math functions on device with the ones on host.
#include <sycl/sycl.hpp>

#include <cassert>
#include <cmath>
#include <complex>
#include <limits>
#include <string>

#include "check.h"

// x is in (0, 1), y > 1
#define EXPRESSIONS(_)     \
  _(sycl::acos(x))         \
  _(sycl::acosh(y))        \
  _(sycl::asin(x))         \
  _(sycl::asinh(x))        \
  _(sycl::atan(x))         \
  _(sycl::atanh(x))        \
  _(sycl::ceil(x))         \
  _(sycl::cos(x))          \
  _(sycl::cosh(x))         \
  _(sycl::erf(x))          \
  _(sycl::erfc(x))         \
  _(sycl::exp(x))          \
  _(sycl::exp2(x))         \
  _(sycl::expm1(x))        \
  _(sycl::fabs(-x))        \
  _(sycl::floor(-x))       \
  _(sycl::lgamma(x))       \
  _(sycl::log(x))          \
  _(sycl::log10(x))        \
  _(sycl::log1p(x))        \
  _(sycl::log2(x))         \
  _(sycl::rint(y))         \
  _(sycl::rsqrt(x))        \
  _(sycl::sin(x))          \
  _(sycl::sinh(x))         \
  _(sycl::sqrt(x))         \
  _(sycl::tan(x))          \
  _(sycl::tanh(x))         \
  _(sycl::trunc(y))        \
  _(sycl::native::exp(x))  \
  _(sycl::native::log(x))  \
  _(sycl::native::tan(x))  \
  _(sycl::atan2(x, y))     \
  _(sycl::copysign(x, -y)) \
  _(sycl::fmax(x, y))      \
  _(sycl::fmin(x, y))      \
  _(sycl::fmod(y, x))      \
  _(sycl::hypot(x, y))     \
  _(sycl::pow(x, y))       \
  _(sycl::frexp(y, &e))    \
  _(e)                     \
  _(sycl::abs(-7 * e))     \
  _(sycl::isfinite(x))     \
  _(sycl::isfinite(inf))   \
  _(sycl::isfinite(nan))   \
  _(sycl::isinf(x))        \
  _(sycl::isinf(-inf))     \
  _(sycl::isinf(nan))      \
  _(sycl::isnan(x))        \
  _(sycl::isnan(inf))      \
  _(sycl::isnan(nan))      \
  _(sycl::signbit(x))      \
  _(sycl::signbit(-x))     \
  _(sycl::signbit(-inf))

#define NAME(expression) #expression,
constexpr const char* names[] = {EXPRESSIONS(NAME)};
constexpr int count = sizeof(names) / sizeof(names[0]);

template <typename T>
void evaluate(const double* in, double* out) {
  T x(in[0]), y(in[1]), inf(in[2]), nan(in[3]);
  int e = 0;
  assert(in[0] > 0); // has to compile in kernels
#define EVALUATE(expression) *out++ = static_cast<double>(expression);
  EXPRESSIONS(EVALUATE)
}

template <typename T>
class Math;
class Complex;

template <typename T>
void test(sycl::queue& q, const std::string& type) {
  // Inputs are in memory so that compiler does not calculate results itself
  double* in = sycl::malloc_shared<double>(4, q);
  double* out = sycl::malloc_shared<double>(count, q);
  in[0] = 0.4;
  in[1] = 2.5;
  in[2] = std::numeric_limits<double>::infinity();
  in[3] = std::numeric_limits<double>::quiet_NaN();
  q.submit([&](sycl::handler& h) {
     h.parallel_for<Math<T>>(
         sycl::range<1>(1), [=](sycl::id<1>) { evaluate<T>(in, out); });
   }).wait();
  double host[count];
  evaluate<T>(in, host);
  const double tolerance = std::is_same_v<T, double> ? 1e-12
      : std::is_same_v<T, float>                     ? 1e-5
                                                     : 2e-3;
  for (int i = 0; i < count; i++) {
    double limit = tolerance * (1 + std::fabs(host[i]));
    check(
        (type + " " + names[i]).c_str(), std::fabs(out[i] - host[i]) <= limit);
  }
}

int main() {
  sycl::queue q;
  test<float>(q, "float");
  test<double>(q, "double");
  test<sycl::half>(q, "half");

  double* z = sycl::malloc_shared<double>(4, q);
  z[0] = 3;
  z[1] = -4;
  q.submit([&](sycl::handler& h) {
     h.parallel_for<Complex>(sycl::range<1>(1), [=](sycl::id<1>) {
       z[2] = std::abs(std::complex<double>(z[0], z[1]));
       z[3] = std::abs(std::complex<float>(z[0], z[1]));
     });
   }).wait();
  check("std::abs(complex<double>)", z[2] == 5);
  check("std::abs(complex<float>)", z[3] == 5);
  return failures;
}
