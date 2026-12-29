#pragma once

#include <cstdio>

inline int failures = 0;

inline void check(const char* name, bool ok) {
  std::printf("%s: %s\n", ok ? "ok" : "FAILED", name);
  failures += !ok;
}
