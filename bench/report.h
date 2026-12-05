#pragma once
#include <cstdio>
#include "timing.h"

static void report(const char* version, const char* phase, const TimingStats& s, double flops, double bytes,
                   FILE* raw, int B, int H, int L, int D, unsigned seed) {
  double sec = s.median * 1e-3;
  printf("%-3s %-14s median %9.4f ms  min %9.4f  max %9.4f  std %8.4f  %8.2f GFLOP/s  %8.2f GB/s\n", version,
         phase, s.median, s.min, s.max, s.stddev, flops / sec * 1e-9, bytes / sec * 1e-9);
  if (raw)
    for (size_t i = 0; i < s.ms.size(); i++)
      fprintf(raw, "%s,%s,%d,%d,%d,%d,%u,%zu,%.6f\n", version, phase, B, H, L, D, seed, i, s.ms[i]);
}

static double rel_l2(const float* out, const double* ref, size_t n) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; i++) {
    num += (out[i] - ref[i]) * (out[i] - ref[i]);
    den += ref[i] * ref[i];
  }
  return sqrt(num / den);
}
