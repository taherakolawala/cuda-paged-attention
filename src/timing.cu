#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuda_runtime.h>
#include "cuda_check.h"
#include "timing.h"

static TimingStats summarize(std::vector<double> ms) {
  TimingStats s;
  s.ms = ms;
  std::sort(ms.begin(), ms.end());
  size_t n = ms.size();
  s.median = n % 2 ? ms[n / 2] : 0.5 * (ms[n / 2 - 1] + ms[n / 2]);
  s.min = ms.front();
  s.max = ms.back();
  double sum = 0.0, sq = 0.0;
  for (double x : ms) sum += x;
  s.mean = sum / n;
  for (double x : ms) sq += (x - s.mean) * (x - s.mean);
  s.stddev = n > 1 ? std::sqrt(sq / (n - 1)) : 0.0;
  return s;
}

TimingStats time_gpu(const std::function<void()>& fn, int warmup, int reps) {
  for (int i = 0; i < warmup; i++) fn();
  CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  std::vector<double> ms(reps);
  for (int i = 0; i < reps; i++) {
    CHECK(cudaEventRecord(start));
    fn();
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float t;
    CHECK(cudaEventElapsedTime(&t, start, stop));
    ms[i] = t;
  }
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  return summarize(ms);
}

TimingStats time_cpu(const std::function<void()>& fn, int warmup, int reps) {
  for (int i = 0; i < warmup; i++) fn();
  std::vector<double> ms(reps);
  for (int i = 0; i < reps; i++) {
    auto t0 = std::chrono::steady_clock::now();
    fn();
    auto t1 = std::chrono::steady_clock::now();
    ms[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  return summarize(ms);
}
