#pragma once
#include <functional>
#include <vector>

struct TimingStats {
  std::vector<double> ms;
  double median, min, max, mean, stddev;
};

TimingStats time_gpu(const std::function<void()>& fn, int warmup, int reps);
TimingStats time_cpu(const std::function<void()>& fn, int warmup, int reps);
