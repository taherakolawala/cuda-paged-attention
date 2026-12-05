#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "cuda_check.h"
#include "timing.h"

int main(int argc, char** argv) {
  size_t mb = argc > 1 ? atoi(argv[1]) : 1024;
  int reps = argc > 2 ? atoi(argv[2]) : 20;
  size_t bytes = mb << 20;

  void *d_a, *d_b, *h_pin;
  CHECK(cudaMalloc(&d_a, bytes));
  CHECK(cudaMalloc(&d_b, bytes));
  CHECK(cudaMallocHost(&h_pin, bytes));
  std::vector<char> h_page(bytes, 1);
  CHECK(cudaMemset(d_a, 0, bytes));

  TimingStats d2d = time_gpu([&] { CHECK(cudaMemcpy(d_b, d_a, bytes, cudaMemcpyDeviceToDevice)); }, 3, reps);
  TimingStats h2d_page = time_gpu([&] { CHECK(cudaMemcpy(d_a, h_page.data(), bytes, cudaMemcpyHostToDevice)); }, 3, reps);
  TimingStats h2d_pin = time_gpu([&] { CHECK(cudaMemcpy(d_a, h_pin, bytes, cudaMemcpyHostToDevice)); }, 3, reps);

  int dev, mem_clock_khz, bus_bits;
  cudaDeviceProp p;
  CHECK(cudaGetDevice(&dev));
  CHECK(cudaGetDeviceProperties(&p, dev));
  CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
  CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
  double peak = 2.0 * mem_clock_khz * 1e3 * (bus_bits / 8) * 1e-9;

  printf("%s  SMs=%d  L2=%d MB  peak dram %.1f GB/s\n", p.name, p.multiProcessorCount, p.l2CacheSize >> 20, peak);
  printf("d2d copy      %8.2f GB/s  (read+write, %zu MB, median %.3f ms)\n",
         2.0 * bytes / (d2d.median * 1e-3) * 1e-9, mb, d2d.median);
  printf("h2d pageable  %8.2f GB/s\n", bytes / (h2d_page.median * 1e-3) * 1e-9);
  printf("h2d pinned    %8.2f GB/s\n", bytes / (h2d_pin.median * 1e-3) * 1e-9);

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFreeHost(h_pin);
  return 0;
}
