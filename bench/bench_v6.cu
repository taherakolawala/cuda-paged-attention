#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <vector>
#include <cuda_runtime.h>

#include "cpu_reference.h"
#include "cuda_check.h"
#include "report.h"
#include "v6_multi_gpu.h"

int main(int argc, char** argv) {
  if (argc < 8 || argc > 12) {
    fprintf(stderr, "usage: %s B H L_max D seed page_size max_gpus [reps=20] [warmup=5] [splits=2] [csv]\n",
            argv[0]);
    return 1;
  }

  const int B = atoi(argv[1]), H = atoi(argv[2]), L = atoi(argv[3]), D = atoi(argv[4]);
  const unsigned seed = strtoul(argv[5], nullptr, 10);
  const int P = atoi(argv[6]), max_gpus = atoi(argv[7]);
  const int reps = argc > 8 ? atoi(argv[8]) : 20;
  const int warmup = argc > 9 ? atoi(argv[9]) : 5;
  const int splits = argc > 10 ? atoi(argv[10]) : 2;
  if (B <= 0 || H <= 0 || L <= 0 || D <= 0 || P <= 0 || max_gpus <= 0 ||
      max_gpus > B || reps <= 0 || warmup < 0 || splits <= 0) {
    fprintf(stderr, "Invalid dimensions, GPU count, repetitions, warmup, or splits\n");
    return 1;
  }

  int available = 0;
  CHECK(cudaGetDeviceCount(&available));
  if (max_gpus > available) {
    fprintf(stderr, "Requested %d GPUs, but only %d are visible\n", max_gpus, available);
    return 1;
  }
  for (int device = 0; device < max_gpus; ++device) {
    cudaDeviceProp props{};
    CHECK(cudaGetDeviceProperties(&props, device));
    printf("GPU %d: %s\n", device, props.name);
  }

  std::ofstream raw;
  if (argc == 12) {
    raw.open(argv[11]);
    if (!raw) {
      fprintf(stderr, "Could not open %s\n", argv[11]);
      return 1;
    }
    raw << "B,H,L_max,D,seed,page_size,splits,gpus,rep,kernel_ms,h2d_ms,d2h_ms,e2e_ms\n"
        << std::fixed << std::setprecision(6);
  }

  const AttentionInputs in = make_inputs(B, H, L, D, seed, LenMode::Uniform);
  const PagedCache cache = pack_paged(in, P);
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  std::vector<double> ref(in.q.size());
  std::vector<float> out(in.q.size());
  cpu_attention(in.q.data(), in.k_cache.data(), in.v_cache.data(), in.seq_lens.data(),
                ref.data(), B, H, L, D);
  printf("B=%d H=%d L_max=%d D=%d seed=%u P=%d splits=%d tokens=%zu reps=%d warmup=%d\n",
         B, H, L, D, seed, P, splits, in.total_tokens(), reps, warmup);

  double kernel_baseline = 0.0, e2e_baseline = 0.0;
  for (int gpus = 1; gpus <= max_gpus; ++gpus) {
    auto shards = v6_alloc(in, cache, B, H, L, D, P, splits, gpus);
    auto attention = [&] { v6_multi_gpu_attention(shards, H, L, D, P, scale); };
    v6_upload(shards);
    attention();
    v6_download(shards, out.data(), H, D);
    const double error = rel_l2(out.data(), ref.data(), out.size());
    const bool pass = error < 1e-4;
    printf("gpus=%d rel_l2=%.3e tolerance=1e-4 %s\n", gpus, error, pass ? "PASS" : "FAIL");
    if (!pass) {
      v6_free(shards);
      return 1;
    }

    // A host clock measures elapsed time across all devices. attention waits for every GPU.
    const TimingStats kernel = time_cpu(attention, warmup, reps);
    auto end_to_end = [&] {
      v6_upload(shards);
      attention();
      v6_download(shards, out.data(), H, D);
    };
    for (int i = 0; i < warmup; ++i) end_to_end();

    using Clock = std::chrono::steady_clock;
    auto milliseconds = [](Clock::duration elapsed) {
      return std::chrono::duration<double, std::milli>(elapsed).count();
    };
    std::vector<double> h2d(reps), d2h(reps);
    int rep = 0;
    const TimingStats e2e = time_cpu([&] {
      const auto start = Clock::now();
      v6_upload(shards);
      const auto uploaded = Clock::now();
      attention();
      const auto computed = Clock::now();
      v6_download(shards, out.data(), H, D);
      h2d[rep] = milliseconds(uploaded - start);
      d2h[rep] = milliseconds(Clock::now() - computed);
      ++rep;
    }, 0, reps);

    if (gpus == 1) {
      kernel_baseline = kernel.median;
      e2e_baseline = e2e.median;
    }
    const double h2d_total = std::accumulate(h2d.begin(), h2d.end(), 0.0);
    const double d2h_total = std::accumulate(d2h.begin(), d2h.end(), 0.0);
    const double e2e_total = std::accumulate(e2e.ms.begin(), e2e.ms.end(), 0.0);
    printf("gpus=%d kernel_ms=%.4f min=%.4f max=%.4f speedup=%.4fx efficiency=%.2f%%\n",
           gpus, kernel.median, kernel.min, kernel.max, kernel_baseline / kernel.median,
           100.0 * kernel_baseline / (gpus * kernel.median));
    printf("gpus=%d e2e_ms=%.4f min=%.4f max=%.4f speedup=%.4fx efficiency=%.2f%%\n",
           gpus, e2e.median, e2e.min, e2e.max, e2e_baseline / e2e.median,
           100.0 * e2e_baseline / (gpus * e2e.median));
    printf("gpus=%d communication_share=%.2f%% h2d_mean_ms=%.4f d2h_mean_ms=%.4f\n",
           gpus, 100.0 * (h2d_total + d2h_total) / e2e_total, h2d_total / reps, d2h_total / reps);

    if (raw.is_open()) {
      for (int i = 0; i < reps; ++i) {
        raw << B << ',' << H << ',' << L << ',' << D << ',' << seed << ',' << P << ','
            << splits << ',' << gpus << ',' << i << ',' << kernel.ms[i] << ',' << h2d[i]
            << ',' << d2h[i] << ',' << e2e.ms[i] << '\n';
      }
    }
    v6_free(shards);
  }
  if (raw.is_open()) {
    raw.close();
    if (!raw) {
      fprintf(stderr, "Failed writing timing CSV\n");
      return 1;
    }
  }
  return 0;
}
