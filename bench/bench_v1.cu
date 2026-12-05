#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "cuda_check.h"
#include "cpu_reference.h"
#include "inputs.h"
#include "timing.h"
#include "v1_naive.h"

static void report(const char* phase, const TimingStats& s, double flops, double bytes, FILE* raw,
                   int B, int H, int L, int D, unsigned seed) {
  double sec = s.median * 1e-3;
  printf("%-12s median %9.4f ms  min %9.4f  max %9.4f  std %8.4f  %8.2f GFLOP/s  %8.2f GB/s\n", phase,
         s.median, s.min, s.max, s.stddev, flops / sec * 1e-9, bytes / sec * 1e-9);
  if (raw)
    for (size_t i = 0; i < s.ms.size(); i++)
      fprintf(raw, "v1,%s,%d,%d,%d,%d,%u,%zu,%.6f\n", phase, B, H, L, D, seed, i, s.ms[i]);
}

int main(int argc, char** argv) {
  if (argc < 6) {
    fprintf(stderr, "usage: %s B H L_max D seed [reps=20] [warmup=5] [raw.csv]\n", argv[0]);
    return 1;
  }
  int B = atoi(argv[1]), H = atoi(argv[2]), L = atoi(argv[3]), D = atoi(argv[4]);
  unsigned seed = (unsigned)atoi(argv[5]);
  int reps = argc > 6 ? atoi(argv[6]) : 20;
  int warmup = argc > 7 ? atoi(argv[7]) : 5;
  FILE* raw = argc > 8 ? fopen(argv[8], "a") : nullptr;

  AttentionInputs in = make_inputs(B, H, L, D, seed, LenMode::Uniform);
  const std::vector<float>&q = in.q, &k = in.k_cache, &v = in.v_cache;
  const std::vector<int>& lens = in.seq_lens;
  size_t nq = q.size(), nkv = k.size(), ns = (size_t)B * H * L;
  std::vector<float> out(nq);

  size_t tokens = in.total_tokens();
  double flops = 4.0 * H * D * tokens;
  double kernel_bytes = 4.0 * (2.0 * H * D * tokens + 2.0 * nq);
  double e2e_bytes = 4.0 * (2.0 * nkv + 2.0 * nq) + sizeof(int) * B;

  float *dq, *dk, *dv, *ds, *dout;
  int* dlens;
  CHECK(cudaMalloc(&dq, nq * sizeof(float)));
  CHECK(cudaMalloc(&dk, nkv * sizeof(float)));
  CHECK(cudaMalloc(&dv, nkv * sizeof(float)));
  CHECK(cudaMalloc(&ds, ns * sizeof(float)));
  CHECK(cudaMalloc(&dout, nq * sizeof(float)));
  CHECK(cudaMalloc(&dlens, B * sizeof(int)));

  float scale = 1.0f / sqrtf((float)D);
  auto upload = [&] {
    CHECK(cudaMemcpy(dq, q.data(), nq * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dk, k.data(), nkv * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dv, v.data(), nkv * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dlens, lens.data(), B * sizeof(int), cudaMemcpyHostToDevice));
  };
  auto kernels = [&] {
    v1_scaled_dot_product(dq, dk, dlens, ds, B, H, L, D, scale);
    v1_softmax(ds, B, H, L);
    v1_weighted_sum(ds, dv, dlens, dout, B, H, L, D);
  };
  auto download = [&] { CHECK(cudaMemcpy(out.data(), dout, nq * sizeof(float), cudaMemcpyDeviceToHost)); };

  upload();
  TimingStats t_sdp = time_gpu([&] { v1_scaled_dot_product(dq, dk, dlens, ds, B, H, L, D, scale); }, warmup, reps);
  TimingStats t_smx = time_gpu([&] { v1_softmax(ds, B, H, L); }, warmup, reps);
  TimingStats t_ws = time_gpu([&] { v1_weighted_sum(ds, dv, dlens, dout, B, H, L, D); }, warmup, reps);
  TimingStats t_kern = time_gpu(kernels, warmup, reps);
  TimingStats t_e2e = time_gpu([&] { upload(); kernels(); download(); }, warmup, reps);

  std::vector<double> ref(nq);
  int cpu_reps = reps < 10 ? reps : 10;
  TimingStats t_cpu = time_cpu([&] {
    cpu_attention(q.data(), k.data(), v.data(), lens.data(), ref.data(), B, H, L, D);
  }, 1, cpu_reps);

  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < nq; i++) {
    num += (out[i] - ref[i]) * (out[i] - ref[i]);
    den += ref[i] * ref[i];
  }
  double err = std::sqrt(num / den);

  printf("v1 B=%d H=%d L_max=%d D=%d seed=%u tokens=%zu reps=%d warmup=%d rel_l2=%.3e %s\n", B, H, L, D,
         seed, tokens, reps, warmup, err, err < 1e-4 ? "PASS" : "FAIL");
  report("sdp", t_sdp, 2.0 * H * D * tokens, 4.0 * (H * D * tokens + nq + ns), raw, B, H, L, D, seed);
  report("softmax", t_smx, 0.0, 4.0 * 2.0 * ns, raw, B, H, L, D, seed);
  report("wsum", t_ws, 2.0 * H * D * tokens, 4.0 * (H * D * tokens + (double)H * tokens + nq), raw, B, H, L, D, seed);
  report("kernels", t_kern, flops, kernel_bytes, raw, B, H, L, D, seed);
  report("end_to_end", t_e2e, flops, e2e_bytes, raw, B, H, L, D, seed);
  report("cpu_ref", t_cpu, flops, kernel_bytes, raw, B, H, L, D, seed);
  printf("speedup vs cpu: kernels %.1fx  end_to_end %.1fx\n", t_cpu.median / t_kern.median,
         t_cpu.median / t_e2e.median);

  if (raw) fclose(raw);
  cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(ds); cudaFree(dout); cudaFree(dlens);
  return err < 1e-4 ? 0 : 1;
}
