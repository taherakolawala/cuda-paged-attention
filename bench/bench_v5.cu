#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>
#include <cuda_runtime.h>

#include "cpu_reference.h"
#include "cuda_check.h"
#include "inputs.h"
#include "paged_cache.h"
#include "report.h"
#include "timing.h"
#include "v1_naive.h"
#include "v2_coalesced.h"
#include "v3_coarsened.h"
#include "v4_paged_attn.h"
#include "v5_fused.h"

static void print_device_info() {
  int device, runtime, driver;
  cudaDeviceProp p;
  CHECK(cudaGetDevice(&device));
  CHECK(cudaGetDeviceProperties(&p, device));
  CHECK(cudaRuntimeGetVersion(&runtime));
  CHECK(cudaDriverGetVersion(&driver));
  printf("%s  runtime %d.%d  driver %d.%d  SMs=%d  threads/SM=%d  regs/SM=%d  smem/SM=%zu KB  blocks/SM=%d\n",
         p.name, runtime / 1000, runtime % 1000 / 10, driver / 1000, driver % 1000 / 10, p.multiProcessorCount,
         p.maxThreadsPerMultiProcessor, p.regsPerMultiprocessor, p.sharedMemPerMultiprocessor >> 10,
         p.maxBlocksPerMultiProcessor);
}

int main(int argc, char** argv) {
  if (argc < 7) {
    fprintf(stderr, "usage: %s B H L_max D seed page_size [reps=20] [warmup=5] [raw.csv|-] [splits=0] [bug=0]\n",
            argv[0]);
    return 1;
  }
  int B = atoi(argv[1]), H = atoi(argv[2]), L = atoi(argv[3]), D = atoi(argv[4]);
  unsigned seed = (unsigned)atoi(argv[5]);
  int P = atoi(argv[6]);
  int reps = argc > 7 ? atoi(argv[7]) : 20;
  int warmup = argc > 8 ? atoi(argv[8]) : 5;
  int splits = argc > 10 ? atoi(argv[10]) : 0;
  bool inject_bug = argc > 11 && atoi(argv[11]) != 0;
  if (B <= 0 || H <= 0 || L <= 0 || D <= 0 || P <= 0 || reps <= 0 || warmup < 0 || splits < 0)
    return 1;
  FILE* raw = argc > 9 && strcmp(argv[9], "-") != 0 ? fopen(argv[9], "a") : nullptr;
  if (argc > 9 && strcmp(argv[9], "-") != 0 && !raw) {
    perror("fopen");
    return 1;
  }

  print_device_info();
  if (splits == 0) splits = v5_auto_splits(B, H, L, D);

  AttentionInputs in = make_inputs(B, H, L, D, seed, LenMode::Uniform);
  PagedCache cache = pack_paged(in, P);
  size_t nq = in.q.size(), nkv = in.k_cache.size(), ns = (size_t)B * H * L;
  size_t tokens = in.total_tokens();
  float scale = 1.0f / sqrtf((float)D);

  double flops = 4.0 * H * D * tokens;
  double kernel_bytes = 4.0 * (2.0 * H * D * tokens + 2.0 * nq);
  double e2e_bytes = 4.0 * (2.0 * nkv + 2.0 * nq) + sizeof(int) * B;

  float *dq, *dk, *dkt, *dv, *ds, *dout, *dk_paged, *dv_paged;
  int *dlens, *dtable;
  CHECK(cudaMalloc(&dq, nq * sizeof(float)));
  CHECK(cudaMalloc(&dk, nkv * sizeof(float)));
  CHECK(cudaMalloc(&dkt, nkv * sizeof(float)));
  CHECK(cudaMalloc(&dv, nkv * sizeof(float)));
  CHECK(cudaMalloc(&ds, ns * sizeof(float)));
  CHECK(cudaMalloc(&dout, nq * sizeof(float)));
  CHECK(cudaMalloc(&dlens, B * sizeof(int)));
  CHECK(cudaMalloc(&dk_paged, cache.k.size() * sizeof(float)));
  CHECK(cudaMalloc(&dv_paged, cache.v.size() * sizeof(float)));
  CHECK(cudaMalloc(&dtable, cache.block_table.size() * sizeof(int)));
  V5Workspace ws = v5_alloc(B, H, D, splits);

  float *hq, *hk, *hv, *hout;
  int* hlens;
  CHECK(cudaMallocHost(&hq, nq * sizeof(float)));
  CHECK(cudaMallocHost(&hk, nkv * sizeof(float)));
  CHECK(cudaMallocHost(&hv, nkv * sizeof(float)));
  CHECK(cudaMallocHost(&hout, nq * sizeof(float)));
  CHECK(cudaMallocHost(&hlens, B * sizeof(int)));
  memcpy(hq, in.q.data(), nq * sizeof(float));
  memcpy(hk, in.k_cache.data(), nkv * sizeof(float));
  memcpy(hv, in.v_cache.data(), nkv * sizeof(float));
  memcpy(hlens, in.seq_lens.data(), B * sizeof(int));

  auto upload = [&] {
    CHECK(cudaMemcpy(dq, hq, nq * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dk, hk, nkv * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dv, hv, nkv * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dlens, hlens, B * sizeof(int), cudaMemcpyHostToDevice));
  };
  upload();
  v2_transpose_k(dk, dkt, B, H, L, D);
  CHECK(cudaMemcpy(dk_paged, cache.k.data(), cache.k.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dv_paged, cache.v.data(), cache.v.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dtable, cache.block_table.data(), cache.block_table.size() * sizeof(int),
                   cudaMemcpyHostToDevice));

  auto v1_kernels = [&] {
    v1_scaled_dot_product(dq, dk, dlens, ds, B, H, L, D, scale);
    v1_softmax(ds, B, H, L);
    v1_weighted_sum(ds, dv, dlens, dout, B, H, L, D);
  };
  auto v2_kernels = [&] {
    v2_scaled_dot_product(dq, dk, dlens, ds, B, H, L, D, scale);
    v2_softmax(ds, dlens, B, H, L);
    v1_weighted_sum(ds, dv, dlens, dout, B, H, L, D);
  };
  auto v2kt_kernels = [&] {
    v2_scaled_dot_product_kt(dq, dkt, dlens, ds, B, H, L, D, scale);
    v2_softmax(ds, dlens, B, H, L);
    v1_weighted_sum(ds, dv, dlens, dout, B, H, L, D);
  };
  auto v3_kernels = [&] {
    v3_scaled_dot_product_kt(dq, dkt, dlens, ds, B, H, L, D, scale);
    v2_softmax(ds, dlens, B, H, L);
    v1_weighted_sum(ds, dv, dlens, dout, B, H, L, D);
  };
  auto v4_kernels = [&] {
    v4_scaled_dot_product(dq, dk_paged, dtable, dlens, ds, B, H, L, D, P, cache.max_pages, scale);
    v2_softmax(ds, dlens, B, H, L);
    v4_weighted_sum(ds, dv_paged, dtable, dlens, dout, B, H, L, D, P, cache.max_pages);
  };
  auto v5_kernel = [&](bool bug) {
    v5_fused_attention(dq, dk, dv, dlens, dout, ws, splits, B, H, L, D, scale, bug);
  };
  auto v5p_kernel = [&](bool bug) {
    v5_fused_attention_paged(dq, dk_paged, dv_paged, dtable, dlens, dout, ws, splits, B, H, L, D, P,
                             cache.max_pages, scale, bug);
  };

  std::vector<double> ref(nq);
  std::vector<float> out(nq);
  int cpu_reps = reps < 10 ? reps : 10;
  TimingStats t_cpu = time_cpu([&] {
    cpu_attention(in.q.data(), in.k_cache.data(), in.v_cache.data(), in.seq_lens.data(), ref.data(), B, H, L, D);
  }, 1, cpu_reps);

  auto check = [&](const std::function<void()>& kernels) {
    CHECK(cudaMemset(dout, 0, nq * sizeof(float)));
    kernels();
    CHECK(cudaMemcpy(out.data(), dout, nq * sizeof(float), cudaMemcpyDeviceToHost));
    return rel_l2(out.data(), ref.data(), nq);
  };
  auto passes = [](double err) { return err < 1e-4; };

  if (inject_bug) {
    double err_v5 = check([&] { v5_kernel(true); });
    double err_v5p = check([&] { v5p_kernel(true); });
    bool caught = !passes(err_v5) && !passes(err_v5p);
    printf("INJECTED BUG (drop last token of each split) B=%d H=%d L_max=%d D=%d seed=%u P=%d splits=%d "
           "rel_l2 v5=%.3e v5p=%.3e tol=1e-4 %s\n",
           B, H, L, D, seed, P, splits, err_v5, err_v5p, caught ? "FAIL (bug caught)" : "PASS (bug missed)");
    return caught ? 0 : 1;
  }

  double err_v1 = check(v1_kernels), err_v2 = check(v2_kernels);
  double err_v2kt = check(v2kt_kernels);
  double err_v3 = check(v3_kernels), err_v4 = check(v4_kernels);
  double err_v5 = check([&] { v5_kernel(false); });
  double err_v5p = check([&] { v5p_kernel(false); });
  bool pass = passes(err_v1) && passes(err_v2) && passes(err_v2kt) && passes(err_v3) &&
              passes(err_v4) && passes(err_v5) && passes(err_v5p);

  printf("B=%d H=%d L_max=%d D=%d seed=%u P=%d splits=%d tokens=%zu reps=%d warmup=%d "
         "rel_l2 v1=%.3e v2=%.3e v2_kt=%.3e v3=%.3e v4=%.3e v5=%.3e v5p=%.3e %s\n",
         B, H, L, D, seed, P, splits, tokens, reps, warmup, err_v1, err_v2, err_v2kt,
         err_v3, err_v4, err_v5, err_v5p, pass ? "PASS" : "FAIL");

  TimingStats t1 = time_gpu(v1_kernels, warmup, reps);
  TimingStats t2 = time_gpu(v2_kernels, warmup, reps);
  TimingStats t2kt = time_gpu(v2kt_kernels, warmup, reps);
  TimingStats t3 = time_gpu(v3_kernels, warmup, reps);
  CHECK(cudaFree(dkt));
  TimingStats t4 = time_gpu(v4_kernels, warmup, reps);
  TimingStats t5 = time_gpu([&] { v5_kernel(false); }, warmup, reps);
  TimingStats t5p = time_gpu([&] { v5p_kernel(false); }, warmup, reps);
  TimingStats t5_e2e = time_gpu([&] {
    upload();
    v5_kernel(false);
    CHECK(cudaMemcpy(hout, dout, nq * sizeof(float), cudaMemcpyDeviceToHost));
  }, warmup, reps);

  char fused[32], paged[32], fused_paged[32];
  snprintf(fused, sizeof fused, "fused_s%d", splits);
  snprintf(paged, sizeof paged, "kernels_p%d", P);
  snprintf(fused_paged, sizeof fused_paged, "fused_p%d_s%d", P, splits);

  report("v0", "cpu_ref", t_cpu, flops, kernel_bytes, raw, B, H, L, D, seed);
  report("v1", "kernels", t1, flops, kernel_bytes, raw, B, H, L, D, seed);
  report("v2", "kernels", t2, flops, kernel_bytes, raw, B, H, L, D, seed);
  report("v2", "kernels_kt", t2kt, flops, kernel_bytes, raw, B, H, L, D, seed);
  report("v3", "kernels_kt", t3, flops, kernel_bytes, raw, B, H, L, D, seed);
  report("v4", paged, t4, flops, kernel_bytes, raw, B, H, L, D, seed);
  report("v5", fused, t5, flops, kernel_bytes, raw, B, H, L, D, seed);
  report("v5p", fused_paged, t5p, flops, kernel_bytes, raw, B, H, L, D, seed);
  report("v5", "e2e_pinned", t5_e2e, flops, e2e_bytes, raw, B, H, L, D, seed);

  printf("speedup v3 vs v1: %.2fx  v3 vs v2: %.2fx  v4 vs v3: %.2fx\n",
       t1.median / t3.median, t2.median / t3.median, t3.median / t4.median);
  printf("speedup v3 vs v2 (both pretransposed K): %.2fx\n", t2kt.median / t3.median);
  printf("speedup v5 vs v1: %.2fx  v5 vs v2: %.2fx  v5 vs v3: %.2fx  v5p vs v1: %.2fx  v5p vs v4: %.2fx\n",
         t1.median / t5.median, t2.median / t5.median, t3.median / t5.median, t1.median / t5p.median,
         t4.median / t5p.median);
  printf("speedup vs cpu: v5 kernel %.2fx  v5 e2e pinned %.2fx\n", t_cpu.median / t5.median,
         t_cpu.median / t5_e2e.median);
  printf("v5 theoretical occupancy %.0f%%  arithmetic intensity %.3f FLOP/byte\n",
         100.0 * v5_theoretical_occupancy(D), flops / kernel_bytes);

  if (raw) fclose(raw);
  v5_free(ws);
  cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(ds); cudaFree(dout); cudaFree(dlens);
  cudaFree(dk_paged); cudaFree(dv_paged); cudaFree(dtable);
  cudaFreeHost(hq); cudaFreeHost(hk); cudaFreeHost(hv); cudaFreeHost(hout); cudaFreeHost(hlens);
  return pass ? 0 : 1;
}
