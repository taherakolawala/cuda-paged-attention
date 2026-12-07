#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include "cuda_check.h"
#include "cpu_reference.h"
#include "inputs.h"
#include "timing.h"
#include "v1_naive.h"
#include "v2_coalesced.h"
#include "v3_coarsened.h"
#include "v4_paged_attn.h"
#include "paged_cache.h"
#include "report.h"
#include <functional>

int main(int argc, char** argv) {
  if (argc < 7) {
    fprintf(stderr, "usage: %s B H L_max D seed page_size [reps=20] [warmup=5] [raw.csv]\n", argv[0]);
    return 1;
  }
  int B = atoi(argv[1]), H = atoi(argv[2]), L = atoi(argv[3]), D = atoi(argv[4]);
  unsigned seed = (unsigned)atoi(argv[5]);
  int P = atoi(argv[6]);
  int reps = argc > 7 ? atoi(argv[7]) : 20;
  int warmup = argc > 8 ? atoi(argv[8]) : 5;
  if (B <= 0 || H <= 0 || L <= 0 || D <= 0 || P <= 0 || reps <= 0 || warmup < 0)
    return 1;
  FILE* raw = argc > 9 ? fopen(argv[9], "a") : nullptr;
  if (argc > 9 && !raw) {
    perror("fopen");
    return 1;
  }

  AttentionInputs in = make_inputs(B, H, L, D, seed, LenMode::Uniform);
  PagedCache cache = pack_paged(in, P);
  size_t nq = in.q.size(), nkv = in.k_cache.size(), ns = (size_t)B * H * L;
  size_t tokens = in.total_tokens();
  double flops = 4.0 * H * D * tokens;
  double sdp_bytes = 4.0 * ((double)H * D * tokens + nq + ns);
  double wsum_bytes = 4.0 * ((double)H * D * tokens + (double)H * tokens + nq);
  double kernel_bytes = 4.0 * (2.0 * H * D * tokens + 2.0 * nq);
  double e2e_bytes = 4.0 * (2.0 * nkv + 2.0 * nq) + sizeof(int) * B;

  float *dq, *dk, *dkt, *dv, *ds, *dout;
  float *dk_paged, *dv_paged;
  int* dtable;
  int* dlens;
  CHECK(cudaMalloc(&dq, nq * sizeof(float)));
  CHECK(cudaMalloc(&dk, nkv * sizeof(float)));
  CHECK(cudaMalloc(&dkt, nkv * sizeof(float)));
  CHECK(cudaMalloc(&dv, nkv * sizeof(float)));
  CHECK(cudaMalloc(&ds, ns * sizeof(float)));
  CHECK(cudaMalloc(&dout, nq * sizeof(float)));
  CHECK(cudaMalloc(&dlens, B * sizeof(int)));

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
  std::vector<float> out(nq);

  float scale = 1.0f / sqrtf((float)D);
  auto upload = [&](const float* q, const float* k, const float* v, const int* lens) {
    CHECK(cudaMemcpy(dq, q, nq * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dk, k, nkv * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dv, v, nkv * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dlens, lens, B * sizeof(int), cudaMemcpyHostToDevice));
  };
  auto download = [&](float* dst) { CHECK(cudaMemcpy(dst, dout, nq * sizeof(float), cudaMemcpyDeviceToHost)); };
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

  std::vector<double> ref(nq);
  int cpu_reps = reps < 10 ? reps : 10;
  TimingStats t_cpu = time_cpu([&] {
    cpu_attention(in.q.data(), in.k_cache.data(), in.v_cache.data(), in.seq_lens.data(), ref.data(), B, H, L, D);
  }, 1, cpu_reps);

  upload(in.q.data(), in.k_cache.data(), in.v_cache.data(), in.seq_lens.data());
  v2_transpose_k(dk, dkt, B, H, L, D);

  auto check = [&](const std::function<void()>& kernels) {
    CHECK(cudaMemset(dout, 0, nq * sizeof(float)));
    kernels();
    download(out.data());
    return rel_l2(out.data(), ref.data(), nq);
  };
  double err_v1 = check(v1_kernels), err_v2 = check(v2_kernels), err_kt = check(v2kt_kernels), err_v3 = check(v3_kernels);

  TimingStats t1_sdp = time_gpu([&] { v1_scaled_dot_product(dq, dk, dlens, ds, B, H, L, D, scale); }, warmup, reps);
  TimingStats t2_sdp = time_gpu([&] { v2_scaled_dot_product(dq, dk, dlens, ds, B, H, L, D, scale); }, warmup, reps);
  TimingStats tkt_sdp = time_gpu([&] { v2_scaled_dot_product_kt(dq, dkt, dlens, ds, B, H, L, D, scale); }, warmup, reps);
  TimingStats t_tr = time_gpu([&] { v2_transpose_k(dk, dkt, B, H, L, D); }, warmup, reps);
  TimingStats t1_smx = time_gpu([&] { v1_softmax(ds, B, H, L); }, warmup, reps);

  TimingStats t2_smx = time_gpu([&] { v2_softmax(ds, dlens, B, H, L); }, warmup, reps);
  v3_kernels();
  TimingStats t_ws = time_gpu([&] { v1_weighted_sum(ds, dv, dlens, dout, B, H, L, D); }, warmup, reps);
  TimingStats t1_k = time_gpu(v1_kernels, warmup, reps);
  TimingStats t2_k = time_gpu(v2_kernels, warmup, reps);
  TimingStats tkt_k = time_gpu(v2kt_kernels, warmup, reps);
  TimingStats t3_sdp = time_gpu([&] {
    v3_scaled_dot_product_kt(dq, dkt, dlens, ds, B, H, L, D, scale);
  }, warmup, reps);
  TimingStats t3_k = time_gpu(v3_kernels, warmup, reps);
  TimingStats t2_e2e = time_gpu([&] {
    upload(in.q.data(), in.k_cache.data(), in.v_cache.data(), in.seq_lens.data());
    v2_kernels();
    download(out.data());
  }, warmup, reps);
  TimingStats t2_e2e_pin = time_gpu([&] {
    upload(hq, hk, hv, hlens);
    v2_kernels();
    download(hout);
  }, warmup, reps);


  double useful_bytes = 2.0 * H * D * tokens * sizeof(float);
  double contiguous_bytes = 2.0 * nkv * sizeof(float);
  double paged_bytes = cache.reserved_bytes();

  CHECK(cudaFree(dk));
  CHECK(cudaFree(dkt));
  CHECK(cudaFree(dv));

  CHECK(cudaMalloc(&dk_paged, cache.k.size() * sizeof(float)));
  CHECK(cudaMalloc(&dv_paged, cache.v.size() * sizeof(float)));
  CHECK(cudaMalloc(&dtable, cache.block_table.size() * sizeof(int)));

  auto upload_paged = [&] {
    CHECK(cudaMemcpy(dq, in.q.data(), nq * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dk_paged, cache.k.data(), cache.k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dv_paged, cache.v.data(), cache.v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dtable, cache.block_table.data(), cache.block_table.size() * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dlens, in.seq_lens.data(), B * sizeof(int), cudaMemcpyHostToDevice));
  };

  upload_paged();

  double err_v4 = check(v4_kernels);
  bool pass = err_v1 < 1e-4 && err_v2 < 1e-4 && err_kt < 1e-4 && err_v3 < 1e-4 && err_v4 < 1e-4;

  printf("B=%d H=%d L_max=%d D=%d seed=%u P=%d tokens=%zu reps=%d warmup=%d rel_l2 v1=%.3e v2=%.3e v2kt=%.3e v3=%.3e v4=%.3e %s\n",
       B, H, L, D, seed, P, tokens, reps, warmup, err_v1, err_v2, err_kt, err_v3, err_v4, pass ? "PASS" : "FAIL");

  TimingStats t4_sdp = time_gpu([&] {
    v4_scaled_dot_product(dq, dk_paged, dtable, dlens, ds, B, H, L, D, P, cache.max_pages, scale);
  }, warmup, reps);

  TimingStats t4_k = time_gpu(v4_kernels, warmup, reps);

  v4_kernels();

  TimingStats t4_ws = time_gpu([&] {
    v4_weighted_sum(ds, dv_paged, dtable, dlens, dout, B, H, L, D, P, cache.max_pages);
  }, warmup, reps);

  TimingStats t4_e2e = time_gpu([&] {
    upload_paged();
    v4_kernels();
    download(out.data());
  }, warmup, reps);


  
  double table_bytes = cache.metadata_bytes();
  double v4_e2e_bytes = paged_bytes + table_bytes + 2.0 * nq * sizeof(float) + B * sizeof(int);


  report("v1", "sdp", t1_sdp, 2.0 * H * D * tokens, sdp_bytes, raw, B, H, L, D, seed);
  report("v2", "sdp", t2_sdp, 2.0 * H * D * tokens, sdp_bytes, raw, B, H, L, D, seed);
  report("v2", "sdp_kt", tkt_sdp, 2.0 * H * D * tokens, sdp_bytes, raw, B, H, L, D, seed);
  report("v2", "transpose_k", t_tr, 0.0, 4.0 * 2.0 * nkv, raw, B, H, L, D, seed);
  report("v1", "softmax", t1_smx, 0.0, 4.0 * 2.0 * ns, raw, B, H, L, D, seed);
  report("v2", "softmax", t2_smx, 0.0, 4.0 * 2.0 * H * tokens, raw, B, H, L, D, seed);
  report("v1", "wsum", t_ws, 2.0 * H * D * tokens, wsum_bytes, raw, B, H, L, D, seed);
  report("v1", "kernels", t1_k, flops, kernel_bytes, raw, B, H, L, D, seed);
  report("v2", "kernels", t2_k, flops, kernel_bytes, raw, B, H, L, D, seed);
  report("v2", "kernels_kt", tkt_k, flops, kernel_bytes, raw, B, H, L, D, seed);
  report("v2", "e2e_pageable", t2_e2e, flops, e2e_bytes, raw, B, H, L, D, seed);
  report("v2", "e2e_pinned", t2_e2e_pin, flops, e2e_bytes, raw, B, H, L, D, seed);
  report("v0", "cpu_ref", t_cpu, flops, kernel_bytes, raw, B, H, L, D, seed);
  report("v3", "sdp_kt", t3_sdp, 2.0 * H * D * tokens, sdp_bytes, raw, B, H, L, D, seed);
  report("v3", "kernels_kt", t3_k, flops, kernel_bytes, raw, B, H, L, D, seed);

  char phase[64];

  snprintf(phase, sizeof phase, "sdp_p%d", P);
  report("v4", phase, t4_sdp, 2.0 * H * D * tokens, sdp_bytes, raw, B, H, L, D, seed);

  snprintf(phase, sizeof phase, "wsum_p%d", P);
  report("v4", phase, t4_ws, 2.0 * H * D * tokens, wsum_bytes, raw, B, H, L, D, seed);

  snprintf(phase, sizeof phase, "kernels_p%d", P);
  report("v4", phase, t4_k, flops, kernel_bytes, raw, B, H, L, D, seed);

  snprintf(phase, sizeof phase, "e2e_p%d", P);
  report("v4", phase, t4_e2e, flops, v4_e2e_bytes, raw, B, H, L, D, seed);

  printf("speedup vs v1: sdp %.2fx  sdp_kt %.2fx  softmax %.2fx  kernels %.2fx  kernels_kt %.2fx\n",
         t1_sdp.median / t2_sdp.median, t1_sdp.median / tkt_sdp.median, t1_smx.median / t2_smx.median,
         t1_k.median / t2_k.median, t1_k.median / tkt_k.median);
  printf("speedup vs cpu: v2 kernels %.1fx  e2e pageable %.1fx  e2e pinned %.1fx\n", t_cpu.median / t2_k.median,
         t_cpu.median / t2_e2e.median, t_cpu.median / t2_e2e_pin.median);

  printf("speedup v4 vs v3: sdp %.2fx kernels %.2fx\n",
       t3_sdp.median / t4_sdp.median, t3_k.median / t4_k.median);

  printf("speedup v4 vs v1: kernels %.2fx\n",
       t1_k.median / t4_k.median);

  printf("speedup v4 vs cpu: kernels %.2fx e2e %.2fx\n",
       t_cpu.median / t4_k.median, t_cpu.median / t4_e2e.median);

  printf("paged cache: P=%d pages=%d useful=%.0f contiguous=%.0f paged=%.0f metadata=%.0f bytes\n",
       P, cache.num_pages, useful_bytes, contiguous_bytes, paged_bytes, table_bytes);

  printf("KV utilization: v3 %.2f%% v4 %.2f%% memory savings %.2f%%\n",
       100.0 * useful_bytes / contiguous_bytes,
       100.0 * useful_bytes / paged_bytes,
       100.0 * (1.0 - (paged_bytes + table_bytes) / contiguous_bytes));

  printf("attention throughput: v3 %.2f tokens/s v4 %.2f tokens/s\n",
       1000.0 * B / t3_k.median, 1000.0 * B / t4_k.median);

  if (raw) fclose(raw);
  cudaFree(dq); cudaFree(ds); cudaFree(dout); cudaFree(dlens);
  cudaFree(dk_paged); cudaFree(dv_paged); cudaFree(dtable);
  cudaFreeHost(hq); cudaFreeHost(hk); cudaFreeHost(hv); cudaFreeHost(hout); cudaFreeHost(hlens);
  return pass ? 0 : 1;
}
