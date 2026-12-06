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
#include "report.h"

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
  size_t nq = in.q.size(), nkv = in.k_cache.size(), ns = (size_t)B * H * L;
  size_t tokens = in.total_tokens();
  double flops = 4.0 * H * D * tokens;
  double sdp_bytes = 4.0 * ((double)H * D * tokens + nq + ns);
  double wsum_bytes = 4.0 * ((double)H * D * tokens + (double)H * tokens + nq);
  double kernel_bytes = 4.0 * (2.0 * H * D * tokens + 2.0 * nq);
  double e2e_bytes = 4.0 * (2.0 * nkv + 2.0 * nq) + sizeof(int) * B;

  float *dq, *dk, *dkt, *dv, *ds, *dout;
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
  bool pass = err_v1 < 1e-4 && err_v2 < 1e-4 && err_kt < 1e-4 && err_v3 < 1e-4;
  printf("B=%d H=%d L_max=%d D=%d seed=%u tokens=%zu reps=%d warmup=%d rel_l2 v1=%.3e v2=%.3e v2kt=%.3e v3=%.3e %s\n",
         B, H, L, D, seed, tokens, reps, warmup, err_v1, err_v2, err_kt, err_v3, pass ? "PASS" : "FAIL");

  TimingStats t1_sdp = time_gpu([&] { v1_scaled_dot_product(dq, dk, dlens, ds, B, H, L, D, scale); }, warmup, reps);
  TimingStats t2_sdp = time_gpu([&] { v2_scaled_dot_product(dq, dk, dlens, ds, B, H, L, D, scale); }, warmup, reps);
  TimingStats tkt_sdp = time_gpu([&] { v2_scaled_dot_product_kt(dq, dkt, dlens, ds, B, H, L, D, scale); }, warmup, reps);
  TimingStats t_tr = time_gpu([&] { v2_transpose_k(dk, dkt, B, H, L, D); }, warmup, reps);
  TimingStats t1_smx = time_gpu([&] { v1_softmax(ds, B, H, L); }, warmup, reps);
  TimingStats t2_smx = time_gpu([&] { v2_softmax(ds, dlens, B, H, L); }, warmup, reps);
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
  printf("speedup vs v1: sdp %.2fx  sdp_kt %.2fx  softmax %.2fx  kernels %.2fx  kernels_kt %.2fx\n",
         t1_sdp.median / t2_sdp.median, t1_sdp.median / tkt_sdp.median, t1_smx.median / t2_smx.median,
         t1_k.median / t2_k.median, t1_k.median / tkt_k.median);
  printf("speedup vs cpu: v2 kernels %.1fx  e2e pageable %.1fx  e2e pinned %.1fx\n", t_cpu.median / t2_k.median,
         t_cpu.median / t2_e2e.median, t_cpu.median / t2_e2e_pin.median);

  if (raw) fclose(raw);
  cudaFree(dq); cudaFree(dk); cudaFree(dkt); cudaFree(dv); cudaFree(ds); cudaFree(dout); cudaFree(dlens);
  cudaFreeHost(hq); cudaFreeHost(hk); cudaFreeHost(hv); cudaFreeHost(hout); cudaFreeHost(hlens);
  return pass ? 0 : 1;
}
