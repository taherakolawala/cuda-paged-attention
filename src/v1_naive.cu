#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include "cuda_check.h"
#include "v1_naive.h"

// one thread per (b, h, t): scores = scale * q . k, padded slots set to -inf
__global__ void scaled_dot_product_naive(const float* q, const float* k_cache, const int* seq_lens,
                                         float* scores, int B, int H, int L_max, int D, float scale) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)B * H * L_max) return;

  int t = idx % L_max;
  size_t bh = idx / L_max;
  int b = bh / H;

  if (t >= seq_lens[b]) {
    scores[idx] = -INFINITY;
    return;
  }

  const float* q_row = q + bh * D;
  const float* k_row = k_cache + (bh * L_max + t) * D;
  float sum = 0.0f;
  for (int d = 0; d < D; d++) sum += q_row[d] * k_row[d];
  scores[idx] = sum * scale;
}

static int blocks_for(size_t n, int block) { return (int)((n + block - 1) / block); }

void v1_scaled_dot_product(const float* q, const float* k_cache, const int* seq_lens, float* scores,
                           int B, int H, int L_max, int D, float scale) {
  const int block = 256;
  scaled_dot_product_naive<<<blocks_for((size_t)B * H * L_max, block), block>>>(
      q, k_cache, seq_lens, scores, B, H, L_max, D, scale);
  CHECK(cudaGetLastError());
}
