#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>

#include "cuda_check.h"
#include "v3_coarsened.h"

namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kScoresPerThread = 2;

__global__ void scaled_dot_product_coarsened(const float* q, const float* k_t, const int* seq_lens, float* scores, int B, int H, int L_max, int D, float scale) {
  const size_t total_scores = static_cast<size_t>(B) * H * L_max;
  const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x * kScoresPerThread + threadIdx.x;

  for (int i = 0; i < kScoresPerThread; ++i) {
    const size_t idx = first + i * blockDim.x;
    if (idx >= total_scores) continue;

    const int t = idx % L_max;
    const size_t bh = idx / L_max;
    if (t >= seq_lens[bh / H]) {
      scores[idx] = -INFINITY;
      continue;
    }

    const float* q_row = q + bh * D;
    const float* k_col = k_t + bh * D * L_max + t;
    float sum = 0.0f;
    for (int d = 0; d < D; ++d) {
      sum += q_row[d] * k_col[static_cast<size_t>(d) * L_max];
    }
    scores[idx] = sum * scale;
  }
}

}  

void v3_scaled_dot_product_kt(const float* q, const float* k_t, const int* seq_lens, float* scores, int B, int H, int L_max, int D, float scale) {
  const size_t total_scores = static_cast<size_t>(B) * H * L_max;
  const int scores_per_block = kThreadsPerBlock * kScoresPerThread;
  const int blocks = static_cast<int>((total_scores + scores_per_block - 1) / scores_per_block);
  scaled_dot_product_coarsened<<<blocks, kThreadsPerBlock>>>(
      q, k_t, seq_lens, scores, B, H, L_max, D, scale);
  CHECK(cudaGetLastError());
}