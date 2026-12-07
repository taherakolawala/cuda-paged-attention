#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>

#include "cuda_check.h"
#include "v4_paged_attn.h"

namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kScoresPerThread = 2;

__global__ void scaled_dot_product_paged(
    const float* q,
    const float* k_paged,
    const int* block_table,
    const int* seq_lens,
    float* scores,
    int B,
    int H,
    int L_max,
    int D,
    int page_size,
    int max_pages,
    float scale
) {
  const size_t total_scores = (size_t)B * H * L_max;

  const size_t first = (size_t)blockIdx.x * blockDim.x * kScoresPerThread + threadIdx.x;

  for (int i = 0; i < kScoresPerThread; ++i) {

    const size_t idx = first + i * blockDim.x;

    if (idx >= total_scores)
      continue;

    const int t = idx % L_max;
    const size_t bh = idx / L_max;

    const int b = bh / H;
    const int h = bh % H;

    // Mask invalid tokens.
    if (t >= seq_lens[b]) {
      scores[idx] = -INFINITY;
      continue;
    }

    // Logical-to-physical page translation.
    const int logical_page = t / page_size;
    const int offset = t % page_size;

    const int p = block_table[(size_t)b * max_pages + logical_page];

    const float* q_row = q + bh * D;

    // K layout: [page][head][dimension][offset].
    const float* k_col = k_paged + ((size_t)p * H + h) * D * page_size + offset;

    float sum = 0.0f;

    for (int d = 0; d < D; ++d) {sum += q_row[d] * k_col[(size_t)d * page_size];}

    scores[idx] = sum * scale;
  }
}

__global__ void weighted_sum_paged(
    const float* probs,
    const float* v_paged,
    const int* block_table,
    const int* seq_lens,
    float* out,
    int B,
    int H,
    int L_max,
    int D,
    int page_size,
    int max_pages
) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

  const size_t total_outputs = (size_t)B * H * D;

  if (idx >= total_outputs)
    return;

  const int d = idx % D;
  const size_t bh = idx / D;

  const int b = bh / H;
  const int h = bh % H;

  const int len = seq_lens[b];

  const float* prob_row = probs + bh * L_max;

  float acc = 0.0f;

  // Process an entire logical page before
  // performing another block-table lookup.
  const int pages = (len + page_size - 1) / page_size;

  for (int lp = 0; lp < pages; ++lp) {

    const int p = block_table[(size_t)b * max_pages + lp];

    const int first_token = lp * page_size;

    const int valid = min(page_size, len - first_token);

    const float* v_page = v_paged + ((size_t)p * H + h) * page_size * D;

    for (int offset = 0; offset < valid; ++offset) {

      int t = first_token + offset;

      acc += prob_row[t] * v_page[(size_t)offset * D + d];
    }
  }

  out[idx] = acc;
}

}  // namespace

void v4_scaled_dot_product(
    const float* q,
    const float* k_paged,
    const int* block_table,
    const int* seq_lens,
    float* scores,
    int B,
    int H,
    int L_max,
    int D,
    int page_size,
    int max_pages,
    float scale
) {
  const size_t total_scores = (size_t)B * H * L_max;

  const int scores_per_block = kThreadsPerBlock * kScoresPerThread;

  const int blocks = (int)((total_scores + scores_per_block - 1) / scores_per_block);

  scaled_dot_product_paged
      <<<blocks, kThreadsPerBlock>>>(
          q,
          k_paged,
          block_table,
          seq_lens,
          scores,
          B,
          H,
          L_max,
          D,
          page_size,
          max_pages,
          scale
      );

  CHECK(cudaGetLastError());
}

void v4_weighted_sum(
    const float* probs,
    const float* v_paged,
    const int* block_table,
    const int* seq_lens,
    float* out,
    int B,
    int H,
    int L_max,
    int D,
    int page_size,
    int max_pages
) {
  const size_t total_outputs = (size_t)B * H * D;

  const int blocks = (int)((total_outputs + kThreadsPerBlock - 1) / kThreadsPerBlock);

  weighted_sum_paged
      <<<blocks, kThreadsPerBlock>>>(
          probs,
          v_paged,
          block_table,
          seq_lens,
          out,
          B,
          H,
          L_max,
          D,
          page_size,
          max_pages
      );

  CHECK(cudaGetLastError());
}