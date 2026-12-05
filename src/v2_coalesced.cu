#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include "cuda_check.h"
#include "v2_coalesced.h"

#define FULL_MASK 0xffffffffu

__device__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(FULL_MASK, v, off);
  return v;
}

__device__ float warp_max(float v) {
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, off));
  return v;
}

__device__ float block_sum(float v, float* red) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  v = warp_sum(v);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  v = lane < blockDim.x / 32 ? red[lane] : 0.0f;
  v = warp_sum(v);
  __syncthreads();
  return v;
}

__device__ float block_max(float v, float* red) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  v = warp_max(v);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  v = lane < blockDim.x / 32 ? red[lane] : -INFINITY;
  v = warp_max(v);
  __syncthreads();
  return v;
}

// one warp per (b, h, t): lanes stride across d so each k row is one coalesced read
__global__ void scaled_dot_product_warp(const float* q, const float* k_cache, const int* seq_lens,
                                        float* scores, int B, int H, int L_max, int D, float scale) {
  size_t row = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int lane = threadIdx.x % 32;
  if (row >= (size_t)B * H * L_max) return;

  int t = row % L_max;
  size_t bh = row / L_max;
  if (t >= seq_lens[bh / H]) {
    if (lane == 0) scores[row] = -INFINITY;
    return;
  }

  const float* q_row = q + bh * D;
  const float* k_row = k_cache + row * D;
  float sum = 0.0f;
  for (int d = lane; d < D; d += 32) sum += q_row[d] * k_row[d];
  sum = warp_sum(sum);
  if (lane == 0) scores[row] = sum * scale;
}

// 32x32 shared-memory tiled transpose of each head's k from [t][d] to [d][t]
__global__ void transpose_k(const float* k_cache, float* k_t, int L_max, int D) {
  __shared__ float tile[32][33];
  size_t head = (size_t)blockIdx.z * L_max * D;
  int t0 = blockIdx.y * 32, d0 = blockIdx.x * 32;

  for (int i = threadIdx.y; i < 32; i += blockDim.y) {
    int t = t0 + i, d = d0 + threadIdx.x;
    if (t < L_max && d < D) tile[i][threadIdx.x] = k_cache[head + (size_t)t * D + d];
  }
  __syncthreads();
  for (int i = threadIdx.y; i < 32; i += blockDim.y) {
    int d = d0 + i, t = t0 + threadIdx.x;
    if (t < L_max && d < D) k_t[head + (size_t)d * L_max + t] = tile[threadIdx.x][i];
  }
}

// one thread per (b, h, t) over transposed k: neighbouring threads read neighbouring t
__global__ void scaled_dot_product_kt(const float* q, const float* k_t, const int* seq_lens,
                                      float* scores, int B, int H, int L_max, int D, float scale) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)B * H * L_max) return;

  int t = idx % L_max;
  size_t bh = idx / L_max;
  if (t >= seq_lens[bh / H]) {
    scores[idx] = -INFINITY;
    return;
  }

  const float* q_row = q + bh * D;
  const float* k_col = k_t + bh * D * L_max + t;
  float sum = 0.0f;
  for (int d = 0; d < D; d++) sum += q_row[d] * k_col[(size_t)d * L_max];
  scores[idx] = sum * scale;
}

// one block per (b, h) row: threads stride across t (coalesced), block reductions for max and sum
__global__ void softmax_block(float* scores, const int* seq_lens, int H, int L_max) {
  __shared__ float red[32];
  float* row = scores + (size_t)blockIdx.x * L_max;
  int len = seq_lens[blockIdx.x / H];

  float m = -INFINITY;
  for (int t = threadIdx.x; t < len; t += blockDim.x) m = fmaxf(m, row[t]);
  m = block_max(m, red);

  float s = 0.0f;
  for (int t = threadIdx.x; t < len; t += blockDim.x) {
    float e = expf(row[t] - m);
    row[t] = e;
    s += e;
  }
  float inv_sum = 1.0f / block_sum(s, red);
  for (int t = threadIdx.x; t < len; t += blockDim.x) row[t] *= inv_sum;
}

static int blocks_for(size_t n, int block) { return (int)((n + block - 1) / block); }

void v2_scaled_dot_product(const float* q, const float* k_cache, const int* seq_lens, float* scores,
                           int B, int H, int L_max, int D, float scale) {
  const int block = 256;
  scaled_dot_product_warp<<<blocks_for((size_t)B * H * L_max * 32, block), block>>>(
      q, k_cache, seq_lens, scores, B, H, L_max, D, scale);
  CHECK(cudaGetLastError());
}

void v2_transpose_k(const float* k_cache, float* k_t, int B, int H, int L_max, int D) {
  dim3 block(32, 8);
  dim3 grid((D + 31) / 32, (L_max + 31) / 32, B * H);
  transpose_k<<<grid, block>>>(k_cache, k_t, L_max, D);
  CHECK(cudaGetLastError());
}

void v2_scaled_dot_product_kt(const float* q, const float* k_t, const int* seq_lens, float* scores,
                              int B, int H, int L_max, int D, float scale) {
  const int block = 256;
  scaled_dot_product_kt<<<blocks_for((size_t)B * H * L_max, block), block>>>(
      q, k_t, seq_lens, scores, B, H, L_max, D, scale);
  CHECK(cudaGetLastError());
}

void v2_softmax(float* scores, const int* seq_lens, int B, int H, int L_max) {
  softmax_block<<<B * H, 256>>>(scores, seq_lens, H, L_max);
  CHECK(cudaGetLastError());
}
