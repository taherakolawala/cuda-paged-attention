#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#include "cuda_check.h"
#include "v5_fused.h"
#include "warp_reduce.h"

namespace {

constexpr int kThreadsPerBlock = 128;
constexpr int kWarps = kThreadsPerBlock / 32;
constexpr int kTile = 32;
constexpr int kMaxDPerThread = 4;

// one block per (b, h, split): 32-token tiles, scores kept in shared memory, online softmax over tiles
__global__ void fused_attention(const float* q, const float* k_cache, const float* v_cache, const int* seq_lens,
                                float* out, float* part_m, float* part_l, float* part_acc, int H, int L_max,
                                int D, int chunk, float scale, int inject_bug) {
  extern __shared__ float q_s[];
  __shared__ float s_tile[kTile];
  __shared__ float s_max;

  const size_t bh = blockIdx.x;
  const int split = blockIdx.y, splits = gridDim.y;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int len = seq_lens[bh / H];
  const int start = split * chunk;
  int end = min(start + chunk, len);
  if (inject_bug) end--;

  const float* k_head = k_cache + bh * L_max * D;
  const float* v_head = v_cache + bh * L_max * D;

  for (int d = threadIdx.x; d < D; d += kThreadsPerBlock) q_s[d] = q[bh * D + d];
  __syncthreads();

  float m = -INFINITY, l = 0.0f;
  float acc[kMaxDPerThread] = {};

  for (int t0 = start; t0 < end; t0 += kTile) {
    const int n = min(kTile, end - t0);

    for (int i = warp; i < n; i += kWarps) {
      const float* k_row = k_head + (size_t)(t0 + i) * D;
      float dot = 0.0f;
      for (int d = lane; d < D; d += 32) dot += q_s[d] * k_row[d];
      dot = warp_sum(dot);
      if (lane == 0) s_tile[i] = dot * scale;
    }
    __syncthreads();

    if (warp == 0) {
      float s = lane < n ? s_tile[lane] : -INFINITY;
      float new_m = fmaxf(m, warp_max(s));
      if (lane < n) s_tile[lane] = expf(s - new_m);
      if (lane == 0) s_max = new_m;
    }
    __syncthreads();

    const float correction = expf(m - s_max);
    m = s_max;
    l *= correction;
#pragma unroll
    for (int k = 0; k < kMaxDPerThread; ++k) acc[k] *= correction;

    for (int i = 0; i < n; ++i) {
      const float p = s_tile[i];
      const float* v_row = v_head + (size_t)(t0 + i) * D;
      l += p;
#pragma unroll
      for (int k = 0; k < kMaxDPerThread; ++k) {
        const int d = threadIdx.x + k * kThreadsPerBlock;
        if (d < D) acc[k] += p * v_row[d];
      }
    }
    __syncthreads();
  }

  const size_t slot = bh * splits + split;
  if (splits > 1 && threadIdx.x == 0) {
    part_m[slot] = m;
    part_l[slot] = l;
  }
#pragma unroll
  for (int k = 0; k < kMaxDPerThread; ++k) {
    const int d = threadIdx.x + k * kThreadsPerBlock;
    if (d >= D) continue;
    if (splits == 1) out[bh * D + d] = acc[k] / l;
    else part_acc[slot * D + d] = acc[k];
  }
}

// same as fused_attention over the paged cache: lanes take neighbouring tokens for K, threads take neighbouring d for V
__global__ void fused_attention_paged(const float* q, const float* k_paged, const float* v_paged,
                                      const int* block_table, const int* seq_lens, float* out, float* part_m,
                                      float* part_l, float* part_acc, int H, int D, int page_size, int max_pages,
                                      int chunk, float scale, int inject_bug) {
  extern __shared__ float q_s[];
  __shared__ float s_tile[kTile];
  __shared__ float s_part[kWarps][kTile];
  __shared__ int s_page[kTile];
  __shared__ float s_max;

  const size_t bh = blockIdx.x;
  const int b = bh / H, h = bh % H;
  const int split = blockIdx.y, splits = gridDim.y;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int len = seq_lens[b];
  const int start = split * chunk;
  int end = min(start + chunk, len);
  if (inject_bug) end--;

  const int* pages = block_table + (size_t)b * max_pages;

  for (int d = threadIdx.x; d < D; d += kThreadsPerBlock) q_s[d] = q[bh * D + d];
  __syncthreads();

  float m = -INFINITY, l = 0.0f;
  float acc[kMaxDPerThread] = {};

  for (int t0 = start; t0 < end; t0 += kTile) {
    const int n = min(kTile, end - t0);

    if (threadIdx.x < n) s_page[threadIdx.x] = pages[(t0 + threadIdx.x) / page_size];
    __syncthreads();

    // K layout: [page][head][dimension][offset].
    float partial = 0.0f;
    if (lane < n) {
      const int offset = (t0 + lane) % page_size;
      const float* k_col = k_paged + ((size_t)s_page[lane] * H + h) * D * page_size + offset;
      for (int d = warp; d < D; d += kWarps) partial += q_s[d] * k_col[(size_t)d * page_size];
    }
    s_part[warp][lane] = partial;
    __syncthreads();

    if (threadIdx.x < n) {
      float dot = 0.0f;
      for (int w = 0; w < kWarps; ++w) dot += s_part[w][threadIdx.x];
      s_tile[threadIdx.x] = dot * scale;
    }
    __syncthreads();

    if (warp == 0) {
      float s = lane < n ? s_tile[lane] : -INFINITY;
      float new_m = fmaxf(m, warp_max(s));
      if (lane < n) s_tile[lane] = expf(s - new_m);
      if (lane == 0) s_max = new_m;
    }
    __syncthreads();

    const float correction = expf(m - s_max);
    m = s_max;
    l *= correction;
#pragma unroll
    for (int k = 0; k < kMaxDPerThread; ++k) acc[k] *= correction;

    // V layout: [page][head][offset][dimension].
    for (int i = 0; i < n; ++i) {
      const float p = s_tile[i];
      const int offset = (t0 + i) % page_size;
      const float* v_row = v_paged + (((size_t)s_page[i] * H + h) * page_size + offset) * D;
      l += p;
#pragma unroll
      for (int k = 0; k < kMaxDPerThread; ++k) {
        const int d = threadIdx.x + k * kThreadsPerBlock;
        if (d < D) acc[k] += p * v_row[d];
      }
    }
    __syncthreads();
  }

  const size_t slot = bh * splits + split;
  if (splits > 1 && threadIdx.x == 0) {
    part_m[slot] = m;
    part_l[slot] = l;
  }
#pragma unroll
  for (int k = 0; k < kMaxDPerThread; ++k) {
    const int d = threadIdx.x + k * kThreadsPerBlock;
    if (d >= D) continue;
    if (splits == 1) out[bh * D + d] = acc[k] / l;
    else part_acc[slot * D + d] = acc[k];
  }
}

// one block per (b, h): rescale each split's sum and acc to the global max and add them up
__global__ void combine_splits(const float* part_m, const float* part_l, const float* part_acc, float* out,
                               int splits, int D) {
  const size_t bh = blockIdx.x;
  const float* m = part_m + bh * splits;
  const float* l = part_l + bh * splits;
  const float* acc = part_acc + bh * splits * D;

  float max_m = -INFINITY;
  for (int s = 0; s < splits; ++s) max_m = fmaxf(max_m, m[s]);

  float total = 0.0f;
  for (int s = 0; s < splits; ++s) total += l[s] * expf(m[s] - max_m);

  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float sum = 0.0f;
    for (int s = 0; s < splits; ++s) sum += acc[(size_t)s * D + d] * expf(m[s] - max_m);
    out[bh * D + d] = sum / total;
  }
}

void check_args(int D, int splits, const V5Workspace& ws) {
  if (D > kThreadsPerBlock * kMaxDPerThread || splits < 1 || splits > ws.max_splits) {
    fprintf(stderr, "v5: need D <= %d and 1 <= splits <= %d\n", kThreadsPerBlock * kMaxDPerThread, ws.max_splits);
    exit(1);
  }
}

int chunk_size(int L_max, int splits) {
  const int chunk = (L_max + splits - 1) / splits;
  return (chunk + kTile - 1) / kTile * kTile;
}

void combine_if_needed(const V5Workspace& ws, float* out, int B, int H, int D, int splits) {
  if (splits == 1) return;
  combine_splits<<<B * H, kThreadsPerBlock>>>(ws.m, ws.l, ws.acc, out, splits, D);
  CHECK(cudaGetLastError());
}

}  // namespace

int v5_auto_splits(int B, int H, int L_max, int D) {
  int device, sms, blocks_per_sm;
  CHECK(cudaGetDevice(&device));
  CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, fused_attention, kThreadsPerBlock,
                                                      D * sizeof(float)));

  const int heads = B * H;
  const int target_blocks = 2 * blocks_per_sm * sms;
  const int splits = (target_blocks + heads - 1) / heads;
  const int max_by_length = std::max(1, L_max / (4 * kTile));
  return std::max(1, std::min(splits, max_by_length));
}

V5Workspace v5_alloc(int B, int H, int D, int max_splits) {
  V5Workspace ws{nullptr, nullptr, nullptr, max_splits};
  const size_t slots = (size_t)B * H * max_splits;
  CHECK(cudaMalloc(&ws.m, slots * sizeof(float)));
  CHECK(cudaMalloc(&ws.l, slots * sizeof(float)));
  CHECK(cudaMalloc(&ws.acc, slots * D * sizeof(float)));
  return ws;
}

void v5_free(V5Workspace& ws) {
  CHECK(cudaFree(ws.m));
  CHECK(cudaFree(ws.l));
  CHECK(cudaFree(ws.acc));
  ws = V5Workspace{nullptr, nullptr, nullptr, 0};
}

float v5_theoretical_occupancy(int D) {
  int device, blocks, max_threads;
  CHECK(cudaGetDevice(&device));
  CHECK(cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerMultiProcessor, device));
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fused_attention, kThreadsPerBlock,
                                                      D * sizeof(float)));
  return (float)(blocks * kThreadsPerBlock) / max_threads;
}

void v5_fused_attention(const float* q, const float* k_cache, const float* v_cache, const int* seq_lens,
                        float* out, const V5Workspace& ws, int splits, int B, int H, int L_max, int D,
                        float scale, bool inject_bug) {
  check_args(D, splits, ws);
  const int chunk = chunk_size(L_max, splits);
  const int used = (L_max + chunk - 1) / chunk;

  fused_attention<<<dim3(B * H, used), kThreadsPerBlock, D * sizeof(float)>>>(
      q, k_cache, v_cache, seq_lens, out, ws.m, ws.l, ws.acc, H, L_max, D, chunk, scale, inject_bug);
  CHECK(cudaGetLastError());
  combine_if_needed(ws, out, B, H, D, used);
}

void v5_fused_attention_paged(const float* q, const float* k_paged, const float* v_paged,
                              const int* block_table, const int* seq_lens, float* out,
                              const V5Workspace& ws, int splits, int B, int H, int L_max, int D,
                              int page_size, int max_pages, float scale, bool inject_bug) {
  check_args(D, splits, ws);
  const int chunk = chunk_size(L_max, splits);
  const int used = (L_max + chunk - 1) / chunk;

  fused_attention_paged<<<dim3(B * H, used), kThreadsPerBlock, D * sizeof(float)>>>(
      q, k_paged, v_paged, block_table, seq_lens, out, ws.m, ws.l, ws.acc, H, D, page_size, max_pages, chunk,
      scale, inject_bug);
  CHECK(cudaGetLastError());
  combine_if_needed(ws, out, B, H, D, used);
}
