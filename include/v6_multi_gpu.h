#pragma once

#include <vector>

#include "inputs.h"
#include "paged_cache.h"
#include "v5_fused.h"

struct GPUShard {
  int device = 0;
  int start_b = 0;
  int B = 0;
  int splits = 1;
  int max_pages = 0;

  std::vector<float> q;
  std::vector<float> k;
  std::vector<float> v;
  std::vector<int> seq_lens;
  std::vector<int> block_table;

  float* dq = nullptr;
  float* dk = nullptr;
  float* dv = nullptr;
  float* dout = nullptr;
  int* dlens = nullptr;
  int* dtable = nullptr;

  V5Workspace ws{};
};

std::vector<GPUShard> v6_alloc(const AttentionInputs& in, const PagedCache& cache, int B, int H, int L, int D, int P, int splits, int num_gpus);

void v6_upload(std::vector<GPUShard>& shards);

void v6_multi_gpu_attention(std::vector<GPUShard>& shards, int H, int L, int D, int P, float scale);

void v6_download(std::vector<GPUShard>& shards, float* out, int H, int D);

void v6_free(std::vector<GPUShard>& shards);