#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <vector>
#include <cuda_runtime.h>

#include "cuda_check.h"
#include "v6_multi_gpu.h"

std::vector<GPUShard> v6_alloc(
    const AttentionInputs& in,
    const PagedCache& cache,
    int B, int H, int L, int D,
    int P, int splits, int num_gpus) {

  int available;
  CHECK(cudaGetDeviceCount(&available));

  if (num_gpus < 1 || num_gpus > available || num_gpus > B || splits < 1) {
    fprintf(stderr, "v6: invalid GPU count or split count\n");
    exit(1);
  }

  std::vector<GPUShard> shards(num_gpus);

  const size_t q_per_request = (size_t)H * D;
  const size_t page_elements = (size_t)H * D * P;

  for (int g = 0; g < num_gpus; ++g) {
    GPUShard& s = shards[g];

    s.device = g;
    s.start_b = g * B / num_gpus;

    int end_b = (g + 1) * B / num_gpus;
    s.B = end_b - s.start_b;

    s.splits = splits;
    s.max_pages = cache.max_pages;

    size_t q_start = (size_t)s.start_b * q_per_request;
    size_t q_end = (size_t)end_b * q_per_request;

    s.q.assign(in.q.begin() + q_start, in.q.begin() + q_end);

    s.seq_lens.assign(in.seq_lens.begin() + s.start_b, in.seq_lens.begin() + end_b);

    s.block_table.assign((size_t)s.B * s.max_pages, -1);

    int local_page = 0;

    for (int b = 0; b < s.B; ++b) {
      int global_b = s.start_b + b;
      int len = s.seq_lens[b];
      int pages = (len + P - 1) / P;

      for (int lp = 0; lp < pages; ++lp) {
        int global_page =
            cache.block_table[(size_t)global_b * cache.max_pages + lp];

        if (global_page < 0 || (size_t)global_page >= cache.k.size() / page_elements || (size_t)global_page >= cache.v.size() / page_elements) {
          fprintf(stderr, "v6: invalid global page %d\n", global_page);
          exit(1);
        }

        s.block_table[(size_t)b * s.max_pages + lp] = local_page++;

        size_t offset = (size_t)global_page * page_elements;

        s.k.insert(s.k.end(), cache.k.begin() + offset, cache.k.begin() + offset + page_elements);

        s.v.insert(s.v.end(), cache.v.begin() + offset, cache.v.begin() + offset + page_elements);
      }
    }

    CHECK(cudaSetDevice(s.device));

    CHECK(cudaMalloc(&s.dq, s.q.size() * sizeof(float)));

    CHECK(cudaMalloc(&s.dk, s.k.size() * sizeof(float)));

    CHECK(cudaMalloc(&s.dv, s.v.size() * sizeof(float)));

    CHECK(cudaMalloc(&s.dout, s.q.size() * sizeof(float)));

    CHECK(cudaMalloc(&s.dlens, s.seq_lens.size() * sizeof(int)));

    CHECK(cudaMalloc(&s.dtable, s.block_table.size() * sizeof(int)));

    s.ws = v5_alloc(s.B, H, D, s.splits);

    size_t tokens = 0;
    for (int len : s.seq_lens)
      tokens += len;

    printf("GPU %d: requests [%d, %d), " "B=%d tokens=%zu pages=%d\n", s.device, s.start_b, end_b, s.B, tokens, local_page);
  }

  return shards;
}

void v6_upload(std::vector<GPUShard>& shards) {
  for (auto& s : shards) {
    CHECK(cudaSetDevice(s.device));

    CHECK(cudaMemcpy(s.dq, s.q.data(), s.q.size() * sizeof(float), cudaMemcpyHostToDevice));

    CHECK(cudaMemcpy(s.dk, s.k.data(), s.k.size() * sizeof(float), cudaMemcpyHostToDevice));

    CHECK(cudaMemcpy(s.dv, s.v.data(), s.v.size() * sizeof(float), cudaMemcpyHostToDevice));

    CHECK(cudaMemcpy(s.dlens, s.seq_lens.data(), s.seq_lens.size() * sizeof(int), cudaMemcpyHostToDevice));

    CHECK(cudaMemcpy(s.dtable, s.block_table.data(), s.block_table.size() * sizeof(int), cudaMemcpyHostToDevice));
  }
}

void v6_multi_gpu_attention(std::vector<GPUShard>& shards, int H, int L, int D, int P, float scale) {

  // Launch on every GPU before synchronizing.
  for (auto& s : shards) {
    CHECK(cudaSetDevice(s.device));

    v5_fused_attention_paged(
        s.dq,
        s.dk,
        s.dv,
        s.dtable,
        s.dlens,
        s.dout,
        s.ws,
        s.splits,
        s.B,
        H,
        L,
        D,
        P,
        s.max_pages,
        scale,
        false);
  }

  // Wait for all GPUs to finish.
  for (auto& s : shards) {
    CHECK(cudaSetDevice(s.device));
    CHECK(cudaDeviceSynchronize());
  }
}

void v6_download(
    std::vector<GPUShard>& shards,
    float* out, int H, int D) {

  for (auto& s : shards) {
    CHECK(cudaSetDevice(s.device));

    size_t offset = (size_t)s.start_b * H * D;
    size_t count = (size_t)s.B * H * D;

    CHECK(cudaMemcpy(out + offset, s.dout,count * sizeof(float),cudaMemcpyDeviceToHost));
  }
}

void v6_free(std::vector<GPUShard>& shards) {
  for (auto& s : shards) {
    CHECK(cudaSetDevice(s.device));

    v5_free(s.ws);

    CHECK(cudaFree(s.dq));
    CHECK(cudaFree(s.dk));
    CHECK(cudaFree(s.dv));
    CHECK(cudaFree(s.dout));
    CHECK(cudaFree(s.dlens));
    CHECK(cudaFree(s.dtable));
  }

  shards.clear();
  CHECK(cudaSetDevice(0));
}