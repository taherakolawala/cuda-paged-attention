#pragma once

struct V5Workspace {
  float* m;
  float* l;
  float* acc;
  int max_splits;
};

int v5_auto_splits(int B, int H, int L_max, int D);
V5Workspace v5_alloc(int B, int H, int D, int max_splits);
void v5_free(V5Workspace& ws);
float v5_theoretical_occupancy(int D);

void v5_fused_attention(const float* q, const float* k_cache, const float* v_cache, const int* seq_lens,
                        float* out, const V5Workspace& ws, int splits, int B, int H, int L_max, int D,
                        float scale, bool inject_bug);

void v5_fused_attention_paged(const float* q, const float* k_paged, const float* v_paged,
                              const int* block_table, const int* seq_lens, float* out,
                              const V5Workspace& ws, int splits, int B, int H, int L_max, int D,
                              int page_size, int max_pages, float scale, bool inject_bug);
