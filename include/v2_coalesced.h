#pragma once

void v2_scaled_dot_product(const float* q, const float* k_cache, const int* seq_lens, float* scores,
                           int B, int H, int L_max, int D, float scale);
void v2_transpose_k(const float* k_cache, float* k_t, int B, int H, int L_max, int D);
void v2_scaled_dot_product_kt(const float* q, const float* k_t, const int* seq_lens, float* scores,
                              int B, int H, int L_max, int D, float scale);
void v2_softmax(float* scores, const int* seq_lens, int B, int H, int L_max);
