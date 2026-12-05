#pragma once

void v1_scaled_dot_product(const float* q, const float* k_cache, const int* seq_lens, float* scores,
                           int B, int H, int L_max, int D, float scale);
void v1_softmax(float* scores, int B, int H, int L_max);
void v1_weighted_sum(const float* probs, const float* v_cache, const int* seq_lens, float* out,
                     int B, int H, int L_max, int D);
