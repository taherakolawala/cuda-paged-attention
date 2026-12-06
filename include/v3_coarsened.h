#pragma once

void v3_scaled_dot_product_kt(const float* q, const float* k_t, const int* seq_lens, float* scores, int B, int H, int L_max, int D, float scale);