#pragma once

void cpu_attention(const float* q, const float* k_cache, const float* v_cache, const int* seq_lens,
                   double* out, int B, int H, int L_max, int D);
