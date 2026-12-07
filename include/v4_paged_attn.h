#pragma once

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
);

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
);