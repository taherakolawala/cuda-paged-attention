#include <random>
#include "inputs.h"

// raw mt19937 bits instead of std distributions so values match across compilers
static float unit(std::mt19937& rng) { return (rng() >> 8) * (2.0f / 16777216.0f) - 1.0f; }

size_t AttentionInputs::total_tokens() const {
  size_t n = 0;
  for (int len : seq_lens) n += len;
  return n;
}

AttentionInputs make_inputs(int B, int H, int L_max, int D, uint32_t seed, LenMode mode) {
  AttentionInputs in{B, H, L_max, D, seed};
  std::mt19937 rng(seed);
  size_t nq = (size_t)B * H * D, nkv = (size_t)B * H * L_max * D;

  in.seq_lens.resize(B);
  for (int b = 0; b < B; b++) in.seq_lens[b] = mode == LenMode::Full ? L_max : 1 + rng() % L_max;
  in.seq_lens[0] = L_max;

  in.q.resize(nq);
  in.k_cache.assign(nkv, 0.0f);
  in.v_cache.assign(nkv, 0.0f);
  for (auto& x : in.q) x = unit(rng);
  for (size_t bh = 0; bh < (size_t)B * H; bh++) {
    size_t len = in.seq_lens[bh / H];
    for (size_t i = 0; i < len * D; i++) in.k_cache[bh * L_max * D + i] = unit(rng);
    for (size_t i = 0; i < len * D; i++) in.v_cache[bh * L_max * D + i] = unit(rng);
  }
  return in;
}
