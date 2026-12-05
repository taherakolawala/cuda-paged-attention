#pragma once
#include <cstdint>
#include <vector>

enum class LenMode { Full, Uniform };

struct AttentionInputs {
  int B, H, L_max, D;
  uint32_t seed;
  std::vector<float> q, k_cache, v_cache;
  std::vector<int> seq_lens;
  size_t total_tokens() const;
};

AttentionInputs make_inputs(int B, int H, int L_max, int D, uint32_t seed, LenMode mode);
