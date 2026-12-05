#include <cmath>
#include <cstddef>
#include <vector>
#include "cpu_reference.h"

void cpu_attention(const float* q, const float* k_cache, const float* v_cache, const int* seq_lens,
                   double* out, int B, int H, int L_max, int D) {
  double scale = 1.0 / std::sqrt((double)D);
  std::vector<double> s(L_max);
  for (int b = 0; b < B; b++)
    for (int h = 0; h < H; h++) {
      size_t bh = (size_t)b * H + h;
      int len = seq_lens[b];

      double mx = -INFINITY;
      for (int t = 0; t < len; t++) {
        double dot = 0.0;
        for (int d = 0; d < D; d++) dot += (double)q[bh * D + d] * k_cache[(bh * L_max + t) * D + d];
        s[t] = dot * scale;
        mx = std::fmax(mx, s[t]);
      }

      double sum = 0.0;
      for (int t = 0; t < len; t++) sum += (s[t] = std::exp(s[t] - mx));

      for (int d = 0; d < D; d++) {
        double acc = 0.0;
        for (int t = 0; t < len; t++) acc += s[t] * v_cache[(bh * L_max + t) * D + d];
        out[bh * D + d] = acc / sum;
      }
    }
}
