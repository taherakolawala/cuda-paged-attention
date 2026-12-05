#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "cuda_check.h"
#include "cpu_reference.h"
#include "v1_naive.h"

int main(int argc, char** argv) {
  int B = argc > 1 ? atoi(argv[1]) : 3;
  int H = argc > 2 ? atoi(argv[2]) : 4;
  int L = argc > 3 ? atoi(argv[3]) : 37;
  int D = argc > 4 ? atoi(argv[4]) : 65;
  unsigned seed = argc > 5 ? (unsigned)atoi(argv[5]) : 1;
  srand(seed);

  size_t nq = (size_t)B * H * D, nkv = (size_t)B * H * L * D, ns = (size_t)B * H * L;
  std::vector<float> q(nq), k(nkv), v(nkv);
  std::vector<int> lens(B);
  auto rnd = [] { return 2.0f * rand() / RAND_MAX - 1.0f; };
  for (auto& x : q) x = rnd();
  for (auto& x : k) x = rnd();
  for (auto& x : v) x = rnd();
  for (int b = 0; b < B; b++) lens[b] = 1 + rand() % L;
  lens[0] = L;

  float *dq, *dk, *dv, *ds, *dout;
  int* dlens;
  CHECK(cudaMalloc(&dq, nq * sizeof(float)));
  CHECK(cudaMalloc(&dk, nkv * sizeof(float)));
  CHECK(cudaMalloc(&dv, nkv * sizeof(float)));
  CHECK(cudaMalloc(&ds, ns * sizeof(float)));
  CHECK(cudaMalloc(&dout, nq * sizeof(float)));
  CHECK(cudaMalloc(&dlens, B * sizeof(int)));
  CHECK(cudaMemcpy(dq, q.data(), nq * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dk, k.data(), nkv * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dv, v.data(), nkv * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dlens, lens.data(), B * sizeof(int), cudaMemcpyHostToDevice));

  v1_scaled_dot_product(dq, dk, dlens, ds, B, H, L, D, 1.0f / sqrtf((float)D));
  v1_softmax(ds, B, H, L);
  v1_weighted_sum(ds, dv, dlens, dout, B, H, L, D);
  CHECK(cudaDeviceSynchronize());

  std::vector<float> gpu(nq);
  CHECK(cudaMemcpy(gpu.data(), dout, nq * sizeof(float), cudaMemcpyDeviceToHost));
  std::vector<double> ref(nq);
  cpu_attention(q.data(), k.data(), v.data(), lens.data(), ref.data(), B, H, L, D);

  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < nq; i++) {
    double diff = gpu[i] - ref[i];
    num += diff * diff;
    den += ref[i] * ref[i];
  }
  double err = std::sqrt(num / den);
  bool pass = err < 1e-4;
  printf("B=%d H=%d L=%d D=%d seed=%u rel_l2=%.3e %s\n", B, H, L, D, seed, err, pass ? "PASS" : "FAIL");

  cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(ds); cudaFree(dout); cudaFree(dlens);
  return pass ? 0 : 1;
}
