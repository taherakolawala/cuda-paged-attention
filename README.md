# GPU-Accelerated LLM Decoding with Paged KV Caching

## Project Overview

We will implement and optimize the decoding attention component of an LLM inference engine in CUDA C++, inspired by vLLM and PagedAttention. Our goal is to improve attention execution time, GPU memory utilization, and batched decoding throughput.

Rather than implement a full LLM, we will generate reproducible Q, K, and V tensors that simulate multiple requests with varying context lengths. Each implementation will compute scaled dot-product attention using the same logical inputs and be verified against a double-precision CPU reference.

## Implementation

| Version | Implementation | Owner | Source |
|---|---|---|---|
| V0 | Double-precision CPU reference | Taher | `src/cpu_reference.cpp` |
| V1 | Naive CUDA attention: separate score, softmax, and weighted-sum kernels | Taher | `src/v1_naive.cu` |
| V2 | Memory coalescing: warp-per-token scores, block softmax, tiled K transpose | Taher | `src/v2_coalesced.cu` |
| V3 | Thread coarsening (2 scores per thread) | Kartik | `src/v3_coarsened.cu` |
| V4 | PagedAttention: block table, page allocator, paged score and weighted-sum kernels | Kartik | `src/v4_paged_attn.cu`, `src/paged_cache.cpp` |
| V5 | Tiling and kernel fusion: one kernel per (b, h, split) streams 32-token tiles, keeps scores in shared memory, online softmax, split-KV combine. Contiguous (`v5`) and paged (`v5p`) variants | Pranav | `src/v5_fused.cu` |

## Work Distribution

- **Pranav:** SLURM scripts, tiling and kernel fusion, and automated correctness checks.
- **Taher:** CPU reference, seeded input generation, naive GPU baseline, memory coalescing, and CUDA timing infrastructure.
- **Kartik:** Thread coarsening, PagedAttention, KV cache block allocator and block table, Multi-GPU stretch.
- **Everyone:** Test and profile their implementations, maintain optimization logs, review each other's code, and collaborate on the Makefile, README, final report, and contribution statement,

## Build and Run

Tested on HiPerGator, NVIDIA L4, driver 580.178.04, `module load cuda/12.9.1`.
Precision: FP32 on the GPU, FP64 CPU reference. Flags: `-O3 -std=c++17 -arch=sm_89 -lineinfo`.

```
module load cuda/12.9.1
make                 # bench_v1 .. bench_v5, bandwidth
make regs            # per-kernel register / shared memory usage
make bench_v6        # build batch-sharded multi-GPU attention
bash slurm/all.sh    # submits verify, then bench, sanitizer, and profile jobs
```

Each Slurm suite writes to `logs/run-*/`. Older V1–V4 logs are in `logs/legacy/`.

| Job | Output |
|---|---|
| `slurm/verify.sbatch` | `v5_verify.txt`: 4 sizes (2 ragged) x 2 seeds, plus `bug=1` runs that must FAIL |
| `slurm/bench.sbatch` | `v5_bench.txt`, `v5_raw.csv`: size, page-size, and split sweeps |
| `slurm/sanitizer.sbatch` | `v5_sanitizer.txt`: memcheck, racecheck, initcheck, synccheck on a ragged size |
| `slurm/profile.sbatch` | `ncu_summary_v5.txt`: Nsight Compute for V1–V5p kernels |

`./bench_v5 B H L_max D seed page_size [reps=20] [warmup=5] [raw.csv|-] [splits=0] [bug=0]`
verifies V1 through V5p against the CPU reference (relative L2 < 1e-4) and prints median, min, max,
and std over `reps` CUDA-event timings after `warmup` runs. `splits=0` picks the split count from occupancy.
`bug=1` drops the last token of every split and exits 0 only if the check catches it.

`/usr/bin/python3 -I -S scripts/collect.py logs/run-XXXXXXXX` generates `summary.csv` for a run.

## Multi-GPU Stretch

Run `sbatch slurm/scale.sbatch` from the project root. It runs the same seeded workloads on one and two L4s and saves the log and raw timings under `logs/v6-scale-<job-id>/`.


## Verification and Benchmarking

- Use FP32 GPU computations and a double-precision CPU reference; state compiler flags and justify the numerical error tolerance.
- Verify every version using relative L2 error (initial proposed tolerance: 1e-4, subject to validation), at least three sizes including a non-multiple size, and at least two random seeds. Demonstrate that an injected bug fails verification.
- Accept dimensions and seed at runtime. Run Compute Sanitizer and demonstrate zero errors on a non-multiple size.
- Benchmark on an NVIDIA L4 using CUDA events, warmup, and at least 10 timed repetitions. Report median and spread, kernel speedup against V1, and end-to-end workload speedup against the CPU reference including transfers.
- Vary sequence length, batch size, head dimension, and page size using variable-length requests.
- Compare contiguous and paged attention kernel latency on the same inputs.

## Performance Analysis

For each optimization, record the hypothesis, before/after median timings, and explanation. Calculate baseline and final arithmetic intensity (FLOPs per byte read from global memory), achieved GB/s and GFLOP/s, and theoretical occupancy. Compare against the GPU's peak and measured memory-copy ceiling. Use Nsight Compute or controlled experiments to identify bottlenecks, and discuss at least one optimization attempt that did not improve performance.

## Deliverables

One-page proposal, shared source repository with hand-written CUDA kernels, Makefile and reproducible README (CUDA version, GPU, modules, flags and commands), 4–6 page report, raw timing logs, Compute Sanitizer log, Nsight Compute summary, group contribution statement, and individual AI-use disclosures.

**Scope:** Single-GPU attention and multi-GPU batch sharding for stretch credit.

**Reference:** Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023, https://arxiv.org/abs/2309.06180.
