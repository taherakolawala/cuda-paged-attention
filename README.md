# GPU-Accelerated LLM Decoding with Paged KV Caching

## Project Overview

We will implement and optimize the decoding attention component of an LLM inference engine in CUDA C++, inspired by vLLM and PagedAttention. Our goal is to improve attention execution time, GPU memory utilization, and batched decoding throughput.

Rather than implement a full LLM, we will generate reproducible Q, K, and V tensors that simulate multiple requests with varying context lengths. Each implementation will compute scaled dot-product attention using the same logical inputs and be verified against a double-precision CPU reference.

## Implementation Plan

| Version | Implementation | Owner | Hypothesis |
|---|---|---|---|
| V0 | Double-precision CPU reference | Taher | Establish reference outputs for correctness. |
| V1 | Naive CUDA attention with contiguous KV caching | Taher | Establish a fair GPU performance baseline using separate score, softmax, and weighted-value kernels. |
| V2 | Optimization 1: Memory coalescing | Taher | Improve effective memory bandwidth through better KV layout and thread mapping. |
| V3 | Optimization 2: Tiling and kernel fusion | Pranav | Reduce intermediate global memory traffic and kernel launches using tiled attention and online softmax. |
| V4 | Optimization 3: Thread coarsening | Kartik | Improve per-thread work efficiency while balancing register usage and occupancy. |
| V5 | Optimization 4: PagedAttention | Kartik | Reduce wasted KV cache capacity through block-based allocation and block-table indexing. |

## Work Distribution

- **Pranav:** SLURM scripts, tiling and kernel fusion, and automated correctness checks.
- **Taher:** CPU reference, seeded input generation, naive GPU baseline, memory coalescing, and CUDA timing infrastructure.
- **Kartik:** Thread coarsening, PagedAttention, KV cache block allocator and block table.
- **Everyone:** Test and profile their implementations, maintain optimization logs, review each other's code, and collaborate on the Makefile, README, final report, and contribution statement,

## Build and Run

Tested on HiPerGator, NVIDIA L4, driver 580.178.04, `module load cuda/12.9.1`.
Flags: `-O3 -std=c++17 -arch=sm_89 -lineinfo`.

```
module load cuda/12.9.1
make                 # bench_v1, bench_v2, bandwidth
make regs            # per-kernel register / shared memory usage
srun --gpus=1 --cpus-per-task=4 --mem=32gb --time=00:30:00 --account=eel4930 --qos=eel4930 bash scripts/bench_v2.sh
srun --gpus=1 --cpus-per-task=4 --mem=32gb --time=00:15:00 --account=eel4930 --qos=eel4930 bash scripts/profile.sh
```

`./bench_v2 B H L_max D seed [reps=20] [warmup=5] [raw.csv]` verifies V1 and V2 against the CPU reference and prints per-kernel
and end-to-end timings. Raw logs are in `logs/`.

## Verification and Benchmarking

- Use FP32 GPU computations and a double-precision CPU reference; state compiler flags and justify the numerical error tolerance.
- Verify every version using relative L2 error (initial proposed tolerance: 1e-4, subject to validation), at least three sizes including a non-multiple size, and at least two random seeds. Demonstrate that an injected bug fails verification.
- Accept dimensions and seed at runtime. Run Compute Sanitizer and demonstrate zero errors on a non-multiple size.
- Benchmark on an NVIDIA L4 using CUDA events, warmup, and at least 10 timed repetitions. Report median and spread, kernel speedup against V1, and end-to-end workload speedup against the CPU reference including transfers.
- Vary sequence length, batch size, head dimension, and page size. Include variable-length requests and cache growth for the paging experiment.
- Compare contiguous and paged caching at equal workloads for kernel latency, and under equal cache memory budgets for supported batch size and measured attention-stage token throughput. Report reserved capacity, useful KV bytes, and allocator overhead. Do not present attention-only throughput as full-model generation throughput.

## Performance Analysis

For each optimization, record the hypothesis, before/after median timings, and explanation. Calculate baseline and final arithmetic intensity (FLOPs per byte read from global memory), achieved GB/s and GFLOP/s, and theoretical occupancy. Compare against the GPU's peak and measured memory-copy ceiling. Use Nsight Compute or controlled experiments to identify bottlenecks, and discuss at least one optimization attempt that did not improve performance.

## Deliverables

One-page proposal, shared source repository with hand-written CUDA kernels, Makefile and reproducible README (CUDA version, GPU, modules, flags and commands), 4–6 page report, raw timing logs, Compute Sanitizer log, Nsight Compute summary, group contribution statement, and individual AI-use disclosures.

**Scope:** Single GPU. Full LLM inference and multi-GPU execution are outside the planned scope. Performance improvements are hypotheses to be tested, not guaranteed results.

**Reference:** Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023, https://arxiv.org/abs/2309.06180.
