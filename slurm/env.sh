#!/usr/bin/env bash
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
module load cuda/12.9.1
mkdir -p logs
make bench_v5 bandwidth

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
nvcc --version | tail -1
