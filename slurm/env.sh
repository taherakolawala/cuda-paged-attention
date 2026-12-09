#!/usr/bin/env bash
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
module load cuda/12.9.1
run_dir=${1:-logs/job-${SLURM_JOB_ID:?submit with sbatch}}
mkdir -p "$run_dir"
make bench_v5

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
nvcc --version | tail -1
