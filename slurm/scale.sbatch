#!/usr/bin/env bash
#SBATCH --job-name=v6-scale
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --gres=gpu:l4:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=00:30:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda/12.9.1

run_dir="logs/v6-scale-$SLURM_JOB_ID"
mkdir -p "$run_dir"
echo "Run directory $run_dir"
{
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
  nvcc --version | tail -1
  make bench_v6
  ./bench_v6 3 4 37 65 1 8 2 20 5 2 "$run_dir/ragged.csv"
  ./bench_v6 16 32 2048 128 1 16 2 20 5 2 "$run_dir/scaling.csv"
} 2>&1 | tee "$run_dir/v6_scaling.txt"
