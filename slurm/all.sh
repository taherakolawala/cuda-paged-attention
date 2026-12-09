#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs
module load cuda/12.9.1
make bench_v5 bandwidth

run_dir=$(mktemp -d logs/run-XXXXXXXX)
output="$run_dir/slurm-%x-%j.out"
echo "Run directory $run_dir"

verify=$(sbatch --parsable --output="$output" slurm/verify.sbatch "$run_dir")
# Slurm may return jobid;cluster when federation is enabled.
dependency="afterok:${verify%%;*}"
bench=$(sbatch --parsable --output="$output" --dependency="$dependency" slurm/bench.sbatch "$run_dir")
sanitizer=$(sbatch --parsable --output="$output" --dependency="$dependency" slurm/sanitizer.sbatch "$run_dir")
profile=$(sbatch --parsable --output="$output" --dependency="$dependency" slurm/profile.sbatch "$run_dir")
echo "submitted verify=$verify bench=$bench sanitizer=$sanitizer profile=$profile"
