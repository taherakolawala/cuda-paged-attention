#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs
module load cuda/12.9.1
make bench_v5 bandwidth

verify=$(sbatch --parsable slurm/verify.sbatch)
bench=$(sbatch --parsable --dependency=afterok:"$verify" slurm/bench.sbatch)
sanitizer=$(sbatch --parsable --dependency=afterok:"$verify" slurm/sanitizer.sbatch)
profile=$(sbatch --parsable --dependency=afterok:"$verify" slurm/profile.sbatch)
echo "submitted verify=$verify bench=$bench sanitizer=$sanitizer profile=$profile"
