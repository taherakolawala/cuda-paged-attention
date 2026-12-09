#!/usr/bin/env bash
#SBATCH --job-name=v5-sanitizer
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm-%x-%j.out

source "$SLURM_SUBMIT_DIR/slurm/env.sh"
log=logs/v5_sanitizer.txt
: > "$log"

for splits in 1 2; do
  for tool in memcheck racecheck initcheck synccheck; do
    echo "== compute-sanitizer $tool splits=$splits" | tee -a "$log"
    compute-sanitizer --tool "$tool" ./bench_v5 3 4 37 65 1 8 1 0 - "$splits" 2>&1 | tail -2 | tee -a "$log" || true
  done
done
