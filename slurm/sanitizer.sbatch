#!/usr/bin/env bash
#SBATCH --job-name=v5-sanitizer
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm-%x-%j.out

source "$SLURM_SUBMIT_DIR/slurm/env.sh" "$@"
log="$run_dir/v5_sanitizer.txt"
: > "$log"

status=0
for splits in 1 2; do
  for tool in memcheck racecheck initcheck synccheck; do
    echo "== compute-sanitizer $tool splits=$splits" | tee -a "$log"
    if ! compute-sanitizer --error-exitcode 1 --tool "$tool" \
        ./bench_v5 3 4 37 65 1 8 1 0 - "$splits" >> "$log" 2>&1; then
      echo "Compute Sanitizer or benchmark failed. See $log." | tee -a "$log"
      status=1
    fi
  done
done
exit "$status"
