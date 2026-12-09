#!/usr/bin/env bash
#SBATCH --job-name=v5-verify
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm-%x-%j.out

source "$SLURM_SUBMIT_DIR/slurm/env.sh" "$@"
log="$run_dir/v5_verify.txt"
: > "$log"
status=0

for cfg in "3 4 37 65" "7 5 300 96" "16 32 1000 128" "32 32 4096 128"; do
  for seed in 1 2; do
    ./bench_v5 $cfg "$seed" 16 1 0 - | grep -E "rel_l2" | tee -a "$log" || status=1
  done
done

for splits in 1 4; do
  ./bench_v5 3 4 37 65 1 8 1 0 - "$splits" 1 | tee -a "$log" || status=1
  ./bench_v5 16 32 1000 128 1 16 1 0 - "$splits" 1 | tee -a "$log" || status=1
done

grep -q "FAIL$" "$log" && status=1
grep -q "bug missed" "$log" && status=1
echo "verify status: $status" | tee -a "$log"
exit $status
