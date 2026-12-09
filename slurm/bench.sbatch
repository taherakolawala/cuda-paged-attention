#!/usr/bin/env bash
#SBATCH --job-name=v5-bench
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm-%x-%j.out

source "$SLURM_SUBMIT_DIR/slurm/env.sh" "$@"
make bandwidth
raw="$run_dir/v5_raw.csv"
log="$run_dir/v5_bench.txt"
echo "version,phase,B,H,L_max,D,seed,rep,ms" > "$raw"
: > "$log"

./bandwidth 1024 20 | tee -a "$log"

for seed in 1 2; do
  ./bench_v5 3 4 37 65 "$seed" 16 20 5 "$raw" | tee -a "$log"
done

for cfg in "8 8 512 128" "16 32 1000 128" "32 32 2048 128" "32 32 4096 128" "32 32 2048 64" "32 32 2048 256"; do
  for page in 8 16 32 64; do
    ./bench_v5 $cfg 1 "$page" 20 5 "$raw" | tee -a "$log"
  done
done

for cfg in "1 32 4096 128" "4 32 4096 128" "32 32 4096 128"; do
  for splits in 1 2 4 8 16; do
    ./bench_v5 $cfg 1 16 20 5 "$raw" "$splits" | tee -a "$log"
  done
done
