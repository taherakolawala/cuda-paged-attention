#!/usr/bin/env bash
#SBATCH --job-name=v5-profile
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm-%x-%j.out

source "$SLURM_SUBMIT_DIR/slurm/env.sh" "$@"

ncu --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section LaunchStats \
    -k regex:"scaled_dot_product|softmax|weighted_sum|transpose_k|fused_attention|combine_splits" \
    -o "$run_dir/v5_profile" -f ./bench_v5 16 32 1000 128 1 16 1 0 -
ncu --import "$run_dir/v5_profile.ncu-rep" --print-summary per-kernel > "$run_dir/ncu_summary_v5.txt"
