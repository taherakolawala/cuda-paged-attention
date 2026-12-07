#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
make bench_v4
mkdir -p logs

raw=logs/v4_raw.csv
printf '%s\n' 'version,phase,B,H,L_max,D,seed,rep,ms' > "$raw"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

for seed in 1 2; do
  ./bench_v4 3 4 37 65 "$seed" 32 20 5 "$raw"
done

for cfg in "8 8 512 128" "16 32 1000 128" "32 32 2048 128" \
           "32 32 4096 128" "32 32 2048 64" "32 32 2048 256"; do
  read -r B H L D <<< "$cfg"
  for p in 8 16 32 64; do
    ./bench_v4 "$B" "$H" "$L" "$D" 1 "$p" 20 5 "$raw"
  done
done