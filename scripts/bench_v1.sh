#!/bin/bash
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
mkdir -p logs
raw=logs/v1_raw.csv
echo "version,phase,B,H,L_max,D,seed,rep,ms" > $raw
for seed in 1 2; do
  ./bench_v1 3 4 37 65 $seed 20 5 $raw
  echo
done
for cfg in "8 8 512 128" "16 32 1000 128" "32 32 2048 128" "32 32 4096 128"; do
  ./bench_v1 $cfg 1 20 5 $raw
  echo
done
for t in memcheck racecheck initcheck; do
  echo "== compute-sanitizer $t"
  compute-sanitizer --tool $t ./bench_v1 3 4 37 65 1 1 0 | tail -1
done
