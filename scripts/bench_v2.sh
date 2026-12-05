#!/bin/bash
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
mkdir -p logs
./bandwidth 1024 20
echo
raw=logs/v2_raw.csv
echo "version,phase,B,H,L_max,D,seed,rep,ms" > $raw
for seed in 1 2; do
  ./bench_v2 3 4 37 65 $seed 20 5 $raw
  echo
done
for cfg in "8 8 512 128" "16 32 1000 128" "32 32 2048 128" "32 32 4096 128" "32 32 2048 64" "32 32 2048 256"; do
  ./bench_v2 $cfg 1 20 5 $raw
  echo
done
for t in memcheck racecheck initcheck synccheck; do
  echo "== compute-sanitizer $t"
  compute-sanitizer --tool $t ./bench_v2 3 4 37 65 1 1 0 | tail -1
done
