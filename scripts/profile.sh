#!/bin/bash
mkdir -p logs
ncu --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section LaunchStats \
    -k regex:"scaled_dot_product|softmax|weighted_sum|transpose" -c 8 \
    -o logs/v1_v2_profile -f ./bench_v2 16 32 1000 128 1 1 0 > /dev/null
ncu --import logs/v1_v2_profile.ncu-rep --print-summary per-kernel > logs/ncu_summary.txt
