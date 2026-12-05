#!/bin/bash
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
for s in 1 2; do
  ./smoke_v1 3 4 37 65 $s
  ./smoke_v1 8 8 512 128 $s
  ./smoke_v1 16 32 1000 128 $s
done
for t in memcheck racecheck initcheck; do
  echo "== $t"
  compute-sanitizer --tool $t ./smoke_v1 3 4 37 65 1 | tail -2
done
