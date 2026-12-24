#!/usr/bin/env bash
# Build and benchmark the Rust port: N full runs of the program (default 5),
# then median/min/max decode tok/sec from the "tok/sec" line of each run.
set -euo pipefail
cd "$(dirname "$0")"
# --llvm: the Forge backend's codegen is ~25-35% slower than LLVM for this
# compute-bound decode loop (measured on M5 Ultra: 3.93M vs 5.27M tok/sec).
# Build with LLVM so the benchmark reflects real throughput, not backend choice.
forge build --release --llvm
runs=${1:-5}
rm -f run-*.log
for i in $(seq 1 "$runs"); do
  ./target/release/microgpt ../data/names.txt > "run-$i.log" 2>&1
  grep -E 'num docs|vocab size|num params|tok/sec' "run-$i.log"
done
grep -h 'tok/sec' run-*.log | awk '{print $(NF-1)}' | sort -n |
  awk '{a[NR]=$1} END {printf "\nmedian %d tok/sec over %d runs (min %d, max %d)\n", a[int((NR+1)/2)], NR, a[1], a[NR]}'