#!/usr/bin/env bash
# Runs on any Linux machine (or WSL on Windows) with g++ and OpenMP: no Slurm, no modules.
# Called by the Makefile at the top of the repository:
#   make check     V1.5 built for this CPU, 5000 atoms: its last line of averages must equal
#                  the original program's (benchmarks/reference/ref_average.txt)
#   make speedup   the original program (V0) against V1.5 with ATOMS atoms (default 2000),
#                  on all the CPU's threads (set OMP_NUM_THREADS to change it)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
BUILD=$ROOT/build
INPUT=$ROOT/versions/v0_sequential/inputdata.txt
CXX=${CXX:-g++}
FLAGS="-O3 -ffast-math -march=native -Wno-unused-result"   # the x86 flags of the benchmarks, for this machine's CPU
mkdir -p "$BUILD"

build() {   # $1 = version folder, $2 = atoms, $3 = name of the binary, $4 = extra flags
  sed "s/MAXPART=5001/MAXPART=$2+1/; s/N = 5000;/N = $2;/" "versions/$1/src/MD.cpp" > "$BUILD/$3.cpp"
  $CXX $FLAGS $4 "$BUILD/$3.cpp" -lm -o "$BUILD/$3"
}

run_ms() {  # $1 = binary; prints the time of the whole program in ms
  local start end
  start=$(date +%s%N)
  (cd "$BUILD" && "./$1" < "$INPUT" > /dev/null)
  end=$(date +%s%N)
  echo $(( (end - start) / 1000000 ))
}

last_line() { tail -1 "$1" | tr -d '\r' | tr -s ' '; }

compare() { # $1 = reference file; stops with an error if the run's averages differ
  local got want
  got=$(last_line "$BUILD/cp_average.txt")
  want=$(last_line "$1")
  echo "  expected: $want"
  echo "  got:      $got"
  if [ "$got" != "$want" ]; then echo "FAIL: the averages differ"; exit 1; fi
}

case "${1:-}" in
  check)
    echo "Building V1.5 for this CPU (5000 atoms, 200 steps)..."
    build v1_5_tuned_simd 5000 md_v1_5 -fopenmp
    ms=$(run_ms md_v1_5)
    echo "Ran in $ms ms. Last line of averages (time, T, P, PV/nT, Z, V, N):"
    compare benchmarks/reference/ref_average.txt
    echo "PASS: same averages as the original program, in every printed digit"
    ;;
  speedup)
    n=${ATOMS:-2000}
    threads=${OMP_NUM_THREADS:-$(nproc)}
    echo "Building the original (V0) and V1.5 with $n atoms..."
    build v0_sequential "$n" md_v0 ""
    build v1_5_tuned_simd "$n" md_v1_5 -fopenmp
    t0=$(run_ms md_v0)
    v0_line=$(last_line "$BUILD/cp_average.txt")
    runs=()
    for rep in 1 2 3; do   # the CPU's clock speed changes from run to run: median of 3
      runs+=("$(OMP_NUM_THREADS=$threads run_ms md_v1_5)")
      if [ "$(last_line "$BUILD/cp_average.txt")" != "$v0_line" ]; then
        echo "FAIL: V1.5 and the original give different averages"; exit 1
      fi
    done
    t1=$(printf '%s\n' "${runs[@]}" | sort -n | sed -n 2p)
    echo "original (V0), 1 thread:  $t0 ms"
    echo "V1.5, $threads threads:   $t1 ms (median of ${runs[*]})"
    awk -v a="$t0" -v b="$t1" 'BEGIN { printf "speed-up: %.1fx, same averages in every printed digit\n", a / b }'
    ;;
  *)
    echo "usage: $0 check | speedup"; exit 1 ;;
esac
