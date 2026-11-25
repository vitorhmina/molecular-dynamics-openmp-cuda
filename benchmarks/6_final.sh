#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p dev-arm
#SBATCH -t 01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/6_final/final.o%j
#SBATCH --error=../results/raw/6_final/final.e%j

# 6) Measurements for the final versions, all in ONE job on one A64FX node:
#   A) the steps from V1.4 to V1.5 at 48 threads, 5 runs each (what each change is worth)
#   B) strong scaling of V1.4, V1.5 and explored/parallel_merge from 1 to 48 threads, plus 64 and 96 threads
#      (more threads than cores), 3 runs each
#   C) hardware counters (perf stat: cycles, instructions) with 1 and 48 threads, and
#      where the time goes at 48 threads (perf record)
# Every run is compared with the original program: final averages (check=) and the
# number of equal digits per column in the last output line (digits).
# Runs execute in node-local memory (/dev/shm), so the shared file system adds no noise.
# Submit from benchmarks/:  sbatch 6_final.sh

source ./common.sh
REFOUT=$(tr -d '\r' < reference/ref_output.txt | tail -1)
SRC() { echo $ROOT/versions/$1/src/MD.cpp; }

BASE="-O3 -ffast-math -fopenmp -mcpu=a64fx"
F512="-msve-vector-bits=512"
DIV3="-mlow-precision-div --param=aarch64-double-recp-precision=3"

WORK=/dev/shm/final_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/
# Binary/log labels keep the names used when this job ran (results/raw/): md_v1_9* = V1.5
# (versions/v1_5_tuned_simd), md_v1_7 = versions/explored/parallel_merge.
# A) V1.4 as submitted before (its Makefile flags) and the steps towards V1.5
g++ $FLAGS                $(SRC v1_4_tuned)          -lm -o $WORK/md_v1_4
g++ $BASE                 $(SRC v1_4_tuned)          -lm -o $WORK/md_v1_4_a64fx
g++ $BASE                 $(SRC v1_5_tuned_simd)     -lm -o $WORK/md_v1_9_simd
g++ $BASE $F512           $(SRC v1_5_tuned_simd)     -lm -o $WORK/md_v1_9_simd512
g++ $BASE $F512 $DIV3     $(SRC v1_5_tuned_simd)     -lm -o $WORK/md_v1_9
g++ $BASE $F512 $DIV3     $(SRC explored/parallel_merge) -lm -o $WORK/md_v1_7
cd $WORK
INPUT=$WORK/inputdata.txt
lscpu | grep -E "Model name|^CPU\(s\)|NUMA node\(s\)"
command -v perf || echo "perf not found"

digits() {   # last line of cp_output.txt vs the original program's
  echo "$(tail -1 cp_output.txt) $REFOUT" | awk '
    function norm(s) { sub(/[eE].*/, "", s); gsub(/[-+.]/, "", s); sub(/^0+/, "", s); return s }
    {
      n = NF / 2; split("t T P KE PE TE", name, " "); out = ""; worst = 0
      for (k = 2; k <= n; k++) {
        a = norm($k); b = norm($(k + n)); m = 0
        while (m < length(b) && substr(a, m + 1, 1) == substr(b, m + 1, 1)) m++
        out = out sprintf(" %s=%d/%d", name[k], m, length(b))
        x = $k + 0; y = $(k + n) + 0; d = x - y; if (d < 0) d = -d
        s = (y < 0 ? -y : y); rel = (s > 0 ? d / s : d); if (rel > worst) worst = rel
      }
      printf "digits%s relerr=%.1e", out, worst
    }'
}

# Threads pinned to cores and spread over the 4 core groups (as in the Makefiles).
export OMP_PLACES=cores OMP_PROC_BIND=spread

echo "== A) steps at 48 threads =="
export OMP_NUM_THREADS=48
for rep in 1 2 3 4 5; do
  for b in v1_4 v1_4_a64fx v1_9_simd v1_9_simd512 v1_9 v1_7; do
    echo "$(timed "step=$b threads=48 rep=$rep" md_$b) $(digits)"
  done
done

echo "== B) strong scaling =="
for t in 1 2 4 8 12 16 24 32 48 64 96; do
  export OMP_NUM_THREADS=$t
  for rep in 1 2 3; do
    for b in v1_4 v1_9 v1_7; do
      echo "$(timed "version=$b threads=$t rep=$rep" md_$b) $(digits)"
    done
  done
done

echo "== C) hardware counters =="
for t in 1 48; do
  export OMP_NUM_THREADS=$t
  for b in v1_4 v1_9 v1_7; do
    perf stat -x, -e cycles,instructions -o stat.txt ./md_$b < $INPUT > /dev/null
    echo "perfstat=$b threads=$t $(grep -E 'cycles|instructions' stat.txt | awk -F, '{printf "%s=%s ", $3, $1}')"
  done
done
export OMP_NUM_THREADS=48
for b in v1_4 v1_9; do
  perf record -F 999 -o rec_$b.data ./md_$b < $INPUT > /dev/null 2> /dev/null
  echo "== perf record $b, 48 threads: share of samples per function =="
  perf report -i rec_$b.data --stdio --no-children --sort dso,sym 2> /dev/null | grep -E '^ +[0-9]' | head -15
done
echo "done"
