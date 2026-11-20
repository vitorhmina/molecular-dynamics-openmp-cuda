#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/2_compiler_flags/flags.o%j
#SBATCH --error=../results/raw/2_compiler_flags/flags.e%j

# 2) Variant 1 (variants/var1_reduction) at 48 threads, 2 repeats:
#    compiler flags, then OMP_WAIT_POLICY.
# Submit from benchmarks/ in a clone of the repo:  sbatch 2_compiler_flags.sh

source ./common.sh

SRC=$ROOT/variants/var1_reduction/src/MD.cpp
export OMP_NUM_THREADS=48 OMP_SCHEDULE=static,1

echo "== Compiler flags (48 threads) =="
i=0
while read -r flags; do
  i=$((i+1))
  g++ $flags -fopenmp $SRC -lm -o md_f$i
  for rep in 1 2; do timed "flags='$flags' rep=$rep" md_f$i; done
done <<'LIST'
-O2 -ffast-math
-O3
-O3 -ffast-math
-O3 -ffast-math -march=native
-O3 -ffast-math -march=native -funroll-loops
LIST

echo "== OMP_WAIT_POLICY (flags: -O3 -ffast-math) =="
g++ -O3 -ffast-math -fopenmp $SRC -lm -o md_w
for p in passive active; do
  export OMP_WAIT_POLICY=$p
  for rep in 1 2; do timed "wait=$p rep=$rep" md_w; done
done
echo "done"
