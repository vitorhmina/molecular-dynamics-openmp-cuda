#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p dev-arm
#SBATCH -t 00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/8_optimised_variants/opt.o%j
#SBATCH --error=../results/raw/8_optimised_variants/opt.e%j

# 8) Answers to the WA1 feedback, all in one job on one A64FX node:
#   A) the three race-free strategies again, now on the optimised code and the V1.5 flags
#        reduction   = versions/v1_5_tuned_simd            private copies, each pair once
#        atomic      = variants/optimised/var2_atomic      shared array, each pair once
#        no_newton3  = variants/optimised/var3_no_newton3  no shared writes, each pair twice
#   B) what vectorisation is worth: V1.4, then V1.5 with 1, 2 and 8 doubles per instruction
#   C) the compiler's own report on the force loop of V1.4 and V1.5
# Submit from benchmarks/:  sbatch 8_optimised_variants.sh

source ./common.sh
BASE="-O3 -ffast-math -fopenmp -mcpu=a64fx"
F512="-msve-vector-bits=512"
DIV3="-mlow-precision-div --param=aarch64-double-recp-precision=3"

WORK=/dev/shm/opt_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
V14=$ROOT/versions/v1_4_tuned/src/MD.cpp
V15=$ROOT/versions/v1_5_tuned_simd/src/MD.cpp
# V1.5 without its "omp simd" line: with -fno-tree-vectorize, no vector instructions at all
grep -v "pragma omp simd" $V15 > $WORK/scalar.cpp

g++ $BASE $F512 $DIV3 $V15 -lm -o $WORK/md_reduction
g++ $BASE $F512 $DIV3 $ROOT/variants/optimised/var2_atomic/src/MD.cpp     -lm -o $WORK/md_atomic
g++ $BASE $F512 $DIV3 $ROOT/variants/optimised/var3_no_newton3/src/MD.cpp -lm -o $WORK/md_no_newton3
g++ $BASE       $V14 -lm -o $WORK/md_v1_4
g++ $BASE -fno-tree-vectorize $WORK/scalar.cpp -lm -o $WORK/md_v1_5_1wide
g++ $BASE       $V15 -lm -o $WORK/md_v1_5_2wide
g++ $BASE $F512 $V15 -lm -o $WORK/md_v1_5_8wide

echo "== C) compiler report =="
for v in V14 V15; do
  echo "-- $v"
  first=$(grep -n '^void computeAccelerations() {' ${!v} | cut -d: -f1)
  last=$(grep -n '^double VelocityVerlet(double dt, int iter, FILE \*fp) {' ${!v} | cut -d: -f1)
  g++ $BASE $F512 -fopt-info-vec-all -c ${!v} -o /dev/null 2>&1 |
    awk -F: -v a=$first -v b=$last '$2 >= a && $2 < b' |
    grep -E "optimized:|not vectorized|couldn't vectorize|complicated access" | sort -u | head -30
done

cd $WORK
INPUT=$WORK/inputdata.txt
export OMP_PLACES=cores OMP_PROC_BIND=spread

echo "== A) strategies =="
for t in 48 32 24 16 12 8 4 2 1; do
  export OMP_NUM_THREADS=$t
  for rep in 1 2 3; do
    for b in reduction no_newton3; do timed "strategy=$b threads=$t rep=$rep" md_$b; done
  done
done

echo "== B) vectorisation =="
for t in 48 1; do
  export OMP_NUM_THREADS=$t
  for b in v1_4 v1_5_1wide v1_5_2wide v1_5_8wide reduction; do
    timed "vector=$b threads=$t rep=1" md_$b
    perf stat -x, -e cycles,instructions -o stat.txt ./md_$b < $INPUT > /dev/null
    echo "perfstat=$b threads=$t $(grep -E 'cycles|instructions' stat.txt | awk -F, '{printf "%s=%s ", $3, $1}')"
  done
done

# Last, because it is by far the slowest: fewer thread counts and repeats.
echo "== A) strategies, atomic =="
for t in 48 24 12; do
  export OMP_NUM_THREADS=$t
  for rep in 1 2; do timed "strategy=atomic threads=$t rep=$rep" md_atomic; done
done
echo "done"
