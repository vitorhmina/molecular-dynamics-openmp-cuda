#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p dev-arm
#SBATCH -t 00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/9_pairs_twice/twice.o%j
#SBATCH --error=../results/raw/9_pairs_twice/twice.e%j

# 9) "Each pair twice" was about 6x slower than V1.5 in job 8, as slow per pair as scalar code.
#    Compiles four equivalent ways to write its loop, saves the compiler report of each,
#    times them at 48 threads and runs the scaling test on the fastest one.
# Submit from benchmarks/:  sbatch 9_pairs_twice.sh

source ./common.sh
FINAL="-O3 -ffast-math -fopenmp -mcpu=a64fx -msve-vector-bits=512 -mlow-precision-div --param=aarch64-double-recp-precision=3"
WORK=/dev/shm/twice_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
LIST="two_loops component_loop soa soa_one_loop"

g++ $FINAL $ROOT/versions/v1_5_tuned_simd/src/MD.cpp -lm -o $WORK/md_v1_5
for c in $LIST; do
  f=$ROOT/variants/optimised/var3_candidates/$c.cpp
  g++ $FINAL $f -lm -o $WORK/md_$c
  echo "== compiler report: $c =="
  first=$(grep -n '^void computeAccelerations() {' $f | cut -d: -f1)
  last=$(grep -n '^double VelocityVerlet(double dt, int iter, FILE \*fp) {' $f | cut -d: -f1)
  g++ $FINAL -fopt-info-vec-all -c $f -o /dev/null 2>&1 |
    awk -F: -v a=$first -v b=$last '$2 >= a && $2 < b' |
    grep -E "optimized:|not vectorized|couldn't vectorize|unsupported|complicated" | sort -u | head -25
done

cd $WORK
INPUT=$WORK/inputdata.txt
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=48
echo "== 48 threads =="
for rep in 1 2 3; do
  for c in v1_5 $LIST; do timed "candidate=$c threads=48 rep=$rep" md_$c | tee -a times.txt; done
done
best=$(grep -v v1_5 times.txt | sed 's/candidate=\([^ ]*\).*time_ms=\([0-9]*\).*/\2 \1/' | sort -n | head -1)
echo "best: $best"
set -- $best
if [ "$1" -gt 1500 ]; then echo "no candidate is fast enough: scaling test skipped"; exit; fi

echo "== scaling of $2 =="
for t in 48 32 24 16 12 8 4 2 1; do
  export OMP_NUM_THREADS=$t
  for rep in 1 2 3; do timed "strategy=no_newton3 threads=$t rep=$rep" md_$2; done
done
perf stat -x, -e cycles,instructions -o stat.txt ./md_$2 < $INPUT > /dev/null
echo "perfstat=$2 threads=1 $(grep -E 'cycles|instructions' stat.txt | awk -F, '{printf "%s=%s ", $3, $1}')"
echo "done"
