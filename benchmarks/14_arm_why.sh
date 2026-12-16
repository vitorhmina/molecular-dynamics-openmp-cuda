#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p dev-arm
#SBATCH -t 00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/14_arm_why/why.o%j
#SBATCH --error=../results/raw/14_arm_why/why.e%j

# 14) The two surprises of the size test (13) on the A64FX.
#   A) V1.5 took 43% longer than predicted with 10000 atoms, but not with 7000 or 14000.
#      Sizes around 10000 show if only that size is slow; 10000 atoms with longer arrays or
#      another thread stack size show if the cause is where the arrays sit in memory.
#   B) parallel_merge was 35% and 82% slower than predicted with 28000 and 40000 atoms.
#      Idea: one thread allocates and clears the private copies of ALL threads, so they are all
#      in the memory of one of the 4 groups of cores. "first_touch" is the same code, but each
#      thread clears its own copy first. If the idea is right, it removes the slowdown.
#      With 24 threads (6 per group, not 12) the copies of a group need half the cache.
#   C) Hardware counters of the fast and slow cases, and where the time goes in A.
# Submit from benchmarks/:  sbatch 14_arm_why.sh

source ./common.sh
source ./sizes_common.sh
FLAGS="-O3 -ffast-math -fopenmp -mcpu=a64fx -msve-vector-bits=512 -mlow-precision-div --param=aarch64-double-recp-precision=3"
REFS=$REFDIR
WORK=/dev/shm/why_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt

V15=v1_5_tuned_simd
PM=explored/parallel_merge
build() { g++ $FLAGS $WORK/src.cpp -lm -o $WORK/$1 || exit 1; }
A_SIZES="9000 9900 10000 10100 11000"
for n in $A_SIZES 28000 40000; do at_size $V15 $n > $WORK/src.cpp; build v15_$n; done
for pad in 64 500; do
  at_size $V15 10000 | sed "s/MAXPART=10000+1/MAXPART=10000+$pad/" > $WORK/src.cpp
  grep -q "MAXPART=10000+$pad;" $WORK/src.cpp || { echo "padding not applied"; exit 1; }
  build v15_10000_pad$pad
done
for n in 20000 28000 40000; do
  at_size $PM $n > $WORK/src.cpp; build pm_$n
  # calloc gives memory that no thread has touched yet
  sed -i -e 's/^\(static \)\?std::vector<double> fbuf;/static double *fbuf = 0;/' \
         -e 's/if (fbuf.empty()) fbuf.assign((size_t)omp_get_max_threads() \* 3 \* MAXPART, 0.0);/if (!fbuf) fbuf = (double*) calloc((size_t)omp_get_max_threads() * 3 * MAXPART, sizeof(double));/' $WORK/src.cpp
  [ $(grep -c "double \*fbuf = 0\|fbuf = (double\*) calloc" $WORK/src.cpp) = 2 ] || { echo "first_touch not applied"; exit 1; }
  build first_touch_$n
done

cd $WORK
INPUT=$WORK/inputdata.txt
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=48 OMP_STACKSIZE=16M
# Sizes without a saved reference are only timed (the point here is the time, not the result).
run() {   # $1 = label, $2 = binary, $3 = atoms
  if [ -f $REFS/avg_$3.txt ]; then timed_size "$1" $2 $3
  else REF=none; timed "$1" $2 | sed 's/check=MISMATCH/check=no_reference/'; fi
}

echo "== A: sizes around 10000 =="
for rep in 1 2 3; do
  for n in $A_SIZES; do run "test=sizes version=v1_5 atoms=$n rep=$rep" v15_$n $n; done
done
echo "== A: 10000 atoms, arrays in other places in memory =="
for rep in 1 2 3; do
  for p in 64 500; do run "test=padding version=v1_5 atoms=10000 pad=$p rep=$rep" v15_10000_pad$p 10000; done
  for s in 4100K 8M 16100K; do
    OMP_STACKSIZE=$s run "test=stack version=v1_5 atoms=10000 stack=$s rep=$rep" v15_10000 10000
  done
done

echo "== B: who clears the private copies =="
for rep in 1 2; do
  for n in 20000 28000 40000; do
    for b in pm first_touch; do run "test=touch version=$b atoms=$n threads=48 rep=$rep" ${b}_$n $n; done
  done
done
echo "== B: half the threads =="
for b in v15 pm first_touch; do
  OMP_NUM_THREADS=24 run "test=half version=$b atoms=40000 threads=24 rep=1" ${b}_40000 40000
done

echo "== C: counters, all threads together =="
# ARM event numbers: 03 = L1 refills, 17 = L2 refills, 23/24 = cycles stalled in front/back end
for b in v15_9000 v15_10000 v15_11000 v15_10000_pad500 v15_40000 pm_20000 pm_40000 first_touch_40000; do
  perf stat -x, -e cycles,instructions,r03,r17,r23,r24 -o stat.txt ./$b < $INPUT > /dev/null
  echo "perfstat=$b $(awk -F, '$3 != "" {printf "%s=%s ", $3, $1}' stat.txt)"
done
for b in v15_9000 v15_10000; do
  perf record -F 999 -o rec.data ./$b < $INPUT > /dev/null 2>&1
  echo "== perf record $b: share of samples per function =="
  perf report -i rec.data --stdio --no-children --sort dso,sym 2> /dev/null | grep -E '^ +[0-9]' | head -6
done
echo "done"
