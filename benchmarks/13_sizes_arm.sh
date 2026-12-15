#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p dev-arm
#SBATCH -t 00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/13_sizes/arm.o%j
#SBATCH --error=../results/raw/13_sizes/arm.e%j

# 13) Size test, ARM part: the delivered V1.5 and the fastest version we have for the A64FX
#     (explored/parallel_merge), 48 threads, from 2000 to 40000 atoms.
# Submit from benchmarks/:  sbatch 13_sizes_arm.sh

source ./common.sh
source ./sizes_common.sh
VERSIONS="v1_5_tuned_simd explored/parallel_merge"
FLAGS="-O3 -ffast-math -fopenmp -mcpu=a64fx -msve-vector-bits=512 -mlow-precision-div --param=aarch64-double-recp-precision=3"

WORK=/dev/shm/sizes_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
for n in $SIZES; do
  for v in $VERSIONS; do
    at_size $v $n > $WORK/src.cpp
    g++ $FLAGS $WORK/src.cpp -lm -o $WORK/md_$(basename $v)_$n || exit 1
  done
done
cd $WORK
INPUT=$WORK/inputdata.txt
lscpu | grep -E "Model name|^CPU\(s\)"

export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=48
export OMP_STACKSIZE=16M   # the private copies of 40000 atoms take about 1 MB per thread
for rep in 1 2 3 4 5; do
  for n in $SIZES; do
    # 5 runs up to 20000 atoms; 3 for the two largest sizes, which take most of the time
    [ $n -gt 20000 ] && [ $rep -gt 3 ] && continue
    for v in $VERSIONS; do
      timed_size "version=$(basename $v) threads=48 atoms=$n rep=$rep" md_$(basename $v)_$n $n
    done
  done
done
echo "done"
