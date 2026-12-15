#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhox
#SBATCH -p dev-x86
#SBATCH -t 00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --output=../results/raw/13_sizes/x86.o%j
#SBATCH --error=../results/raw/13_sizes/x86.e%j

# 13) Size test, x86 part (2x AMD EPYC 7742): the delivered V1.5 and the version that computes
#     every pair twice (explored/vectorized), 128 threads, from 2000 to 40000 atoms.
# Submit from benchmarks/:  sbatch 13_sizes_x86.sh

source ./common.sh
source ./sizes_common.sh
VERSIONS="v1_5_tuned_simd explored/vectorized"   # FLAGS: the ones in common.sh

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

export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=128
export OMP_STACKSIZE=16M   # the private copies of 40000 atoms take about 1 MB per thread
for rep in 1 2 3 4 5; do
  for n in $SIZES; do
    # 5 runs up to 20000 atoms; 3 for the two largest sizes, which take most of the time
    [ $n -gt 20000 ] && [ $rep -gt 3 ] && continue
    for v in $VERSIONS; do
      timed_size "version=$(basename $v) threads=128 atoms=$n rep=$rep" md_$(basename $v)_$n $n
    done
  done
done
echo "done"
