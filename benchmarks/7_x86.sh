#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhox
#SBATCH -p dev-x86
#SBATCH -t 00:40:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --output=../results/raw/7_x86/x86.o%j
#SBATCH --error=../results/raw/7_x86/x86.e%j

# 7) Comparison on one x86 node (2x AMD EPYC 7742, 128 cores): strong scaling of V1.4 and
#    V1.5 from 1 to 128 threads, 3 runs each, to see the behaviour beyond 48 threads.
#    Same source code; flags for this machine (-march=native instead of the A64FX ones).
# Submit from benchmarks/:  sbatch 7_x86.sh

source ./common.sh
SRC() { echo $ROOT/versions/$1/src/MD.cpp; }

WORK=/dev/shm/x86_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/
# Binary/log labels keep the names used when this job ran (results/raw/): md_v1_9* = V1.5
# (versions/v1_5_tuned_simd), md_v1_7 = versions/explored/parallel_merge.
g++ $FLAGS $(SRC v1_4_tuned)      -lm -o $WORK/md_v1_4
g++ $FLAGS $(SRC v1_5_tuned_simd) -lm -o $WORK/md_v1_9
cd $WORK
INPUT=$WORK/inputdata.txt
lscpu | grep -E "Model name|^CPU\(s\)|Socket|NUMA node\(s\)"

export OMP_PLACES=cores OMP_PROC_BIND=spread
for t in 1 2 4 8 16 32 48 64 96 128; do
  export OMP_NUM_THREADS=$t
  for rep in 1 2 3; do
    for b in v1_4 v1_9; do
      timed "version=$b threads=$t rep=$rep" md_$b
    done
  done
done
echo "done"
