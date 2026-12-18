#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p dev-arm
#SBATCH -t 00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/17_steps/arm.o%j
#SBATCH --error=../results/raw/17_steps/arm.e%j

# 17) More time steps, ARM part (A64FX): 5000 atoms, 200 to 5000 steps, 3 runs of each, with the
#     delivered V1.5 and the fastest version we have for this machine, 48 threads.
# Submit from benchmarks/:  sbatch 17_steps_arm.sh

source ./common.sh
source ./steps_common.sh
VERSIONS="v1_5_tuned_simd explored/parallel_merge"
FLAGS="-O3 -ffast-math -fopenmp -mcpu=a64fx -msve-vector-bits=512 -mlow-precision-div --param=aarch64-double-recp-precision=3"

WORK=/dev/shm/steps_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
for t in $STEPS; do
  for v in $VERSIONS; do
    at_steps $ROOT/versions/$v/src/MD.cpp $t > $WORK/src.cpp
    g++ $FLAGS $WORK/src.cpp -lm -o $WORK/md_$(basename $v)_$t || exit 1
  done
done
cd $WORK
INPUT=$WORK/inputdata.txt
lscpu | grep -E "Model name|^CPU\(s\)"

export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=48
for rep in 1 2 3; do
  for t in $STEPS; do
    for v in $VERSIONS; do
      timed_steps "version=$(basename $v) threads=48 steps=$t rep=$rep" md_$(basename $v)_$t $t
    done
  done
done
echo "done"
