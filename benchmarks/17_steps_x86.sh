#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhox
#SBATCH -p dev-x86
#SBATCH -t 00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --output=../results/raw/17_steps/x86.o%j
#SBATCH --error=../results/raw/17_steps/x86.e%j

# 17) More time steps, x86 part (2x AMD EPYC 7742): 5000 atoms, 200 to 5000 steps, 3 runs of each, with the
#     delivered V1.5 and the fastest version we have for this machine, 128 threads.
# Submit from benchmarks/:  sbatch 17_steps_x86.sh

source ./common.sh
source ./steps_common.sh
VERSIONS="v1_5_tuned_simd explored/vectorized"
# FLAGS: the ones in common.sh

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

export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=128
for rep in 1 2 3; do
  for t in $STEPS; do
    for v in $VERSIONS; do
      timed_steps "version=$(basename $v) threads=128 steps=$t rep=$rep" md_$(basename $v)_$t $t
    done
  done
done
echo "done"
