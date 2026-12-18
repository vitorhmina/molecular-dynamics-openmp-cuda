#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhox
#SBATCH -p dev-x86
#SBATCH -t 00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --output=../results/raw/18_x86_scaling/scaling.o%j
#SBATCH --error=../results/raw/18_x86_scaling/scaling.e%j

# 18) Scalability of our fastest CPU version (explored/vectorized, every pair twice) on
#     2x AMD EPYC 7742, to compare with the GPU. 3 runs of each:
#       strong 5000    same problem, 1 to 128 threads
#       strong 20000   same problem, 8 to 128 threads (1 thread would take about 2.5 minutes)
#       weak           twice the atoms = 4x the pairs, so 4x the threads: the work per thread
#                      is the same in 2500/2, 5000/8, 10000/32 and 20000/128
# Submit from benchmarks/:  sbatch 18_x86_scaling.sh

source ./common.sh
source ./sizes_common.sh

# atoms:threads (the weak scaling points are part of the two strong scalings, plus two more)
RUNS="5000:1 5000:2 5000:4 5000:8 5000:16 5000:32 5000:64 5000:128
      20000:8 20000:16 20000:32 20000:64 20000:128
      2500:2 10000:32"

WORK=/dev/shm/scaling_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
for n in 2500 5000 10000 20000; do
  at_size explored/vectorized $n > $WORK/src.cpp
  g++ $FLAGS $WORK/src.cpp -lm -o $WORK/md_$n || exit 1
done
cd $WORK
INPUT=$WORK/inputdata.txt
lscpu | grep -E "Model name|^CPU\(s\)"

export OMP_PLACES=cores OMP_PROC_BIND=spread
for rep in 1 2 3; do
  for r in $RUNS; do
    export OMP_NUM_THREADS=${r#*:}
    timed_size "version=vectorized threads=${r#*:} atoms=${r%:*} rep=$rep" md_${r%:*} ${r%:*}
  done
done
echo "done"
