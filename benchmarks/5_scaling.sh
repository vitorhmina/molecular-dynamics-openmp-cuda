#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/5_scaling/scaling.o%j
#SBATCH --error=../results/raw/5_scaling/scaling.e%j

# 5) Strong scaling of every parallel version, V1.0 to V1.4, 1 to 48 threads, 3 repeats,
#    each version with the settings it was designed for (see version_env in common.sh).
# Submit from benchmarks/ in a clone of the repo:  sbatch 5_scaling.sh

source ./common.sh

VERSIONS="v1_0_parallel v1_1_half_potential v1_2_fast_force v1_3_fused v1_4_tuned"
for v in $VERSIONS; do g++ $FLAGS $ROOT/versions/$v/src/MD.cpp -lm -o md_${v:0:4}; done

for t in 1 2 4 8 12 16 24 32 48; do
  export OMP_NUM_THREADS=$t
  for rep in 1 2 3; do
    for v in $VERSIONS; do
      version_env $v
      timed "version=${v:0:4} threads=$t rep=$rep" md_${v:0:4}
    done
  done
done
echo "done"
