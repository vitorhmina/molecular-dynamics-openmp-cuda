#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/4_all_versions/all.o%j
#SBATCH --error=../results/raw/4_all_versions/all.e%j

# 4) Every version in ONE job, so they are compared like with like:
#      the original sequential code (v0) once (~325 s), with its own Makefile flags,
#      then V1.0 to V1.4 at 48 threads, 5 alternating repeats, each with the settings
#      it was designed for (see version_env in common.sh).
# Submit from benchmarks/ in a clone of the repo:  sbatch 4_all_versions.sh

source ./common.sh

VERSIONS="v1_0_parallel v1_1_half_potential v1_2_fast_force v1_3_fused v1_4_tuned"
g++ -O3 -ffast-math $ROOT/versions/v0_sequential/src/MD.cpp -lm -o md_v0
for v in $VERSIONS; do g++ $FLAGS $ROOT/versions/$v/src/MD.cpp -lm -o md_${v:0:4}; done

echo "== 1) original sequential code =="
timed "version=v0 rep=1" md_v0

echo "== 2) V1.0-V1.4, 48 threads =="
export OMP_NUM_THREADS=48
for rep in 1 2 3 4 5; do
  for v in $VERSIONS; do
    version_env $v
    timed "version=${v:0:4} rep=$rep" md_${v:0:4}
  done
done
echo "done"
