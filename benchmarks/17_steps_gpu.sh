#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhog
#SBATCH -p dev-a100-40
#SBATCH -t 00:08:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=../results/raw/17_steps/gpu.o%j
#SBATCH --error=../results/raw/17_steps/gpu.e%j

# 17) More time steps, GPU part: 5000 atoms, 200 to 5000 steps, 5 runs of each, every pair
#     twice (V2.2) and once (V2.3). The GPU start-up is paid once: how many steps until it
#     is worth it? Both compiled for the A100 (-arch=sm_80), which V2.3 needs.
# Submit from benchmarks/, once per GPU type:
#     sbatch 17_steps_gpu.sh      and      sbatch -p dev-a100-80 17_steps_gpu.sh

source ./common.sh
source ./steps_common.sh
ml purge; ml GCC/13.3.0 CUDA/12.6.0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
VERSIONS="v2_2_cuda_split v2_3_cuda_pairs_once"

WORK=/dev/shm/steps_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
for t in $STEPS; do
  for v in $VERSIONS; do
    at_steps $ROOT/versions/$v/src/MD.cu $t > $WORK/src.cu
    nvcc -O3 -arch=sm_80 -DPRINT_TIMES=1 $WORK/src.cu -o $WORK/md_${v}_$t 2> $WORK/nvcc.txt || { cat $WORK/nvcc.txt; exit 1; }
  done
done
cd $WORK
INPUT=$WORK/inputdata.txt
for rep in 1 2 3 4 5; do
  for t in $STEPS; do
    for v in $VERSIONS; do timed_steps "version=$v steps=$t rep=$rep" md_${v}_$t $t; done
  done
done
echo "done"
