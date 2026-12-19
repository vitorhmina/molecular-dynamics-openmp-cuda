#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhog
#SBATCH -p dev-a100-40
#SBATCH -t 00:08:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=../results/raw/19_sizes_v2_3/gpu.o%j
#SBATCH --error=../results/raw/19_sizes_v2_3/gpu.e%j

# 19) Size test with the final GPU version: V2.3 (each pair once, 32 warps per group of atoms)
#     from 2000 to 40000 atoms, 5 runs of each, beside V2.2 (each pair twice, 32 threads per
#     atom) in the same job. Both compiled for the A100 (-arch=sm_80), as in V2.3's Makefile.
#     Same sizes and checks as the size test 13_sizes_*.sh.
#     Predictions, made before the run: plotting/predict_pairs_steps.py
# Submit from benchmarks/:  sbatch 19_sizes_v2_3.sh

source ./common.sh
source ./sizes_common.sh
ml purge; ml GCC/13.3.0 CUDA/12.6.0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

WORK=/dev/shm/sizes23_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
for n in $SIZES; do
  nvcc -O3 -arch=sm_80 -DN_ATOMS=$n -DFORCE_BLOCK=128 -DTHREADS_PER_ATOM=32 \
       $ROOT/versions/v2_2_cuda_split/src/MD.cu -o $WORK/md_v2_2_$n 2> $WORK/nvcc.txt || { cat $WORK/nvcc.txt; exit 1; }
  nvcc -O3 -arch=sm_80 -DPRINT_TIMES=1 -DN_ATOMS=$n -DSHARES=32 -DSHARED_SUMS=1 \
       $ROOT/versions/v2_3_cuda_pairs_once/src/MD.cu -o $WORK/md_v2_3_$n 2> $WORK/nvcc.txt || { cat $WORK/nvcc.txt; exit 1; }
done
cd $WORK
INPUT=$WORK/inputdata.txt
for rep in 1 2 3 4 5; do
  for n in $SIZES; do
    for v in v2_2 v2_3; do timed_size "version=$v atoms=$n rep=$rep" md_${v}_$n $n; done
  done
done
echo "done"
