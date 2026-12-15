#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhog
#SBATCH -p dev-a100-80
#SBATCH -t 00:08:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=../results/raw/13_sizes/gpu.o%j
#SBATCH --error=../results/raw/13_sizes/gpu.e%j

# 13) Size test, GPU part: V2.2 from 2000 to 40000 atoms, 5 runs of each, with 8 and 32 threads
#     per atom (the best shape at 5000 atoms may not be the best for more atoms).
# Submit from benchmarks/, once per GPU type:
#     sbatch 13_sizes_gpu.sh      and      sbatch -p dev-a100-40 13_sizes_gpu.sh

source ./common.sh
source ./sizes_common.sh
ml purge; ml GCC/13.3.0 CUDA/12.6.0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

WORK=/dev/shm/sizes_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
for n in $SIZES; do
  for s in 8 32; do
    nvcc -O3 -DN_ATOMS=$n -DFORCE_BLOCK=128 -DTHREADS_PER_ATOM=$s \
         $ROOT/versions/v2_2_cuda_split/src/MD.cu -o $WORK/md_${s}_$n 2> $WORK/nvcc.txt || { cat $WORK/nvcc.txt; exit 1; }
  done
done
cd $WORK
INPUT=$WORK/inputdata.txt
for rep in 1 2 3 4 5; do
  for n in $SIZES; do
    for s in 8 32; do timed_size "version=v2_2 split=$s atoms=$n rep=$rep" md_${s}_$n $n; done
  done
done
echo "done"
