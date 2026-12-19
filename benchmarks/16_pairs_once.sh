#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhog
#SBATCH -p dev-a100-40
#SBATCH -t 00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=../results/raw/16_pairs_once/pairs.o%j
#SBATCH --error=../results/raw/16_pairs_once/pairs.e%j

# 16) On the GPU, is it better to compute each pair once or twice? 5 runs of each, 4 sizes:
#       v2_2         every pair twice, 32 threads per atom; arch=default as in its Makefile, and
#                    arch=sm_80, compiled for the A100 like V2.3, for a fair comparison
#       v2_3 s=1     each pair once, sums in shared memory, 8 / 32 / 64 warps per group of atoms
#       v2_3 s=0     each pair once, three atomic adds per pair
#     Predictions, made before the run: plotting/predict_pairs_steps.py
# Submit from benchmarks/:  sbatch 16_pairs_once.sh

source ./common.sh
source ./sizes_common.sh
ml purge; ml GCC/13.3.0 CUDA/12.6.0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

SIZES="5000 10000 20000 40000"
SHAPES="8:1 32:1 64:1 32:0"   # shares:shared sums

WORK=/dev/shm/pairs_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
for n in $SIZES; do
  nvcc -O3 -DN_ATOMS=$n $ROOT/versions/v2_2_cuda_split/src/MD.cu -o $WORK/md_default_$n 2> $WORK/nvcc.txt || { cat $WORK/nvcc.txt; exit 1; }
  nvcc -O3 -arch=sm_80 -DN_ATOMS=$n $ROOT/versions/v2_2_cuda_split/src/MD.cu -o $WORK/md_sm_80_$n 2> $WORK/nvcc.txt || { cat $WORK/nvcc.txt; exit 1; }
  for s in $SHAPES; do
    nvcc -O3 -arch=sm_80 -DPRINT_TIMES=1 -DN_ATOMS=$n -DSHARES=${s%:*} -DSHARED_SUMS=${s#*:} \
         $ROOT/versions/v2_3_cuda_pairs_once/src/MD.cu -o $WORK/md_${s/:/_}_$n 2> $WORK/nvcc.txt || { cat $WORK/nvcc.txt; exit 1; }
  done
done
cd $WORK
INPUT=$WORK/inputdata.txt
for rep in 1 2 3 4 5; do
  for n in $SIZES; do
    for a in default sm_80; do timed_size "version=v2_2 arch=$a atoms=$n rep=$rep" md_${a}_$n $n; done
    for s in $SHAPES; do
      timed_size "version=v2_3 arch=sm_80 shares=${s%:*} shared=${s#*:} atoms=$n rep=$rep" md_${s/:/_}_$n $n
    done
  done
done
echo "done"
