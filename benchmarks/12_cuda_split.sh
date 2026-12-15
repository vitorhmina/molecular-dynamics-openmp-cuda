#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhog
#SBATCH -p dev-a100-40,dev-a100-80
#SBATCH -t 00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=../results/raw/12_cuda_split/split.o%j
#SBATCH --error=../results/raw/12_cuda_split/split.e%j

# 12) V2.2 on one A100: best shape for the force kernel, 5 runs of each, next to V2.1.
#     block = threads per block, split = threads per atom. First the block size with one thread
#     per atom, then the number of threads per atom.
#     time_ms = whole program; the other times are explained in versions/v2_2_cuda_split/src/MD.cu.
# Submit from benchmarks/:  sbatch 12_cuda_split.sh

source ./common.sh
ml purge; ml GCC/13.3.0 CUDA/12.6.0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

SHAPES="32:1 64:1 128:1 256:1 128:2 128:4 128:8 128:16 128:32 256:8 256:16"

WORK=/dev/shm/cuda12_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
nvcc -O3 $ROOT/versions/v2_1_cuda_resident/src/MD.cu -o $WORK/md_v2_1 || exit 1
for s in $SHAPES; do
  nvcc -O3 -DFORCE_BLOCK=${s%:*} -DTHREADS_PER_ATOM=${s#*:} \
       $ROOT/versions/v2_2_cuda_split/src/MD.cu -o $WORK/md_${s/:/_} || exit 1
done
cp reference/ref_output.txt $WORK/
cd $WORK
INPUT=$WORK/inputdata.txt
for rep in 1 2 3 4 5; do
  line=$(timed "version=v2_1 block=128 split=1 rep=$rep" md_v2_1 2> phases.txt)
  echo "$line $(cat phases.txt)"
  for s in $SHAPES; do
    line=$(timed "version=v2_2 block=${s%:*} split=${s#*:} rep=$rep" md_${s/:/_} 2> phases.txt)
    echo "$line $(cat phases.txt)"
    [ $rep = 5 ] && tail -1 cp_output.txt
  done
done
echo "reference last step:"; tail -1 ref_output.txt
echo "done"
