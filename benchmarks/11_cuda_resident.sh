#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhog
#SBATCH -p dev-a100-40
#SBATCH -t 00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=../results/raw/11_cuda_resident/resident.o%j
#SBATCH --error=../results/raw/11_cuda_resident/resident.e%j

# 11) V2.0 and V2.1 side by side on one A100, 5 runs each: what keeping the atoms on the GPU is worth.
#     time_ms = whole program; first_ms = GPU start-up + first forces; steps_ms = 201 steps.
# Submit from benchmarks/:  sbatch 11_cuda_resident.sh

source ./common.sh
ml purge; ml GCC/13.3.0 CUDA/12.6.0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvcc --version | tail -2

WORK=/dev/shm/cuda11_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
nvcc -O3 $ROOT/versions/v2_0_cuda/src/MD.cu -o $WORK/md_v2_0 || exit 1
nvcc -O3 $ROOT/versions/v2_1_cuda_resident/src/MD.cu -o $WORK/md_v2_1 || exit 1
tail -1 reference/ref_output.txt
cd $WORK
INPUT=$WORK/inputdata.txt
for rep in 1 2 3 4 5; do
  for v in v2_0 v2_1; do
    line=$(timed "version=$v rep=$rep" md_$v 2> phases.txt)
    echo "$line $(cat phases.txt)"
    [ $rep = 5 ] && tail -1 cp_output.txt
  done
done
echo "done"
