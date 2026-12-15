#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhog
#SBATCH -p dev-a100-40
#SBATCH -t 00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=../results/raw/10_cuda/first.o%j
#SBATCH --error=../results/raw/10_cuda/first.e%j

# 10) First CUDA version (V2.0) on one A100: correct results, and time of 5 runs.
#     time_ms = whole program; first_ms = GPU start-up + first forces; steps_ms = 201 steps.
# Submit from benchmarks/:  sbatch 10_cuda_first.sh

source ./common.sh
ml purge; ml GCC/13.3.0 CUDA/12.6.0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvcc --version | tail -2

WORK=/dev/shm/cuda_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
nvcc -O3 $ROOT/versions/v2_0_cuda/src/MD.cu -o $WORK/md_v2_0 || exit 1
tail -1 reference/ref_output.txt
cd $WORK
INPUT=$WORK/inputdata.txt
for rep in 1 2 3 4 5; do
  line=$(timed "version=v2_0 rep=$rep" md_v2_0 2> phases.txt)
  echo "$line $(cat phases.txt)"
done
tail -1 cp_output.txt
echo "done"
