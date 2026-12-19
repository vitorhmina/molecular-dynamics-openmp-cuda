#!/bin/bash
# Submitted by 'make run', whose ACCOUNT and PARTITION replace the two values below.
#SBATCH -A f202500010hpcvlabuminhog
#SBATCH -p dev-a100-40
#SBATCH -t 00:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=md.o%j
#SBATCH --error=md.e%j

ml GCC/13.3.0 CUDA/12.6.0
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name --format=csv,noheader
make
time ./md < inputdata.txt
