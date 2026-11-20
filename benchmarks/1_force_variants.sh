#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/1_force_variants/variants.o%j
#SBATCH --error=../results/raw/1_force_variants/variants.e%j

# 1) Point (ii): the three race-free force-loop variants, at 16 and 48 threads, 2 repeats.
#      var1 = variants/var1_reduction    private copy of a[] per thread, reduction(+:a)
#      var2 = variants/var2_atomic       shared a[], every update is an omp atomic
#      var3 = variants/var3_no_newton3   no Newton's 3rd law, each pair computed twice
#    Flags without -march=native, as at that stage of the work.
# Submit from benchmarks/ in a clone of the repo:  sbatch 1_force_variants.sh

source ./common.sh

VARIANTS=([1]=var1_reduction [2]=var2_atomic [3]=var3_no_newton3)
for v in 1 2 3; do
  g++ -O3 -ffast-math -fopenmp $ROOT/variants/${VARIANTS[$v]}/src/MD.cpp -lm -o md_var$v
done

export OMP_SCHEDULE=static,1
for v in 1 2 3; do
  for t in 16 48; do
    export OMP_NUM_THREADS=$t
    for rep in 1 2; do timed "variant=$v threads=$t rep=$rep" md_var$v; done
  done
done
echo "done"
