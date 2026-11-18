#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/variants/variants.o%j
#SBATCH --error=../results/raw/variants/variants.e%j

# Point (ii): the three race-free force-loop variants, at 16 and 48 threads, 2 repeats.
#   1 = variants/var1_reduction    private copy of a[] per thread, reduction(+:a)
#   2 = variants/var2_atomic       shared a[], every update is an omp atomic
#   3 = variants/var3_no_newton3   no Newton's 3rd law, each pair computed twice
# Submit from benchmarks/ in a clone of the repo:  sbatch bench_variants.sh

ml GCC/15.2.0
cd "$SLURM_SUBMIT_DIR"

ROOT=..
INPUT=$ROOT/versions/v0_sequential/inputdata.txt
FLAGS="-O3 -ffast-math -fopenmp"
VARIANTS=([1]=var1_reduction [2]=var2_atomic [3]=var3_no_newton3)

for v in 1 2 3; do
  g++ $FLAGS $ROOT/variants/${VARIANTS[$v]}/src/MD.cpp -lm -o md_var$v
done

echo "reference average line:"
tail -1 reference/ref_average.txt

export OMP_SCHEDULE="static,1"
for v in 1 2 3; do
  for t in 16 48; do
    for rep in 1 2; do
      export OMP_NUM_THREADS=$t
      start=$(date +%s%N)
      timeout 120 ./md_var$v < $INPUT > /dev/null
      end=$(date +%s%N)
      echo "variant=$v threads=$t rep=$rep time_ms=$(( (end - start) / 1000000 ))"
      echo "   avg: $(tail -1 cp_average.txt)"
    done
  done
done
