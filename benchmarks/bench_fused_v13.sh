#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/fused_v13/fused.o%j
#SBATCH --error=../results/raw/fused_v13/fused.e%j

# V1.1 vs V1.2 vs V1.3 at 48 threads, same flags, 5 alternating repeats:
#   md_v1_1 = versions/v1_1_half_potential   separate Potential pass
#   md_v1_2 = versions/v1_2_fast_force      + force loop without pow, one division
#   md_v1_3 = versions/v1_3_fused            + potential computed inside the force loop
# Submit from benchmarks/ in a clone of the repo:  sbatch bench_fused_v13.sh

ml GCC/15.2.0
cd "$SLURM_SUBMIT_DIR"

ROOT=..
INPUT=$ROOT/versions/v0_sequential/inputdata.txt
FLAGS="-O3 -ffast-math -march=native -fopenmp"
g++ $FLAGS $ROOT/versions/v1_1_half_potential/src/MD.cpp -lm -o md_v1_1
g++ $FLAGS $ROOT/versions/v1_2_fast_force/src/MD.cpp -lm -o md_v1_2
g++ $FLAGS $ROOT/versions/v1_3_fused/src/MD.cpp -lm -o md_v1_3

export OMP_NUM_THREADS=48
export OMP_SCHEDULE="static,1"

echo "reference averages / last output line:"
tail -1 reference/ref_average.txt
tail -1 reference/ref_output.txt

for rep in 1 2 3 4 5; do
  for b in md_v1_1 md_v1_2 md_v1_3; do
    start=$(date +%s%N)
    timeout 120 ./$b < $INPUT > /dev/null
    end=$(date +%s%N)
    echo "binary=$b rep=$rep time_ms=$(( (end - start) / 1000000 ))"
    echo "   avg: $(tail -1 cp_average.txt)"
    echo "   out: $(tail -1 cp_output.txt)"
  done
done
