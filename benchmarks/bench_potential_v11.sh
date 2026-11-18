#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/potential_v11/potential.o%j
#SBATCH --error=../results/raw/potential_v11/potential.e%j

# V1.0 vs V1.1 at 48 threads, same flags, 3 alternating repeats:
#   md_old = versions/v1_0_parallel         Potential over all ordered pairs, pow/sqrt
#   md_new = versions/v1_1_half_potential   Potential visits each pair once, no pow/sqrt
# Submit from benchmarks/ in a clone of the repo:  sbatch bench_potential_v11.sh

ml GCC/15.2.0
cd "$SLURM_SUBMIT_DIR"

ROOT=..
INPUT=$ROOT/versions/v0_sequential/inputdata.txt
FLAGS="-O3 -ffast-math -march=native -fopenmp"
g++ $FLAGS $ROOT/versions/v1_0_parallel/src/MD.cpp -lm -o md_old
g++ $FLAGS $ROOT/versions/v1_1_half_potential/src/MD.cpp -lm -o md_new

export OMP_NUM_THREADS=48
export OMP_SCHEDULE="static,1"

echo "reference averages / last output line:"
tail -1 reference/ref_average.txt
tail -1 reference/ref_output.txt

for rep in 1 2 3; do
  for b in md_old md_new; do
    start=$(date +%s%N)
    timeout 120 ./$b < $INPUT > /dev/null
    end=$(date +%s%N)
    echo "binary=$b rep=$rep time_ms=$(( (end - start) / 1000000 ))"
    echo "   avg: $(tail -1 cp_average.txt)"
    echo "   out: $(tail -1 cp_output.txt)"
  done
done
