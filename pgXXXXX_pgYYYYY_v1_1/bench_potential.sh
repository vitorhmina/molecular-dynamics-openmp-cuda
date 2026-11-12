#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=notes/potential.o%j
#SBATCH --error=notes/potential.e%j

# Compares the previous version (MD_old.cpp, variant 1) with the new Potential
# (src/MD.cpp) at 48 threads, same flags, 3 repeats, alternating.
# Submit from TP1_omp with:  sbatch bench_potential.sh

ml GCC/15.2.0
cd "$SLURM_SUBMIT_DIR"

FLAGS="-O3 -ffast-math -march=native -fopenmp"
g++ $FLAGS -DACC_VARIANT=1 MD_old.cpp -lm -o md_old
g++ $FLAGS src/MD.cpp -lm -o md_new

export OMP_NUM_THREADS=48
export OMP_SCHEDULE="static,1"

echo "reference averages / last output line:"
tail -1 ref_average.txt
tail -1 ref_output.txt

for rep in 1 2 3; do
  for b in md_old md_new; do
    start=$(date +%s%N)
    timeout 120 ./$b < inputdata.txt > /dev/null
    end=$(date +%s%N)
    echo "binary=$b rep=$rep time_ms=$(( (end - start) / 1000000 ))"
    echo "   avg: $(tail -1 cp_average.txt)"
    echo "   out: $(tail -1 cp_output.txt)"
  done
done