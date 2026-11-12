#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=notes/fused.o%j
#SBATCH --error=notes/fused.e%j

# Compares, at 48 threads with identical flags and 5 alternating repeats:
#   md_v11 = MD_old.cpp   (V1.1: previous version, separate Potential)
#   md_a   = MD_a_only.cpp (V1.1 + cheaper force math only)
#   md_v12 = src/MD.cpp   (V1.2: cheaper force math + Potential fused into the force loop)
# Submit from TP1_v1_2 with:  sbatch bench_fused.sh   (notes/ must exist)

ml GCC/15.2.0
cd "$SLURM_SUBMIT_DIR"

FLAGS="-O3 -ffast-math -march=native -fopenmp"
g++ $FLAGS MD_old.cpp -lm -o md_v11
g++ $FLAGS MD_a_only.cpp -lm -o md_a
g++ $FLAGS src/MD.cpp -lm -o md_v12

export OMP_NUM_THREADS=48
export OMP_SCHEDULE="static,1"

echo "reference averages / last output line:"
tail -1 ref_average.txt
tail -1 ref_output.txt

for rep in 1 2 3 4 5; do
  for b in md_v11 md_a md_v12; do
    start=$(date +%s%N)
    timeout 120 ./$b < inputdata.txt > /dev/null
    end=$(date +%s%N)
    echo "binary=$b rep=$rep time_ms=$(( (end - start) / 1000000 ))"
    echo "   avg: $(tail -1 cp_average.txt)"
    echo "   out: $(tail -1 cp_output.txt)"
  done
done