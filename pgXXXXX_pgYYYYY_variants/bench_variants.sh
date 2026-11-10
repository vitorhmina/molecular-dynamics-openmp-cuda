#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=notes/variants.o%j
#SBATCH --error=notes/variants.e%j

# Compares the three force-loop variants at 16 and 48 threads.
# Submit from TP1 with:  sbatch bench_variants.sh   (the notes/ folder must exist)

ml GCC/15.2.0
cd "$SLURM_SUBMIT_DIR"

for v in 1 2 3; do
  g++ -O3 -ffast-math -fopenmp -DACC_VARIANT=$v src/MD.cpp -lm -o md_v$v
done

echo "reference average line:"
tail -1 ref_average.txt

export OMP_SCHEDULE="static,1"
for v in 1 2 3; do
  for t in 16 48; do
    for rep in 1 2; do
      export OMP_NUM_THREADS=$t
      start=$(date +%s%N)
      timeout 120 ./md_v$v < inputdata.txt > /dev/null
      end=$(date +%s%N)
      echo "variant=$v threads=$t rep=$rep time_ms=$(( (end - start) / 1000000 ))"
      echo "   avg: $(tail -1 cp_average.txt)"
    done
  done
done