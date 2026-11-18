#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/scalability/scalability.o%j
#SBATCH --error=../results/raw/scalability/scalability.e%j

# Strong scaling, 1 to 48 threads, 3 repeats, of:
#   md_v1_1 = versions/v1_1_half_potential
#   md_v1_2 = versions/v1_2_fast_force
#   md_v1_3 = versions/v1_3_fused
# Writes results/raw/scalability/scalability_results.csv (read by plotting/plot_scalability.py).
# Submit from benchmarks/ in a clone of the repo:  sbatch bench_scalability.sh

set -euo pipefail

ml GCC/15.2.0
cd "$SLURM_SUBMIT_DIR"

ROOT=..
INPUT=$ROOT/versions/v0_sequential/inputdata.txt
CSV=$ROOT/results/raw/scalability/scalability_results.csv
FLAGS="-O3 -ffast-math -march=native -fopenmp"

# Compile the three implementations using identical flags.
g++ $FLAGS $ROOT/versions/v1_1_half_potential/src/MD.cpp -lm -o md_v1_1
g++ $FLAGS $ROOT/versions/v1_2_fast_force/src/MD.cpp -lm -o md_v1_2
g++ $FLAGS $ROOT/versions/v1_3_fused/src/MD.cpp -lm -o md_v1_3

export OMP_SCHEDULE="static,1"
export OMP_DYNAMIC=FALSE

echo "version,threads,rep,time_ms" > $CSV

for t in 1 2 4 8 12 16 24 32 48; do
    export OMP_NUM_THREADS="$t"

    for rep in 1 2 3; do
        for version in md_v1_1 md_v1_2 md_v1_3; do
            echo "Running $version with $t threads, repeat $rep"

            start=$(date +%s%N)
            ./"$version" < $INPUT > /dev/null
            end=$(date +%s%N)

            elapsed=$(( (end - start) / 1000000 ))

            echo "$version,$t,$rep,$elapsed" >> $CSV
        done
    done
done

echo "Benchmarks completed."
