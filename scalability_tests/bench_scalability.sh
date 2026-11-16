#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=scalability_%j.out
#SBATCH --error=scalability_%j.err

set -euo pipefail

ml GCC/15.2.0
cd "$SLURM_SUBMIT_DIR"

FLAGS="-O3 -ffast-math -march=native -fopenmp"
ROOT=".."

# Compile the three implementations using identical flags.
g++ $FLAGS "$ROOT/pgXXXXX_pgYYYYY_v1_1/src/MD.cpp" -lm -o md_v11
g++ $FLAGS "$ROOT/pgXXXXX_pgYYYYY_v1_2/MD_a_only.cpp" -lm -o md_a
g++ $FLAGS "$ROOT/pgXXXXX_pgYYYYY_v1_2/src/MD.cpp" -lm -o md_v12

INPUT="$ROOT/pgXXXXX_pgYYYYY_v1_2/inputdata.txt"

export OMP_SCHEDULE="static,1"
export OMP_DYNAMIC=FALSE

echo "version,threads,rep,time_ms" > scalability_results.csv

for t in 1 2 4 8 12 16 24 32 48; do
    export OMP_NUM_THREADS="$t"

    for rep in 1 2 3; do
        for version in md_v11 md_a md_v12; do
            echo "Running $version with $t threads, repeat $rep"

            start=$(date +%s%N)
            ./"$version" < "$INPUT" > /dev/null
            end=$(date +%s%N)

            elapsed=$(( (end - start) / 1000000 ))

            echo "$version,$t,$rep,$elapsed" >> scalability_results.csv
        done
    done
done

echo "Benchmarks completed."
