#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=validation_%j.out
#SBATCH --error=validation_%j.err

set -euo pipefail

ml GCC/15.2.0
cd "$SLURM_SUBMIT_DIR"

ROOT=".."
FLAGS="-O3 -ffast-math -march=native -fopenmp"

g++ $FLAGS "$ROOT/pgXXXXX_pgYYYYY_v1_1/src/MD.cpp" -lm -o md_v11
g++ $FLAGS "$ROOT/pgXXXXX_pgYYYYY_v1_2/MD_a_only.cpp" -lm -o md_a
g++ $FLAGS "$ROOT/pgXXXXX_pgYYYYY_v1_2/src/MD.cpp" -lm -o md_v12

INPUT="$ROOT/pgXXXXX_pgYYYYY_v1_2/inputdata.txt"

export OMP_NUM_THREADS=48
export OMP_SCHEDULE="static,1"
export OMP_DYNAMIC=FALSE

for version in md_v11 md_a md_v12; do
    echo "Testing $version"

    ./"$version" < "$INPUT" > /dev/null

    echo "Average result:"
    tail -1 cp_average.txt

    echo "Last output line:"
    tail -1 cp_output.txt
done

echo "Validation runs completed."
