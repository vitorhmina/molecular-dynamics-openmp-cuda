#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/scalability/validation.o%j
#SBATCH --error=../results/raw/scalability/validation.e%j

# Runs V1.1, V1.2 and V1.3 once at 48 threads and prints their results next to the
# reference (sequential) output, to check that they agree.
# Submit from benchmarks/ in a clone of the repo:  sbatch test_validation.sh

set -euo pipefail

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
export OMP_DYNAMIC=FALSE

echo "Reference average / last output line:"
tail -1 reference/ref_average.txt
tail -1 reference/ref_output.txt

for version in md_v1_1 md_v1_2 md_v1_3; do
    echo "Testing $version"

    ./"$version" < $INPUT > /dev/null

    echo "Average result:"
    tail -1 cp_average.txt

    echo "Last output line:"
    tail -1 cp_output.txt
done

echo "Validation runs completed."
