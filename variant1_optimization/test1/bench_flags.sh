#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=notes/flags.o%j
#SBATCH --error=notes/flags.e%j

# Variant 1 at 48 threads: compares compiler flags, then OMP_WAIT_POLICY.
# Submit from TP1_omp with:  sbatch bench_flags.sh

ml GCC/15.2.0
cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS=48
export OMP_SCHEDULE="static,1"

timed_run() {   # $1 = binary, $2 = label
  start=$(date +%s%N)
  timeout 120 ./$1 < inputdata.txt > /dev/null
  end=$(date +%s%N)
  echo "$2 time_ms=$(( (end - start) / 1000000 ))"
  echo "   avg: $(tail -1 cp_average.txt)"
}

echo "reference average line:"
tail -1 ref_average.txt

echo "== Compiler flags (48 threads) =="
i=0
while read -r flags; do
  i=$((i+1))
  g++ $flags -fopenmp -DACC_VARIANT=1 src/MD.cpp -lm -o md_f$i
  for rep in 1 2; do timed_run md_f$i "flags='$flags' rep=$rep"; done
done <<'EOF'
-O2 -ffast-math
-O3
-O3 -ffast-math
-O3 -ffast-math -march=native
-O3 -ffast-math -march=native -funroll-loops
EOF

echo "== OMP_WAIT_POLICY (flags: -O3 -ffast-math) =="
g++ -O3 -ffast-math -fopenmp -DACC_VARIANT=1 src/MD.cpp -lm -o md_w
for p in passive active; do
  export OMP_WAIT_POLICY=$p
  for rep in 1 2; do timed_run md_w "wait=$p rep=$rep"; done
done