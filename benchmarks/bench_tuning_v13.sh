#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/tuning_v13/tuning13.o%j
#SBATCH --error=../results/raw/tuning_v13/tuning13.e%j

# Free tuning of V1.3 (versions/v1_3_fused) at 48 threads, 3 repeats per setting:
#   1) loop schedule   2) thread binding   3) wait policy
# No code changes: only environment variables.
# Submit from benchmarks/ in a clone of the repo:  sbatch bench_tuning_v13.sh

ml GCC/15.2.0
cd "$SLURM_SUBMIT_DIR"

ROOT=..
INPUT=$ROOT/versions/v0_sequential/inputdata.txt
FLAGS="-O3 -ffast-math -march=native -fopenmp"
g++ $FLAGS $ROOT/versions/v1_3_fused/src/MD.cpp -lm -o md_tune

export OMP_NUM_THREADS=48

run() {   # $1 = label
  start=$(date +%s%N)
  timeout 120 ./md_tune < $INPUT > /dev/null
  end=$(date +%s%N)
  echo "$1 time_ms=$(( (end - start) / 1000000 ))"
}

echo "reference average line:"
tail -1 reference/ref_average.txt

echo "== 1) Loop schedule (no binding, default wait policy) =="
for s in "static,1" "static" "static,4" "dynamic,4" "dynamic,16" "guided"; do
  export OMP_SCHEDULE="$s"
  for rep in 1 2 3; do run "schedule=$s rep=$rep"; done
  echo "   avg: $(tail -1 cp_average.txt)"
done

export OMP_SCHEDULE="static,1"

echo "== 2) Thread binding (schedule static,1, OMP_PLACES=cores) =="
export OMP_PLACES=cores
for b in false close spread; do
  export OMP_PROC_BIND=$b
  for rep in 1 2 3; do run "bind=$b rep=$rep"; done
  echo "   avg: $(tail -1 cp_average.txt)"
done
unset OMP_PLACES OMP_PROC_BIND

echo "== 3) Wait policy (schedule static,1, no binding) =="
for p in default passive active; do
  if [ "$p" = "default" ]; then unset OMP_WAIT_POLICY; else export OMP_WAIT_POLICY=$p; fi
  for rep in 1 2 3; do run "wait=$p rep=$rep"; done
  echo "   avg: $(tail -1 cp_average.txt)"
done
