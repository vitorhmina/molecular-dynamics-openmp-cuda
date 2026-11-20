#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/3_omp_tuning/tuning.o%j
#SBATCH --error=../results/raw/3_omp_tuning/tuning.e%j

# 3) OpenMP settings for V1.3 (versions/v1_3_fused) at 48 threads, 3 repeats per setting:
#    loop schedule, thread binding, wait policy. Only environment variables change.
#    The best ones became V1.4.
# Submit from benchmarks/ in a clone of the repo:  sbatch 3_omp_tuning.sh

source ./common.sh

g++ $FLAGS $ROOT/versions/v1_3_fused/src/MD.cpp -lm -o md_tune
export OMP_NUM_THREADS=48

echo "== 1) Loop schedule (no binding, default wait policy) =="
for s in "static,1" "static" "static,4" "dynamic,4" "dynamic,16" "guided"; do
  export OMP_SCHEDULE="$s"
  for rep in 1 2 3; do timed "schedule=$s rep=$rep" md_tune; done
done
export OMP_SCHEDULE=static,1

echo "== 2) Thread binding (schedule static,1, OMP_PLACES=cores) =="
export OMP_PLACES=cores
for b in false close spread; do
  export OMP_PROC_BIND=$b
  for rep in 1 2 3; do timed "bind=$b rep=$rep" md_tune; done
done
unset OMP_PLACES OMP_PROC_BIND

echo "== 3) Wait policy (schedule static,1, no binding) =="
for p in default passive active; do
  if [ "$p" = default ]; then unset OMP_WAIT_POLICY; else export OMP_WAIT_POLICY=$p; fi
  for rep in 1 2 3; do timed "wait=$p rep=$rep" md_tune; done
done
echo "done"
