#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhog
#SBATCH -p dev-a100-40
#SBATCH -t 00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=../results/raw/21_profile_v2_3/profile.o%j
#SBATCH --error=../results/raw/21_profile_v2_3/profile.e%j

# 21) Profile of the final GPU version, V2.3, beside V2.2 (32 threads per atom), both built as
#     in V2.3's Makefile (-O3 -arch=sm_80), with 5000 and 40000 atoms.
#   A) nsys: time in each kernel, in the copies and in each CUDA call (shares only: profiling
#      slows the program down).
#   B) ncu: how busy the GPU is during ONE force computation (same sections as 15_gpu_profile.sh)
#      and the number of instructions it executes, to compare the instructions per pair.
# Submit from benchmarks/:  sbatch 21_profile_v2_3.sh

source ./common.sh
ml purge; ml GCC/13.3.0 CUDA/12.6.0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

WORK=/dev/shm/prof23_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
build() {   # $1 = binary, $2 = version folder, the rest = options
  local out=$1 src=$ROOT/versions/$2/src/MD.cu; shift 2
  nvcc -O3 -arch=sm_80 "$@" $src -o $WORK/$out 2> $WORK/nvcc.txt || { cat $WORK/nvcc.txt; exit 1; }
}
for n in 5000 40000; do
  build v2_2_$n v2_2_cuda_split -DN_ATOMS=$n -DFORCE_BLOCK=128 -DTHREADS_PER_ATOM=32
  build v2_3_$n v2_3_cuda_pairs_once -DN_ATOMS=$n
done
cd $WORK
export TMPDIR=$WORK
BINS="v2_2_5000 v2_3_5000 v2_2_40000 v2_3_40000"

echo "== A: nsys =="
for b in $BINS; do
  nsys profile --trace=cuda --sample=none --cpuctxsw=none -f true -o $b ./$b < inputdata.txt > /dev/null 2> nsys_$b.txt \
    || { echo "nsys failed for $b"; tail -5 nsys_$b.txt; continue; }
  echo "-- $b: kernels, copies, CUDA calls"
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format csv \
    --timeunit usec --force-export=true $b.nsys-rep 2> stats_$b.txt | grep ,
  grep -iE "error|fail" stats_$b.txt
done

echo "== B: ncu =="
for b in $BINS; do
  echo "-- $b"
  ncu --kernel-name computeForces --launch-skip 5 --launch-count 1 \
      --section SpeedOfLight --section Occupancy --section LaunchStats \
      --section SchedulerStats --section WarpStateStats \
      --metrics smsp__inst_executed.sum,smsp__thread_inst_executed.sum ./$b < inputdata.txt 2>&1 |
    grep -E "==ERROR|==WARNING|^ {4}|---" | head -100
done
echo "done"
