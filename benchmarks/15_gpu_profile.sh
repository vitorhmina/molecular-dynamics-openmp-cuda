#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhog
#SBATCH -p dev-a100-40,dev-a100-80
#SBATCH -t 00:08:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=../results/raw/15_gpu_profile/profile.o%j
#SBATCH --error=../results/raw/15_gpu_profile/profile.e%j

# 15) Where the GPU time goes, measured with NVIDIA's profilers.
#   A) nsys: time in each kernel, in the copies and in each CUDA call, for V2.0, V2.1 and V2.2
#      with 5000 atoms, and V2.2 with 40000. Profiling slows the program down: use these numbers
#      to see how the time is shared, and the ones of jobs 11 to 13 as the real times.
#   B) ncu: how busy the GPU is during ONE force computation, with 1, 8 and 32 threads per atom.
#      It needs access to the hardware counters, which some systems do not allow; then B prints
#      the error and A is still valid.
# Submit from benchmarks/:  sbatch 15_gpu_profile.sh      (only part A: sbatch 15_gpu_profile.sh A)

source ./common.sh
ml purge; ml GCC/13.3.0 CUDA/12.6.0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

WORK=/dev/shm/prof_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
build() {   # $1 = binary, $2 = version folder, the rest = options
  local out=$1 src=$ROOT/versions/$2/src/MD.cu; shift 2
  nvcc -O3 "$@" $src -o $WORK/$out 2> $WORK/nvcc.txt || { cat $WORK/nvcc.txt; exit 1; }
}
build v2_0 v2_0_cuda
build v2_1 v2_1_cuda_resident
for s in 1 8 32; do build v2_2_split$s v2_2_cuda_split -DTHREADS_PER_ATOM=$s; done
build v2_2_40000 v2_2_cuda_split -DN_ATOMS=40000
cd $WORK
export TMPDIR=$WORK

echo "== A: nsys =="
for b in v2_0 v2_1 v2_2_split32 v2_2_40000; do
  nsys profile --trace=cuda --sample=none --cpuctxsw=none -f true -o $b ./$b < inputdata.txt > /dev/null 2> nsys_$b.txt \
    || { echo "nsys failed for $b"; tail -5 nsys_$b.txt; continue; }
  # All the reports in one call: in job 2350204, with one call each, only the first had data.
  echo "-- $b: kernels, copies, CUDA calls"
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format csv \
    --timeunit usec --force-export=true $b.nsys-rep 2> stats_$b.txt | grep ,
  grep -iE "error|fail" stats_$b.txt
done
[ "$1" = A ] && { echo "done (part A only)"; exit; }

echo "== B: ncu =="
for b in v2_2_split1 v2_2_split8 v2_2_split32 v2_2_40000; do
  echo "-- $b"
  ncu --kernel-name computeForces --launch-skip 5 --launch-count 1 \
      --section SpeedOfLight --section Occupancy --section LaunchStats \
      --section SchedulerStats --section WarpStateStats ./$b < inputdata.txt 2>&1 |
    grep -E "==ERROR|==WARNING|^ {4}|---" | head -90
done
echo "done"
