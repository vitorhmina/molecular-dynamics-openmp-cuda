#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhog
#SBATCH -p dev-a100-40
#SBATCH -t 00:08:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=../results/raw/20_last_step/last.o%j
#SBATCH --error=../results/raw/20_last_step/last.e%j

# 20) Last time step of the GPU versions against the original program, digit by digit, as for
#     the CPU versions in 6_final.sh: V2.0 to V2.3, 5000 atoms, 200 steps, 10 runs of each,
#     each built with the flags of its Makefile. For every value of the last line of cp_output.txt
#     (T, P, KE, PE, TE) it prints equal digits / digits of the original, and the largest
#     relative difference.
# Submit from benchmarks/:  sbatch 20_last_step.sh

source ./common.sh
ml purge; ml GCC/13.3.0 CUDA/12.6.0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
REFOUT=$(tr -d '\r' < reference/ref_output.txt | tail -1)

WORK=/dev/shm/last_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
for v in v2_0_cuda v2_1_cuda_resident v2_2_cuda_split v2_3_cuda_pairs_once; do
  flags=$(sed -n 's/^NVFLAGS = //p' $ROOT/versions/$v/Makefile)
  echo "$v: nvcc $flags"
  nvcc $flags $ROOT/versions/$v/src/MD.cu -o $WORK/md_$v 2> $WORK/nvcc.txt || { cat $WORK/nvcc.txt; exit 1; }
done
cd $WORK
INPUT=$WORK/inputdata.txt

digits() {   # last line of cp_output.txt vs the original program's (same as 6_final.sh)
  echo "$(tail -1 cp_output.txt) $REFOUT" | awk '
    function norm(s) { sub(/[eE].*/, "", s); gsub(/[-+.]/, "", s); sub(/^0+/, "", s); return s }
    {
      n = NF / 2; split("t T P KE PE TE", name, " "); out = ""; worst = 0
      for (k = 2; k <= n; k++) {
        a = norm($k); b = norm($(k + n)); m = 0
        while (m < length(b) && substr(a, m + 1, 1) == substr(b, m + 1, 1)) m++
        out = out sprintf(" %s=%d/%d", name[k], m, length(b))
        x = $k + 0; y = $(k + n) + 0; d = x - y; if (d < 0) d = -d
        s = (y < 0 ? -y : y); rel = (s > 0 ? d / s : d); if (rel > worst) worst = rel
      }
      printf "digits%s relerr=%.1e", out, worst
    }'
}

for rep in 1 2 3 4 5 6 7 8 9 10; do
  for v in v2_0_cuda v2_1_cuda_resident v2_2_cuda_split v2_3_cuda_pairs_once; do
    : > cp_output.txt   # empty it, so a failed run is not compared with the previous output
    echo "$(timed "version=$v rep=$rep" md_$v 2> /dev/null) $(digits)"
  done
done
echo "reference last step:"; echo "$REFOUT"
echo "last step of the last run:"; tail -1 cp_output.txt
echo "done"
