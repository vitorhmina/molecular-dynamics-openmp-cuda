#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p dev-arm
#SBATCH -t 00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/explore/package.o%j
#SBATCH --error=../results/raw/explore/package.e%j

# Checks a submission package the way it will be graded: GCC/15.2.0 on an ARM node and
# 'make run' inside the package folder (Makefile, src/MD.cpp, inputdata.txt).
#   - first 'make run' in a clean folder: compiles, then runs
#   - 5 more 'make run': runs only (md is already built)
# Every run is checked against the original program (averages + per-column digits).
# The copy runs in node-local memory (/dev/shm), so the shared file system adds no noise.
# Submit from benchmarks/:  sbatch check_package.sh ../versions/v1_5_tuned_simd

PKG=${1:?usage: sbatch check_package.sh <package folder>}
ml GCC/15.2.0
cd "$SLURM_SUBMIT_DIR"
REF=$(tail -1 reference/ref_average.txt | tr -d '\r' | tr -s ' ')
REFOUT=$(tr -d '\r' < reference/ref_output.txt | tail -1)
echo "package: $PKG"

RUN=/dev/shm/pkg_$SLURM_JOB_ID
mkdir -p $RUN && cp -r "$PKG"/. $RUN/ && cd $RUN
trap "rm -rf $RUN" EXIT
rm -f md cp_average.txt cp_output.txt cp_traj.xyz
echo "files: $(find . -type f | sort | tr '\n' ' ')"

digits() {   # last line of cp_output.txt vs the original program's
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
check() { [ "$(tail -1 cp_average.txt | tr -d '\r' | tr -s ' ')" = "$REF" ] && echo ok || echo MISMATCH; }

start=$(date +%s%N); make run > run.log 2>&1; end=$(date +%s%N)
echo "== first 'make run' in a clean folder (compile + run) =="
grep -E "^g\+\+|^gcc|rror|arning" run.log | head
echo "make run (clean) time_ms=$(( (end - start) / 1000000 )) check=$(check) $(digits)"
for rep in 1 2 3 4 5; do
  start=$(date +%s%N); make run > /dev/null 2>&1; end=$(date +%s%N)
  echo "make run rep=$rep time_ms=$(( (end - start) / 1000000 )) check=$(check) $(digits)"
done
echo "done"
