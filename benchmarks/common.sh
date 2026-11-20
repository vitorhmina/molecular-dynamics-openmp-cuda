# Shared setup, sourced by every benchmark script in this folder.
# Every timed run prints ONE line in the same format, which plotting/make_figures.py reads:
#   <what>=<label> [threads=N] rep=R time_ms=MS check=ok|MISMATCH
# check compares the run's last cp_average.txt line with reference/ref_average.txt.

ml GCC/15.2.0
cd "$SLURM_SUBMIT_DIR"

ROOT=..
INPUT=$ROOT/versions/v0_sequential/inputdata.txt
FLAGS="-O3 -ffast-math -march=native -fopenmp"
REF=$(tail -1 reference/ref_average.txt | tr -d '\r' | tr -s ' ')
TIMEOUT=${TIMEOUT:-600}      # seconds; a run that takes longer is cut off

echo "reference average line:"
echo "$REF"

timed() {   # $1 = start of the output line (e.g. "version=v1_3 rep=1"), $2 = binary
  local start end ok
  start=$(date +%s%N)
  timeout "$TIMEOUT" "./$2" < "$INPUT" > /dev/null
  end=$(date +%s%N)
  if [ "$(tail -1 cp_average.txt | tr -d '\r' | tr -s ' ')" = "$REF" ]; then ok=ok; else ok=MISMATCH; fi
  echo "$1 time_ms=$(( (end - start) / 1000000 )) check=$ok"
}

# The settings each version was designed for: V1.0-V1.3 static,1 and no binding,
# V1.4 the ones in its Makefile (dynamic,16 is in the code; threads pinned and spread).
version_env() {   # $1 = version folder name
  unset OMP_SCHEDULE OMP_PLACES OMP_PROC_BIND OMP_WAIT_POLICY
  case $1 in
    v1_4_*) export OMP_PLACES=cores OMP_PROC_BIND=spread ;;
    *)      export OMP_SCHEDULE=static,1 ;;
  esac
}
