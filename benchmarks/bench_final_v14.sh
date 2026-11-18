#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p normal-arm
#SBATCH -t 00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/final_v14/final.o%j
#SBATCH --error=../results/raw/final_v14/final.e%j

# Final version V1.4 (versions/v1_4_tuned): V1.3 + schedule(dynamic,16) in the code
# + OMP_PLACES=cores, OMP_PROC_BIND=spread in the Makefile.
#   1) 48 threads, 5 alternating repeats: V1.3 as in the scaling campaign vs V1.4,
#      with and without OMP_WAIT_POLICY=active (the settings were only tested one at a time)
#   2) 'make run' exactly as the evaluator will run it, 3 repeats
#   3) strong scaling of V1.4, 1 to 48 threads, 3 repeats -> scaling_v14.csv
# Submit from benchmarks/ in a clone of the repo:  sbatch bench_final_v14.sh

ml GCC/15.2.0
cd "$SLURM_SUBMIT_DIR"

ROOT=..
INPUT=$ROOT/versions/v0_sequential/inputdata.txt
CSV=$ROOT/results/raw/final_v14/scaling_v14.csv
FLAGS="-O3 -ffast-math -march=native -fopenmp"
g++ $FLAGS $ROOT/versions/v1_3_fused/src/MD.cpp -lm -o md_v1_3
g++ $FLAGS $ROOT/versions/v1_4_tuned/src/MD.cpp -lm -o md_v1_4

timed() {   # $1 = label, rest = command
  label=$1; shift
  start=$(date +%s%N)
  "$@" > /dev/null
  end=$(date +%s%N)
  echo "config=$label rep=$rep time_ms=$(( (end - start) / 1000000 ))"
}

echo "reference average line:"
tail -1 reference/ref_average.txt

echo "== 1) 48 threads =="
export OMP_NUM_THREADS=48
for rep in 1 2 3 4 5; do
  # V1.3 as measured in the scaling campaign: static,1, no binding
  timed v1_3_static1 env OMP_SCHEDULE=static,1 bash -c "./md_v1_3 < $INPUT"
  timed v1_4_spread env OMP_PLACES=cores OMP_PROC_BIND=spread bash -c "./md_v1_4 < $INPUT"
  timed v1_4_spread_active env OMP_PLACES=cores OMP_PROC_BIND=spread OMP_WAIT_POLICY=active \
        bash -c "./md_v1_4 < $INPUT"
done
echo "   avg: $(tail -1 cp_average.txt)"

echo "== 2) make run (versions/v1_4_tuned, Makefile settings only) =="
make -s -C $ROOT/versions/v1_4_tuned clean md
for rep in 1 2 3; do
  timed make_run env -u OMP_NUM_THREADS make -s -C $ROOT/versions/v1_4_tuned run
done
echo "   avg: $(tail -1 $ROOT/versions/v1_4_tuned/cp_average.txt)"

echo "== 3) strong scaling of V1.4 =="
export OMP_PLACES=cores OMP_PROC_BIND=spread
echo "version,threads,rep,time_ms" > $CSV
for t in 1 2 4 8 12 16 24 32 48; do
  export OMP_NUM_THREADS=$t
  for rep in 1 2 3; do
    start=$(date +%s%N)
    ./md_v1_4 < $INPUT > /dev/null
    end=$(date +%s%N)
    echo "md_v1_4,$t,$rep,$(( (end - start) / 1000000 ))" >> $CSV
  done
done
echo "   avg: $(tail -1 cp_average.txt)"
echo "done"
