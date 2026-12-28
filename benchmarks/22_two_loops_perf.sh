#!/bin/bash
#SBATCH -A f202500010hpcvlabuminhoa
#SBATCH -p dev-arm
#SBATCH -t 00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --output=../results/raw/22_two_loops_perf/perf.o%j
#SBATCH --error=../results/raw/22_two_loops_perf/perf.e%j

# 22) Why "each pair twice" (V3) with two inner loops, before and after atom i, took 2.5 s
#     against 0.53 s with one loop over all atoms (job 9), although GCC reports 512-bit
#     vectors for both. perf stat (cycles, instructions) at 48 threads, then the hottest
#     instructions of the force loop from perf annotate.
# Submit from benchmarks/:  sbatch 22_two_loops_perf.sh

source ./common.sh
FINAL="-O3 -ffast-math -fopenmp -mcpu=a64fx -msve-vector-bits=512 -mlow-precision-div --param=aarch64-double-recp-precision=3"
WORK=/dev/shm/twoloops_$SLURM_JOB_ID
mkdir -p $WORK && trap "rm -rf $WORK" EXIT
cp $INPUT $WORK/inputdata.txt
LIST="two_loops soa soa_one_loop"

for c in $LIST; do
  g++ $FINAL $ROOT/variants/optimised/var3_candidates/$c.cpp -lm -o $WORK/md_$c
done

cd $WORK
INPUT=$WORK/inputdata.txt
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_NUM_THREADS=48
for c in $LIST; do
  timed "candidate=$c threads=48 rep=1" md_$c
  perf stat -x, -e cycles,instructions -o stat_$c.txt ./md_$c < $INPUT > /dev/null
  echo "perfstat=$c threads=48 $(grep -E 'cycles|instructions' stat_$c.txt | awk -F, '{printf "%s=%s ", $3, $1}')"
done

for c in two_loops soa_one_loop; do
  perf record -q -o rec_$c.data ./md_$c < $INPUT > /dev/null 2>&1
  echo "== perf report: $c =="
  perf report -i rec_$c.data --stdio --sort symbol 2>/dev/null | grep -v "^#" | grep -v "^$" | head -6
  sym=$(perf report -i rec_$c.data --stdio --sort symbol 2>/dev/null | grep -v "^#" | awk 'NF {print $3; exit}')
  echo "== perf annotate $sym: $c (40 hottest instructions, % of samples) =="
  perf annotate -i rec_$c.data --stdio -s "$sym" 2>/dev/null | grep -E "^ +[0-9]+\.[0-9]+ +:" | sort -rn | head -40
  echo "== instruction kinds in $sym: $c =="
  perf annotate -i rec_$c.data --stdio -s "$sym" 2>/dev/null | grep -E "^ +[0-9]+\.[0-9]+ +:" |
    awk '{for (i = 1; i <= NF; i++) if ($i ~ /^[a-z][a-z0-9.]+$/ && $i !~ /^(x|w|z|p|d|v|s)[0-9]/) {print $i; break}}' |
    sort | uniq -c | sort -rn | head -25
done
echo "done"
