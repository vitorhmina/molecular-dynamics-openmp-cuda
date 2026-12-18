# Shared by the tests with more time steps 17_steps_*.sh: 5000 atoms, the same checks everywhere.
# Predictions, made before the runs: plotting/predict_pairs_steps.py
STEPS="200 500 1000 2000 5000"
STEPSDIR=$(pwd)/reference/steps   # average lines of V1.5 for each number of steps

# Prints the source of a version with another number of time steps.
at_steps() {   # $1 = source file, $2 = steps
  sed "s/NumTime=200;/NumTime=$2;/" $1
}

# Largest accepted relative difference in the average temperature and pressure. Rounding
# differences grow with every step, so in longer runs correct versions do not agree in every
# digit: between our CPU versions the pressure differed by 1e-13 of its value at 1000 steps (the
# last printed digit), 2e-9 at 2000 and 2e-3 at 5000. The limits leave a margin above that, so
# the check is strict up to 2000 steps and weak at 5000. At 200 the whole line must be equal (0).
tolerance() {   # $1 = steps
  case $1 in 200) echo 0;; 500) echo 1e-12;; 1000) echo 1e-10;; 2000) echo 1e-6;; *) echo 1e-2;; esac
}

# Like timed(), with the check above; also prints the two relative differences.
timed_steps() {   # $1 = start of the output line, $2 = binary, $3 = steps
  local line got
  REF=$(tail -1 $STEPSDIR/avg_$3.txt | tr -d '\r' | tr -s ' ')
  : > cp_average.txt   # empty it, so a failed run is not checked against the previous result
  line=$(timed "$1" $2 2> phases.txt)
  got=$(tail -1 cp_average.txt | tr -d '\r' | tr -s ' ')
  echo "$line $(cat phases.txt)" | awk -v got="$got" -v ref="$REF" -v tol=$(tolerance $3) '
    function diff(a, b) { return b == 0 ? 1 : (a > b ? a - b : b - a) / b }
    { split(got, g, " "); split(ref, r, " "); dT = diff(g[2], r[2]); dP = diff(g[3], r[3])
      if (tol > 0) sub(/check=[^ ]*/, (dT <= tol && dP <= tol) ? "check=ok" : "check=MISMATCH")
      printf "%s dT=%.1e dP=%.1e\n", $0, dT, dP }'
}
