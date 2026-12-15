# Shared by the size tests 13_sizes_*.sh: the same atom counts, checks and runs on every machine.
SIZES="2000 3500 5000 7000 10000 14000 20000 28000 40000"

REFDIR=$(pwd)/reference/sizes   # average lines of V1.5 for each size (5000 = original program)

# Prints the source of a CPU version with another number of atoms.
at_size() {   # $1 = version folder, $2 = atoms
  sed "s/MAXPART=5001/MAXPART=$2+1/; s/N = 5000;/N = $2;/" $ROOT/versions/$1/src/MD.cpp
}

# Like timed(), but checks against the reference of that size and shows the line if it differs.
timed_size() {   # $1 = start of the output line, $2 = binary, $3 = atoms
  local line
  REF=$(tail -1 $REFDIR/avg_$3.txt | tr -d '\r' | tr -s ' ')
  line=$(timed "$1" $2 2> phases.txt)
  echo "$line $(cat phases.txt)"
  case "$line" in *MISMATCH*) echo "  got:      $(tail -1 cp_average.txt)"; echo "  expected: $REF";; esac
}
