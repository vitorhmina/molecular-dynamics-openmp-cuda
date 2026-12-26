# Runs on a normal Linux machine (or WSL) with g++ and OpenMP; no supercomputer needed.
# The benchmarks of the reports are the Slurm scripts in benchmarks/.
#
#   make check                 V1.5 gives the same results as the original program
#   make speedup               original against V1.5, 2000 atoms, all threads
#   make speedup ATOMS=5000    the full problem of the reports
#   make clean

.PHONY: check speedup clean

check:
	@bash benchmarks/local.sh check

speedup:
	@ATOMS=$(ATOMS) bash benchmarks/local.sh speedup

clean:
	rm -rf build
