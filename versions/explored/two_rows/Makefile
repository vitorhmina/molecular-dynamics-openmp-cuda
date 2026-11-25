CC = g++
SRC = src/
# Vectorization switched off on purpose: this version measures how fast the force loop
# can get without vector instructions (two atoms per iteration instead).
CFLAGS = -O3 -ffast-math -fopenmp -mcpu=a64fx -fno-tree-vectorize

.DEFAULT_GOAL = md

md:     $(SRC)MD.cpp
	$(CC) $(CFLAGS) $(SRC)MD.cpp -lm -o md

clean:
	rm -f ./md

# 48 threads = one per A64FX core. Threads are pinned to cores and spread evenly
# over the 4 core groups (CMGs), which was faster and more stable than no binding.
export OMP_NUM_THREADS ?= 48
export OMP_PLACES ?= cores
export OMP_PROC_BIND ?= spread
run:    md
	./md     < inputdata.txt
