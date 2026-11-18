CC = g++
SRC = src/
CFLAGS = -O3 -ffast-math -march=native -fopenmp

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
