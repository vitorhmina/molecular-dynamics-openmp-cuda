CC = g++
SRC = src/
# -mcpu=a64fx: code tuned for the A64FX. -msve-vector-bits=512: its vectors are exactly
# 512 bits (8 doubles); without it GCC used 128-bit vectors (2 doubles) for the force loop.
# -mlow-precision-div with 3 correction steps: 1/r^2 from a fast estimate refined 3 times
# (faster with 512-bit vectors, same printed digits as a normal division).
CFLAGS = -O3 -ffast-math -fopenmp -mcpu=a64fx -msve-vector-bits=512 -mlow-precision-div --param=aarch64-double-recp-precision=3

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
