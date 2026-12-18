# Needs the modules loaded by run.sh (CUDA and a GCC that it supports).
NVCC = nvcc
# -arch=sm_80: code for the A100. By default nvcc targets older GPUs, which cannot add
# doubles atomically.
NVFLAGS = -O3 -arch=sm_80

.DEFAULT_GOAL = md

md:     src/MD.cu
	$(NVCC) $(NVFLAGS) src/MD.cu -o md

clean:
	rm -f ./md

# Submits the run to a GPU node of Deucalion; the job compiles the program there.
run:
	sbatch run.sh
