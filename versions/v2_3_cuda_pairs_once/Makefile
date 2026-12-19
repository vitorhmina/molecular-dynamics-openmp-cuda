# Final version (V2.3): the whole time step on an NVIDIA A100 GPU, each pair of atoms computed once.
#   make        builds ./md (needs nvcc; if it is not on the PATH, loads the modules below first)
#   make run    submits run.sh to a GPU node of Deucalion with sbatch; the job builds and runs md
#               with inputdata.txt (5000 atoms). Output: md.o<job>, time and errors: md.e<job>,
#               and the program's files cp_output.txt, cp_average.txt and cp_traj.xyz.
#   make clean  removes ./md
# Another account or partition:  make run ACCOUNT=<account> PARTITION=<partition>

NVCC = nvcc
# -arch=sm_80: code for the A100. By default nvcc targets older GPUs, which cannot add
# doubles atomically.
NVFLAGS = -O3 -arch=sm_80
MODULES = GCC/13.3.0 CUDA/12.6.0

ACCOUNT ?= f202500010hpcvlabuminhog
PARTITION ?= dev-a100-40

.DEFAULT_GOAL = md

md:     src/MD.cu
	@if command -v $(NVCC) > /dev/null 2>&1; then \
	  echo "$(NVCC) $(NVFLAGS) src/MD.cu -o md"; \
	  $(NVCC) $(NVFLAGS) src/MD.cu -o md; \
	else \
	  echo "ml $(MODULES); $(NVCC) $(NVFLAGS) src/MD.cu -o md"; \
	  bash -lc 'ml $(MODULES) && $(NVCC) $(NVFLAGS) src/MD.cu -o md'; \
	fi

clean:
	rm -f ./md

run:
	sbatch -A $(ACCOUNT) -p $(PARTITION) run.sh

.PHONY: clean run
