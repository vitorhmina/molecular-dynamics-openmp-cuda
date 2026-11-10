CC = g++
SRC = src/
CFLAGS = -O3 -ffast-math -fopenmp
ACC ?= 1

.DEFAULT_GOAL = md

md:     $(SRC)MD.cpp
	$(CC) $(CFLAGS) -DACC_VARIANT=$(ACC) $(SRC)MD.cpp -lm -o md

clean:
	rm -f ./md

export OMP_NUM_THREADS ?= 48
export OMP_SCHEDULE ?= static,1
run:    md
	./md     < inputdata.txt