CC = g++
SRC = src/
CFLAGS = -O3 -ffast-math

.DEFAULT_GOAL = md

md:     $(SRC)MD.cpp
	$(CC) $(CFLAGS) $(SRC)MD.cpp -lm -o md

clean:
	rm -f ./md

run:    md
	./md     < inputdata.txt
