# cp-tp

## Repository layout

```
versions/            one folder per code version (each: Makefile, inputdata.txt, src/MD.cpp; `make run` works)
  v0_sequential/       original sequential code (baseline, 325 s)
  v1_0_parallel/       first parallel version = variant 1 + parallel Potential (O(N^2), pow)
  v1_1_half_potential/ Potential visits each pair once, no pow/sqrt
  v1_2_fast_force/     V1.1 + force loop without pow, one division
  v1_3_fused/          potential energy computed inside the force loop
  v1_4_tuned/          V1.3 + schedule(dynamic,16) in the code + spread binding in the Makefile  <- final
variants/            phase (ii): the three race-free force-loop alternatives (on top of V1.0)
  var1_reduction/      private copies of a[] + reduction(+:a)        (chosen)
  var2_atomic/         shared a[] with omp atomic
  var3_no_newton3/     each pair computed twice, each thread owns its rows
benchmarks/          Slurm scripts, run by hand on Deucalion (normal-arm); reference/ = original output
plotting/            make_figures.py builds every figure and table; style.py is the shared look
results/raw/         what the cluster jobs wrote, untouched, one folder per experiment: Slurm .o logs,
                     perf output, and the timing CSVs the scaling jobs write directly
results/data/        tables computed from raw/ by make_figures.py (means, ranges, speedups);
                     safe to delete, they are rebuilt by one command
results/figures/     PDF figures (one IEEE column wide)
make_submission.sh   builds submission/ae9976_pg64044.zip (Makefile, inputdata.txt, src/, report.pdf)
```

The variant sources were originally one file selected with `-DACC_VARIANT=1|2|3`
(commit e0fe0c4); the folders above are that file split into its three branches.

### Experiments

| Experiment | Script | Code compared | Raw output | Table / figure |
|---|---|---|---|---|
| Baseline profile (hot spots) | (perf, by hand) | v0_sequential | `raw/baseline/` | `hotspots.csv`, `fig_hotspots.pdf` |
| Force-loop variants, 16/48 thr | `bench_variants.sh` | var1, var2, var3 | `raw/variants/` | `variants.csv`, `fig_variants.pdf` |
| Compiler flags + wait policy | `bench_flags.sh` | var1 | `raw/flags/` | `flags.csv`, `fig_flags.pdf` |
| Half-pair Potential | `bench_potential_v11.sh` | v1_0 vs v1_1 | `raw/potential_v11/` | `versions.csv`, `fig_versions.pdf` |
| Fast force + fused potential | `bench_fused_v13.sh` | v1_1, v1_2, v1_3 | `raw/fused_v13/` | `versions.csv`, `fig_versions.pdf` |
| Strong scaling 1-48 thr | `bench_scalability.sh` | v1_1, v1_2, v1_3 | `raw/scalability/` | `scaling_summary.csv`, `fig_scaling.pdf` |
| Schedule / binding / wait policy | `bench_tuning_v13.sh` | v1_3 | `raw/tuning_v13/` | `tuning_v13.csv`, `fig_tuning.pdf` |
| Final version: combined settings, `make run`, scaling | `bench_final_v14.sh` | v1_3 vs v1_4 | `raw/final_v14/` | V1.4 curve in `fig_scaling.pdf` |

All tables and figures come from one command: `python plotting/make_figures.py` (needs matplotlib).
Every figure is one IEEE column wide (3.5 in, Times, 7-8 pt, embedded fonts), so include them
unscaled with `\includegraphics[width=\columnwidth]{fig_versions.pdf}`. `fig_hotspots`, `fig_variants`,
`fig_versions` and `fig_scaling` are the report's Figs. 1-4; `fig_flags` and `fig_tuning` back the
flag and tuning choices.

Versions were renumbered after these runs (old V1.1a is now V1.2, old V1.2 is now V1.3). The raw
logs keep the binary names they were run with (`md_v11`, `md_a`, `md_v12`); `make_figures.py` maps
them to the new numbers. New runs use `md_v1_1`, `md_v1_2`, `md_v1_3`.

**Running a benchmark on Deucalion.** Every script compiles the code straight from the
`versions/` and `variants/` folders, checks the result against `benchmarks/reference/` (the
output of the original sequential code), and writes its Slurm log into `results/raw/<experiment>/`.
With the repo cloned on the cluster:

```bash
cd cp-tp/benchmarks
sbatch bench_variants.sh        # or any other bench_*.sh
squeue --me
```

`.gitattributes` forces LF line endings for `*.sh` and `Makefile`, so no `sed -i 's/\r$//'` is needed.
Binaries and `cp_*.txt` outputs are ignored by git.

---

# Understanding the MD parallelization (study notes)

These notes explain what the code does, how the three variants differ, and what
the results mean. Most oral-defence questions are answered here.

---

## 1. What the program simulates

5000 argon atoms move inside a box. At each of the 200 time steps the program:

1. computes the force between every pair of atoms (Lennard-Jones potential),
2. moves the atoms using Newton's laws (Velocity Verlet method),
3. bounces atoms that leave the box off the walls (elastic walls),
4. measures temperature, pressure, kinetic energy and potential energy.

Time steps must run one after another (step *t+1* needs the positions from step
*t*), so the parallelism has to be **inside** a time step.

Input (`inputdata.txt`, read from standard input): `cp` (title), `Ar` (gas),
`100` (initial temperature in K), `35000` (density in mol/m^3). `N = 5000` is
fixed in the code. The loop runs 201 times (`NumTime = 200`, loop `i < NumTime+1`).

---

## 2. The original code, block by block

| Block | What it does | Cost | Share of run time | Parallelized? |
|---|---|---|---|---|
| Global arrays `r`, `v`, `a` | Position, velocity, acceleration of each atom (`[MAXPART][3]`) | memory | - | - |
| `main()` | Reads input, converts to natural units, opens output files, runs the time loop, writes averages | O(steps) | ~0 | no |
| `initialize()` | Puts atoms on a cubic lattice | O(N) once | ~0 | no |
| `initializeVelocities()` | Random velocities, removes net drift, rescales to the initial temperature | O(N) once | ~0 | no |
| `gaussdist()` | Gaussian random numbers (uses `rand()` with hidden static state) | O(N) once | ~0 | no (not thread-safe) |
| `VelocityVerlet()` | Moves atoms (see below) | O(N) + force call | 0.01 % self | no |
| `computeAccelerations()` | Force on every atom from every other atom | **O(N^2/2)** | **33.4 %** | **yes** |
| `Potential()` | Total potential energy | **O(N^2)** | **66.5 %** | **yes** |
| `Kinetic()`, `MeanSquaredVelocity()` | Sums over velocities | O(N) | ~0 | no |

### The time loop in `main()`

```
initialize(); computeAccelerations();          // once, before the loop
for each of the 201 iterations:
    Press = VelocityVerlet(...)                // move atoms, return pressure
    mvs   = MeanSquaredVelocity()              // from velocities
    KE    = Kinetic()                          // from velocities
    PE    = Potential()                        // from positions
    Temp, gc, Z ...                            // a few scalar formulas
    write one line to cp_output.txt
after the loop: averages -> cp_average.txt
```

### `VelocityVerlet()` in four steps

1. **Update positions and half of the velocity** with the old acceleration:
   `r += v*dt + 0.5*a*dt^2`, `v += 0.5*a*dt`. Each atom is independent.
2. **`computeAccelerations()`** at the new positions. Needs *all* new positions,
   so it must wait for step 1.
3. **Second half of the velocity update** with the new acceleration.
4. **Elastic walls**: if an atom is outside the box, flip that velocity component
   and add its momentum change to the pressure sum `psum`.

### `computeAccelerations()` (hot spot, 33.4 %)

For every pair of atoms `i < j`:

```
rij = r[i] - r[j]            (3 components)
rSqd = |rij|^2
f = 24 * (2*rSqd^-7 - rSqd^-4)     // derivative of Lennard-Jones, sigma = eps = 1
a[i] += rij * f
a[j] -= rij * f                    // Newton's 3rd law: equal and opposite
```

There are N(N-1)/2 = about 12.5 million pairs per call. Writing to **both**
`a[i]` and `a[j]` is the source of the data-race problem.

### `Potential()` (hot spot, 66.5 %)

For every ordered pair `i != j` it adds `4*(quot^12 - quot^6)` with `quot = 1/r`.
It visits N(N-1) = about 25 million ordered pairs, so every pair is counted
twice. That is how the original program works and we kept it, so the output
matches the baseline. It costs twice as many pairs as the force loop, which
matches the 2:1 time split in the profile.

---

## 3. Concepts you need (OpenMP in plain words)

| Term | Meaning |
|---|---|
| Thread | One worker. `OMP_NUM_THREADS=48` means 48 workers share the loop. |
| `#pragma omp parallel for` | "Split the iterations of the next `for` loop among the threads." |
| Shared / private variable | Shared: all threads see the same one. Private: each thread has its own copy. |
| Data race | Two threads touch the same memory at the same time and at least one writes. The result becomes wrong and unpredictable. |
| `reduction(+:x)` | Each thread gets a private copy of `x` starting at 0. At the end all copies are added into the real `x`. No race. |
| `atomic` | The single update that follows happens as one indivisible step. No race, but threads wait for each other. |
| `schedule(...)` | How loop iterations are handed out. `static`: fixed blocks. `static,1`: one iteration at a time in round-robin. `dynamic`: whoever finishes takes the next chunk. `runtime`: read the choice from `OMP_SCHEDULE`. |
| Variables declared inside the loop | Automatically private to each thread. This is why `j`, `k`, `r2`, `f` ... are declared inside the loops in the new code. |

### The race, with numbers

`a[j]` currently holds 1.0. Thread A wants to add +0.5 and thread B wants to
add -0.2. Both read 1.0. A writes 1.5, then B writes 0.8. A's update is lost.
The correct answer is 1.3.

---

## 4. What changed in the new `MD.cpp`

Only two functions changed (plus the `ACC_VARIANT` switch). All other code is the original.

### `Potential()`

```cpp
#pragma omp parallel for reduction(+:Pot) schedule(static)
for (int i=0; i<N; i++) {
    for (int j=0; j<N; j++) { ... Pot += 4*epsilon*(term1 - term2); }
}
```

- Every pair only *adds* to the one number `Pot`, so `reduction(+:Pot)` removes the race.
- Every row `i` has the same amount of work (N-1 pairs), so plain `static` is balanced.
- `j`, `k`, `r2`, `rnorm`, `quot`, `term1`, `term2` are declared inside the loop, so each thread has its own.

### `computeAccelerations()`: three variants

The compiler flag `-DACC_VARIANT=1|2|3` picks one at compile time (`#if`).
**The final submission will keep only the winner, without the `#if`.**

**Variant 1: private copies + reduction (Newton's 3rd law kept)**

```cpp
#pragma omp parallel for reduction(+:a) schedule(runtime)
for (i = 0; i < N-1; i++)
    for (j = i+1; j < N; j++) { ... a[i] += ...; a[j] -= ...; }
```

Each thread gets its own zeroed copy of the whole `a` array (about 120 KB), works
on it without any conflict, and the copies are added into the real `a` at the end.
Work: N(N-1)/2 pairs. Extra cost: the copies and one merge per call.

**Variant 2: atomic updates (Newton's 3rd law kept)**

```cpp
#pragma omp parallel for schedule(runtime)
for (i = 0; i < N-1; i++)
    for (j = i+1; j < N; j++) {
        ...
        #pragma omp atomic
        a[i][k] += rij[k] * f;
        #pragma omp atomic
        a[j][k] -= rij[k] * f;
    }
```

`a` stays shared. Every update is atomic, so none is lost. Same work as variant 1,
but 6 atomic operations per pair.

**Variant 3: no Newton's 3rd law (every pair done twice)**

```cpp
#pragma omp parallel for schedule(static)
for (i = 0; i < N; i++) {
    double ai[3] = {0,0,0};
    for (j = 0; j < N; j++) { if (j == i) continue; ... ai[k] += rij[k]*f; }
    a[i][k] = ai[k];
}
```

Each thread owns whole rows `i` and writes only `a[i]` of its own rows, so there is
no sharing at all (no race, no atomics, no copies). The price: pair (i,j) is
computed once from `i` and again from `j`, so the arithmetic doubles in the force loop.

### The three variants at a glance

| | Variant 1 | Variant 2 | Variant 3 |
|---|---|---|---|
| How the race is avoided | private copies, merged at the end | atomic operations | nothing is shared |
| Pairs computed per force call | N(N-1)/2 | N(N-1)/2 | N(N-1) (2x) |
| Waiting between threads | none until the merge | constant (every update) | none |
| Extra memory | one copy of `a` per thread | none | none |
| Schedule | chosen at run time (triangular loop) | chosen at run time | static (equal rows) |

---

## 5. How the experiment ran

`bench_variants.sh` compiles the **same** `MD.cpp` three times with
`-DACC_VARIANT=1`, `2`, `3` (programs `md_v1`, `md_v2`, `md_v3`), then runs each
at 16 and 48 threads, twice. Each run is the full simulation (N=5000, 201 time
steps) with schedule `static,1`. Flags: `-O3` (optimize), `-ffast-math` (lets the
compiler reorder floating-point operations; results can differ in the last
digits), `-fopenmp` (enable the pragmas), `-lm` (math library).

Speedup = sequential time / parallel time, with the sequential baseline 325.2 s.
Efficiency = speedup / number of threads.

| Variant | 16 threads | 48 threads | Speedup at 48 | Efficiency at 48 |
|---|---|---|---|---|
| 1. Private copies + reduction | 20.56 s | **7.24 s** | **44.9x** | 93.6 % |
| 2. Atomic | 76.3 s | 34.5 s | 9.4x | 19.7 % |
| 3. No 3rd law | 27.4 s | 9.69 s | 33.6x | 69.9 % |

(Means of 2 runs. Variant 1 at 16 threads: speedup 15.8, efficiency 98.9 %.)

### Reading the results

- **Correctness.** All 12 runs print the same average line as the baseline
  (131.45506 K, 131001228.45076 Pa, ...). That supports correctness, but
  race-freedom comes from the design (reduction, atomic, ownership of rows), not
  from the output matching.
- **Variant 1 wins.** Amdahl's law with the serial fraction from the profile
  (about 0.05 %) gives a limit of 46.9x at 48 threads. We reached 44.9x, about
  96 % of that limit, so little is left to gain from parallelism itself.
- **Variant 2 is slow.** Six atomic updates per pair on shared data make threads
  queue behind each other. Likely causes: atomic updates on doubles are
  typically a retry loop, and neighbouring `a[j]` entries sit in the same cache
  lines that other threads are also updating. Going from 16 to 48 threads only
  made it 2.2x faster. (These causes are expected explanations; they were not
  measured separately.)
- **Variant 3 loses because of extra work, not overhead.** It does about 33 % more
  total arithmetic (the force loop doubles, `Potential` is unchanged). Its ideal
  time at 48 threads is about 325 x 1.33 / 48 = 9.0 s, and it measured 9.69 s,
  about 93 % efficient, the same quality as variant 1.
- **Why not exactly 48x.** What remains are the fork/join of two parallel
  regions per time step, the merge of the private copies, the serial part (about
  0.05 %), and small load imbalance. To be measured in the next experiments.

---

## 6. Likely oral-defence questions

1. **Where can a data race happen?** In the force loop: pair (i,j) writes `a[i]`
   and `a[j]`, and two threads can write the same `a[j]`. In `Potential` and the
   wall loop the only shared write is one scalar sum, handled by a reduction.
2. **Why is `reduction` race-free?** Each thread works on its own private copy
   and the copies are combined at the end in a controlled way.
3. **Why declare variables inside the loop?** Variables declared outside the
   parallel loop would be shared by default, which is a race. Inside the loop each
   thread has its own.
4. **Why `static,1` for the force loop?** Row `i` has N-1-i pairs. Plain `static`
   gives thread 0 the longest rows and the last thread the shortest. Round-robin
   rows (`static,1`) give every thread a similar mix. Other schedules are tested
   in the tuning experiment.
5. **Why not parallelize the O(N) loops?** The profile gives them about 0.05 % of
   the time, and starting a parallel region costs about as much as that work. It
   would add code and gain nothing measurable.
6. **Why does variant 3 do twice the work but only about 1.3x slower?** Only the
   force loop doubles. `Potential`, which is two thirds of the time, is unchanged.
7. **Why is the answer not bit-identical?** Reductions add numbers in a different
   order and `-ffast-math` allows reordering. In tests at N=1000 the relative
   difference was about 1e-12.
8. **Why compile on an ARM node?** The login nodes are x86. Code compiled there
   would target the wrong processor.
9. **Why the IPC of 0.33 in the baseline?** The core spends most cycles waiting
   (long-latency operations such as `pow`, `sqrt` and division in the pair
   loops). This is an interpretation that still needs confirming.

---

## 7. Where we are

| Step | Status |
|---|---|
| (i) Hot spots | Done: `Potential` 66.5 %, `computeAccelerations` 33.4 % |
| (ii) Alternatives | Done: three variants, plus discarded ideas (cell lists change the physics; running the two functions in parallel is capped at 1.5x) |
| (iii) Selection with measurements | In progress: variant 1 chosen; schedule and binding tuning, then the full 1 to 48 thread scaling curve |
| (iv) Optimize | Next: for example visit each pair once in `Potential` (half the work, same result), thread binding |
| (v) Measure and discuss | Last: final timings, speedup, efficiency, discussion |