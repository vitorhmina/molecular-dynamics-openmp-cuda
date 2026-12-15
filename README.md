# OpenMP Molecular Dynamics on the A64FX

**326 s → 0.51 s, 638× faster**, with the same results: a Lennard-Jones molecular dynamics simulation of 5000 argon atoms, parallelised with OpenMP on one 48-core A64FX node of the [Deucalion](https://www.macc.fccn.pt/) supercomputer. For the simulation, 1 ps of argon now takes half a second instead of 5.4 minutes.

The speedup has three measured sources:

| Source | Effect |
| --- | --- |
| Less work per pair of atoms (slow and repeated operations removed) | 86 → 39 instructions per pair |
| 48 cores (OpenMP threads) | 45× over one thread |
| 8 pairs per instruction (512-bit SVE vectors) | a further 3.5× |

**Techniques:** OpenMP (reductions, loop scheduling, thread pinning, `omp simd`), ARM SVE vectorisation, GCC tuning, profiling with `perf`, strong-scaling analysis, Slurm jobs on a supercomputer.

**Report:** [English](docs/report/report_en.pdf) · [Portuguese](docs/report/report.pdf) (2 pages + annex). Course project for Parallel Computing, MSc in Informatics Engineering, University of Minho, 2026/2027 ([assignment](docs/WA1_26-27.pdf)).

## The simulation

5000 argon atoms in a closed box at 100 K, for 200 time steps of 5 fs. Every two atoms repel when very close and weakly attract further apart. No pair is skipped, so each step goes through all 12.5 million pairs, and doubling the atoms quadruples the work.

The positions, velocities and accelerations (120 KB each) fit in cache, and each pair needs about 30 operations and one division. The program is limited by computation, not memory, so the way to speed it up is fewer operations per pair, more cores, and several pairs per instruction.

## Where the time goes

`perf` on the original code shows two functions taking 99.95 % of the time, both loops over every pair of atoms:

| Function | Share of run time | Work per call |
| --- | ---: | --- |
| `Potential` | 66.5 % | every pair twice (25 M), with `pow` and `sqrt` |
| `computeAccelerations` | 33.4 % | every pair once (12.5 M) |
| everything else | 0.05 % | loops over the atoms |

Each step needs the positions from the previous one, so the steps run in order: the threads split the pairs within each step.

## Splitting the work without losing updates

Each pair adds its force to *both* atoms (Newton's third law), so if the original loop is split across threads, two threads can update the same atom at once and lose an update. We built three race-free versions and measured how much each gains from 16 to 48 threads (ideally 3×):

| Variant | How | 16 threads | 48 threads | Gain 16 → 48 |
| --- | --- | ---: | ---: | ---: |
| 1. private copies | each thread adds into its own copy; copies summed once per step | 20.6 s | **7.24 s** | **2.84×** |
| 2. atomic updates | one shared array, every update atomic | 76.3 s | 34.5 s | 2.21× |
| 3. no third law | each thread computes the full force of its own atoms | 27.4 s | 9.69 s | 2.82× |

With atomic updates, threads that reach the same atom wait for each other, and the waiting grows with the threads. Variants 1 and 3 scale almost ideally, but variant 3 computes every pair twice, while variant 1 only adds one copy per thread per step. Variant 1 became the base of every later version.

## From 7.6 s to 0.51 s

Each version fixes what measuring the previous one showed:

| Version | What the measurement showed | Change | Time (48 threads) | Speedup |
| --- | --- | --- | ---: | ---: |
| original | | sequential code | 325.9 s | 1× |
| V1.0 | | variant 1 + parallel `Potential` | 7.61 s | 43× |
| V1.1 | `Potential` does every pair twice, with `pow` | each pair once, no `pow`/`sqrt` | 3.14 s | 104× |
| V1.2 | the force loop has the same slow operations | multiplications and one division | 2.13 s | 153× |
| V1.3 | both loops read the same positions | energy computed in the force loop | 1.89 s | 172× |
| V1.4 | the first atoms have the most pairs, so `static` gives the first thread almost twice the work | `schedule(dynamic,16)`, threads pinned to cores | 1.82 s | 179× |
| V1.5 | no vector instructions, 39 instructions per pair | `omp simd` | 1.16 s | 282× |
| | GCC used 128-bit vectors (2 pairs) | `-msve-vector-bits=512` (8 pairs) | 0.71 s | 456× |
| | the division now dominates | `-mlow-precision-div` (same digits) | **0.51 s** | **638×** |

![Speedup of each version at 48 threads](results/figures/png/fig_v2_versions.png)

The fast division only pays off once the loop is vectorised: without vectors it is slower (V1.4 goes from 1.80 s to 2.09 s). V1.0–V1.4 and the V1.5 steps were timed in two Slurm jobs, median of 5 runs each.

## Performance analysis

![perf stat per pair and perf record at 48 threads](results/figures/png/fig_v2_perf.png)

**Work per pair.** The gains come from doing less work per pair: V1.4 removed the slow, repeated operations (86 → 39 instructions per pair), and V1.5 handles 8 pairs per instruction (7.7). The time drops less than the instruction count, because each vector instruction takes more cycles to complete.

![Strong scaling on A64FX and x86](results/figures/png/fig_v2_scaling.png)

**Strong scaling** (the same problem with more and more threads). V1.5 is faster at every thread count, but the gap shrinks: 4.5× at one thread, 3.5× at 48, and the efficiency drops from 94 % (V1.4) to 74 % (V1.5). V1.5 does not split the work worse: the time lost compared with a perfect split is similar (0.11 s and 0.14 s), but with the faster computation it weighs 26 % instead of 6 %. `perf record` shows where it goes: 6.8 % waiting for the lock that adds the private copies one at a time, and 11.8 % waiting at the end of the loop.

**Beyond 48 threads.** On the A64FX, extra threads take turns on the 48 cores, and one waiting thread delays the whole step (0.80 s with 64 threads, 1.00 s with 96), so the Makefile uses 48. On a 128-core x86 node V1.5 reaches 0.32 s but levels off at 39×: each extra thread is one more copy to add every step.

## Correctness

Every benchmark run is checked against the original output. In the 129 runs of the final job the averages are identical; in the last step only the pressure (14 of 17 digits) and the energies' last digit differ, because the threads add the same numbers in a different order.

## How to run

Each version folder builds and runs on its own with GCC and OpenMP. The final version targets the A64FX:

```bash
cd versions/v1_5_tuned_simd
make            # builds ./md (-O3 -ffast-math -fopenmp -mcpu=a64fx -msve-vector-bits=512 ...)
make run        # 48 threads, pinned to cores; writes cp_output.txt and cp_average.txt
```

On another machine, use `versions/v1_4_tuned` (portable flags) and set the thread count yourself, e.g. `OMP_NUM_THREADS=8 make run`.

## Reproducing the measurements

The benchmarks are Slurm scripts for Deucalion. Each compiles the code from `versions/` or `variants/`, checks every run against `benchmarks/reference/`, and writes its log to `results/raw/`. Submit them from `benchmarks/`, e.g. `sbatch 6_final.sh`.

| Script | What it measures |
| --- | --- |
| `1_force_variants.sh` | the three race-free variants at 16 and 48 threads |
| `2_compiler_flags.sh` | compiler flags and `OMP_WAIT_POLICY` |
| `3_omp_tuning.sh` | loop schedule, thread binding and wait policy for V1.3 |
| `4_all_versions.sh` | original code and V1.0–V1.4 in one job |
| `5_scaling.sh` | strong scaling of V1.0–V1.4, 1 to 48 threads |
| `6_final.sh` | the V1.5 steps, strong scaling up to 96 threads, `perf stat` and `perf record` |
| `7_x86.sh` | strong scaling of V1.4 and V1.5 on a 128-core x86 node |
| `check_package.sh` | builds and runs a submission folder the way it is graded (`make run`) |

Logs from jobs 6 and 7 label V1.5 as `v1_9`, its name before the versions were renumbered.

`python plotting/make_figures.py` rebuilds every table in `results/data/` and every figure (PDF in `results/figures/en/` and `pt/`), and copies the report's figures to `docs/figures/`. `bash make_submission.sh` builds the submission package in `submission/`.

## Repository

```text
versions/            one folder per version, each with Makefile, inputdata.txt and src/MD.cpp
  v0_sequential/       original code
  v1_0_parallel/ ... v1_4_tuned/
  v1_5_tuned_simd/     final version
  explored/            other versions tried, not in the report (logs in results/raw/explore/)
variants/            the three race-free force-loop variants
benchmarks/          Slurm scripts (common.sh holds the shared setup), reference/ = original output
plotting/            make_figures.py builds every table and figure; style.py is the shared look
docs/                report/ = the delivered report, report_revised/ = the copy revised after the teacher's feedback (both in Portuguese and English); WA1_26-27.pdf = the assignment
submission/          the delivered package: final version + report.pdf, and its zip
results/raw/         raw Slurm logs and perf output, one folder per experiment
results/data/        tables computed from raw/
results/figures/     PDF figures in English (en/) and Portuguese (pt/), PNG copies for this README (png/)
```

## Authors

| Name | Number |
| --- | --- |
| Bruna Paço | AE9976 |
| Vítor Mina | PG64044 |
