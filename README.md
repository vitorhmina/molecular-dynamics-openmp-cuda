# OpenMP Parallelization of a Molecular Dynamics Simulation

OpenMP parallelization of a Lennard-Jones molecular dynamics code (5000 argon atoms, 201 time steps) on one 48-core A64FX node of the [Deucalion](https://www.macc.fccn.pt/) supercomputer. The original sequential code takes 325 s; the final version takes 1.8 s, about 180× faster, with 93 % parallel efficiency at 48 threads.

Practical assignment 1 for Parallel Computing, MSc in Informatics Engineering, University of Minho, 2026/2027.

## Hot spots

`perf` on the original code shows that two functions take 99.95 % of the time, both loops over every pair of atoms:

| Function | Share of run time | Work per call |
| --- | ---: | --- |
| `Potential` | 66.5 % | every pair twice (25 M), with `pow` and `sqrt` |
| `computeAccelerations` | 33.4 % | every pair once (12.5 M) |
| everything else | 0.05 % | O(N) loops |

Each time step needs the positions from the previous one, so steps have to run in order and the parallelism has to come from inside a step, in these two loops.

## Avoiding the data race

The force loop applies Newton's third law: pair (i, j) adds to `a[i]` and subtracts from `a[j]`, so two threads can update the same atom at the same time. We implemented three race-free versions and timed them at 16 and 48 threads:

| Variant | How | Time at 48 threads | Speedup | Efficiency |
| --- | --- | ---: | ---: | ---: |
| `var1_reduction` | private copy of `a` per thread, `reduction(+:a)` | **7.24 s** | **45×** | **94 %** |
| `var2_atomic` | shared `a`, every update is `omp atomic` | 34.5 s | 9× | 20 % |
| `var3_no_newton3` | each thread owns whole rows, every pair computed twice | 9.69 s | 34× | 70 % |

![Force-loop variants at 16 and 48 threads](results/figures/png/fig_variants.png)

Atomics make threads wait on each other on every update. Dropping Newton's third law removes all sharing but doubles the force-loop arithmetic. The private copies only cost one merge per step, so variant 1 became the base for every later version.

## Versions

Once the loops were parallel, the remaining gains came from doing less work per pair and from tuning OpenMP:

| Version | Change | Time (48 threads) | Speedup |
| --- | --- | ---: | ---: |
| original | sequential code | 325.9 s | 1× |
| V1.0 | variant 1 + parallel `Potential` | 7.61 s | 43× |
| V1.1 | `Potential` visits each pair once, no `pow`/`sqrt` | 3.14 s | 104× |
| V1.2 | force loop without `pow`, one division per pair | 2.13 s | 153× |
| V1.3 | potential energy computed inside the force loop (one pass instead of two) | 1.89 s | 172× |
| V1.4 | `schedule(dynamic,16)` + threads pinned and spread across the 4 core groups | **1.82 s** | **179×** |

All versions run in the same Slurm job, 5 runs each. Every run is checked against the original output: the averages match exactly, and per-step values differ by at most 3·10⁻¹³ (relative), because sums are added in a different order.

![Execution time of each version at 48 threads](results/figures/png/fig_versions.png)

Strong scaling from 1 to 48 threads improved with each version. At 48 threads, the parallel efficiency (T₁/Tₚ divided by the number of threads) went from 83 % (V1.1) to 93 % (V1.4). The schedule, thread-binding and wait-policy tests behind V1.4 are in `results/data/3_omp_tuning.csv`.

![Strong scaling from 1 to 48 threads](results/figures/png/fig_scaling.png)

PDF versions of all figures: [hot spots](results/figures/en/fig_hotspots.pdf) · [variants](results/figures/en/fig_variants.pdf) · [versions](results/figures/en/fig_versions.pdf) · [scaling](results/figures/en/fig_scaling.pdf) · [compiler flags](results/figures/en/fig_flags.pdf) · [OpenMP tuning](results/figures/en/fig_tuning.pdf)

## How to run

Each version folder builds and runs on its own. You need GCC with OpenMP support:

```bash
cd versions/v1_4_tuned
make            # builds ./md (-O3 -ffast-math -march=native -fopenmp)
make run        # 48 threads, pinned to cores; writes cp_output.txt and cp_average.txt
```

On a machine with fewer cores, set the thread count yourself, e.g. `OMP_NUM_THREADS=8 make run`.

The benchmarks are Slurm scripts for Deucalion's `normal-arm` partition. Each compiles the code from `versions/` or `variants/`, checks every run against `benchmarks/reference/`, and writes its log to `results/raw/`:

```bash
cd benchmarks
sbatch 4_all_versions.sh
```

| # | Script | What it measures |
| --- | --- | --- |
| 1 | `1_force_variants.sh` | the three race-free variants at 16 and 48 threads |
| 2 | `2_compiler_flags.sh` | compiler flags and `OMP_WAIT_POLICY` |
| 3 | `3_omp_tuning.sh` | loop schedule, thread binding and wait policy for V1.3 |
| 4 | `4_all_versions.sh` | original code and V1.0–V1.4 in one job |
| 5 | `5_scaling.sh` | strong scaling of V1.0–V1.4, 1 to 48 threads |

## Repository

```text
versions/            one folder per version, each with Makefile, inputdata.txt and src/MD.cpp
  v0_sequential/       original code
  v1_0_parallel/ ... v1_4_tuned/   (v1_4_tuned is the final version)
variants/            the three race-free force-loop variants
benchmarks/          Slurm scripts (common.sh holds the shared setup), reference/ = original output
plotting/            make_figures.py builds every table and figure; style.py is the shared look
results/raw/         raw Slurm logs and perf output, one numbered folder per experiment
results/data/        tables computed from raw/ (0_hotspots.csv ... 5_scaling.csv)
results/figures/     PDF figures in English (en/) and Portuguese (pt/), PNG copies for this README (png/)
```

## Authors

| Name | Number |
| --- | --- |
| Bruna Paço | AE9976 |
| Vítor Mina | PG64044 |
