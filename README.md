# Molecular Dynamics with OpenMP and CUDA on Deucalion

A Lennard-Jones molecular dynamics simulation of 5000 argon atoms, made faster in two phases on the [Deucalion](https://www.macc.fccn.pt/) supercomputer, with the same results as the original:

- **Phase 1, OpenMP on one 48-core node of the ARM partition (A64FX):** 326 s → **0.51 s**, 638× faster.
- **Phase 2, CUDA on the GPU partition (NVIDIA A100 40 GB):** the 200 steps take 30 ms, and the GPU computes **5.3× more pairs per second** than the best CPU (a 128-core node of the x86 partition, two AMD EPYC 7742). But starting and closing the GPU costs about 0.6 s, so the GPU only wins from about 15,000 atoms or 1200 steps; with 40,000 atoms it is 3.1× faster than that CPU.

**Techniques:** OpenMP (reductions, loop scheduling, thread pinning, `omp simd`), ARM SVE vectorisation, CUDA (threads per atom, shared memory, atomic additions), profiling with `perf`, `nsys` and `ncu`, performance models made before measuring, strong scaling, Slurm jobs on a supercomputer.

A course project for Parallel Computing (MSc in Informatics Engineering, University of Minho, 2026/27). The reports and slides:

- **Final report:** [English](docs/report_final/report_final_en.pdf) · [Portuguese](docs/report_final/report_final_pt.pdf)
- **Phase 1 report:** [English](docs/report/report_en.pdf) · [Portuguese](docs/report/report_pt.pdf)
- **Defence slides (Portuguese):** [PDF](docs/slides/slides.pdf) · [PowerPoint](docs/slides/slides.pptx)

## The simulation

5000 argon atoms in a closed box at 100 K, for 200 time steps of 5 fs. Every two atoms repel when very close and weakly attract further apart. No pair is skipped, so each step goes through all 12.5 million pairs, and doubling the atoms quadruples the work.

The positions, velocities and accelerations (120 KB each) fit in cache, and each pair needs about 30 operations and one division. The program is limited by computation, not memory, so the way to speed it up is fewer operations per pair, more cores, and several pairs per instruction.

## Where the time goes

`perf` on the original code shows two loops over every pair of atoms taking 99.95 % of the time: the energy (`Potential`, 66.5 %, every pair twice with `pow` and `sqrt`) and the forces (`computeAccelerations`, 33.4 %). Each step needs the positions from the previous one, so the threads split the pairs within each step.

# Phase 1: OpenMP on ARM

## Splitting the work without losing updates

Each pair adds its force to *both* atoms (Newton's third law), so if the original loop is split across threads, two threads can update the same atom at once and lose an update. We built three race-free versions on the optimised force loop and measured how much each gains from 12 to 48 threads (ideally 4×):

| Variant | How | 12 threads | 24 threads | 48 threads | Gain 12 → 48 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1. private copies | each thread adds into its own copy; copies summed once per step | 1.60 s | 0.85 s | **0.51 s** | 3.13× |
| 2. atomic updates | one shared array, every update atomic | 18.03 s | 10.21 s | 5.94 s | 3.03× |
| 3. no third law | each thread computes the full force of its own atoms | 1.93 s | 0.99 s | 0.53 s | **3.61×** |

Variant 1 is the fastest at every thread count, with variant 3 close behind: it computes every pair twice but never writes to another thread's atoms, and it has no copies to add. Atomic updates force the pairs to be computed one at a time, more than 11× slower. Variant 1 became the base of every later version.

## From 7.2 s to 0.51 s

Each version fixes what measuring the previous one showed:

| Version | What the measurement showed | Change | Time (48 threads) | Speedup |
| --- | --- | --- | ---: | ---: |
| original | | sequential code | 325.9 s | 1× |
| V1.0 | | variant 1 + parallel `Potential` | 7.15 s | 46× |
| V1.1 | `Potential` does every pair twice, with `pow` | each pair once, no `pow`/`sqrt` | 3.14 s | 104× |
| V1.2 | the force loop has the same slow operations | multiplications and one division | 2.13 s | 153× |
| V1.3 | both loops read the same positions | energy computed in the force loop | 1.89 s | 172× |
| V1.4 | the first atoms have the most pairs, so `static` gives the first thread almost twice the work | `schedule(dynamic,16)`, threads pinned to cores | 1.82 s | 179× |
| V1.5 | no vector instructions, 39 instructions per pair | `omp simd` | 1.16 s | 282× |
| | GCC used 128-bit vectors (2 pairs) | `-msve-vector-bits=512` (8 pairs) | 0.71 s | 456× |
| | the division now dominates | `-mlow-precision-div` (same digits) | **0.51 s** | **638×** |

![Speedup of each version at 48 threads](results/figures/png/fig_v2_versions.png)

## Performance analysis

![perf stat per pair and perf record at 48 threads](results/figures/png/fig_v2_perf.png)

**Work per pair.** The gains come from doing less work per pair: V1.4 removed the slow, repeated operations (86 → 39 instructions per pair), and V1.5 handles 8 pairs per instruction (7.7). The time drops less than the instruction count, because each vector instruction takes more cycles to complete.

![Strong scaling on ARM and x86](results/figures/png/fig_v2_scaling.png)

**Strong scaling** (the same problem with more and more threads). V1.5 is faster at every thread count, but the gap shrinks: 4.5× at one thread, 3.5× at 48, and the efficiency drops from 94 % (V1.4) to 74 % (V1.5). `perf record` shows where the time goes: 6.8 % waiting for the lock that adds the private copies one at a time, and 11.8 % waiting at the end of the loop.

**Model.** We modelled V1.5's time with *p* threads as T(p) = 18.03/p + 0.090 + 0.0007p seconds: the work split across the threads plus a part that does not shrink. Fitted only on 1 to 24 threads, it predicts 0.50 s at 48; we measured 0.51 s. A quarter of that time does not shrink with more threads, which caps the speedup at 35×.

**Beyond 48 threads.** On ARM, extra threads take turns on the 48 cores and slow the step down (1.00 s with 96). On a 128-core x86 node V1.5 reaches 0.32 s but levels off: each extra thread is one more copy to add every step.

# Phase 2: CUDA on the GPU

We started from V1.5's computation (no `pow` or `sqrt`, one division per pair, the energy computed with the forces). The GPU (an A100) can run 221,184 threads at once, but each is much slower than a CPU core, so it only pays off with work for tens of thousands of threads.

| Version | Change | Steps (5000 atoms) | Whole program |
| --- | --- | ---: | ---: |
| V2.0 | forces and energy on the GPU, one thread per atom, each pair twice | 269 ms | 0.85 s |
| V2.1 | the whole step on the GPU, atoms stay there | 249 ms | 0.83 s |
| V2.2 | the partners of each atom split across 32 threads | 38 ms | 0.68 s |
| V2.3 | each pair once, groups of 32 atoms that meet once | 30 ms | **0.63 s** |

## More threads per atom (V2.2)

With one thread per atom there are only 5000 threads, 2 % of what the GPU accepts: `ncu` shows one active warp per scheduler, almost always waiting, and the compute units 10 % busy. Splitting each atom's partners across 32 threads takes the steps from 254 to 38 ms, with the compute units 74 % busy. The GPU's memory is barely used (0.04 %), as expected for a computation-bound program.

![V2.2: steps time by threads per atom](results/figures/png/fig_p2_threads.png)

## Each pair once (V2.3)

Computing each pair once and adding the force to both atoms brings back the race of phase 1. V2.3 splits the atoms into groups of 32 and makes every two groups meet once. Inside a meeting, the 32 atoms of one group go through the 32 of the other in an order where no atom is updated by two computations at once, so the forces are added without collisions in the block's fast shared memory. Only at the end of the meeting do they go to the accelerations, with one atomic addition per atom: 32× fewer than one per pair.

![Meetings between groups of 32 atoms](results/figures/png/fig_p2_groups.png)

We predicted 0.6 of V2.2's time and measured 0.62 with 40,000 atoms. `ncu` shows where the gain comes from: 23 % fewer instructions per pair (66 against 86), and fewer registers per thread (45 against 58), so more warps fit and the GPU issues more instructions per cycle (0.49 against 0.39). Together, 0.77 × 0.39/0.49 = 0.61. With 5000 atoms V2.3 uses only 65 % of the compute capacity, so the gain is smaller.

## When the GPU pays off

With 5000 atoms the steps are only 5 % of V2.3's run: most of the time is starting the GPU (0.41 s, mainly the first memory request) and closing it (0.16 s), against about 0.03 s of fixed time on the CPU. So for the assignment's 5000 atoms and 200 steps the GPU cannot win.

![Parts of V2.3's time by number of atoms](results/figures/png/fig_p2_parts.png)

Before measuring, we predicted each version's time from the 5000-atom runs alone: the pairs grow with the square of the atoms, and the GPU adds a fixed part. The GPU overtakes the best CPU (V3, each pair twice, on the 128-core x86 node) between 14,000 and 20,000 atoms (the V2.2 model gives 15,500), or after about 1200 steps (predicted: about 1000).

![Whole program by number of atoms, with predictions](results/figures/png/fig_p2_sizes.png)

| Version | Machine | 5000 atoms | 40,000 atoms | Billion pairs/s |
| --- | --- | ---: | ---: | ---: |
| original | ARM, 1 thread | 326 s | – | – |
| V1.5 | ARM, 48 threads | 0.51 s | 25.9 s | 6.2 |
| V1.5 | x86, 128 threads | 0.33 s | 8.58 s | 18.7 |
| V3 | x86, 128 threads | **0.15 s** | 6.10 s | 26.4 |
| V2.2 | GPU | 0.68 s | 2.79 s | 86.8 |
| V2.3 | GPU | 0.63 s | **1.94 s** | **140** |

## Run it on your own machine

The final CPU version is plain C++ and OpenMP, so it also runs on an ordinary desktop or laptop. On Linux, or WSL on Windows, with `g++`, from the top of the repository:

```bash
make check                # V1.5 built for your CPU, 5000 atoms: compares its averages with the original's
make speedup              # the original (1 thread) against V1.5 (all threads), 2000 atoms, same averages checked
make speedup ATOMS=5000   # the full problem of the reports
```

Both stop with an error if the averages differ from the original's in any printed digit, the same check every one of the 796 benchmark runs on Deucalion passed. For example, on a laptop with a 6-core AMD Ryzen 5 5500U, the original takes 34 s and V1.5 2.0 s with 5000 atoms (17×, median of 3 runs; times vary from run to run).

## Repository

```text
versions/            one folder per version, each with Makefile, inputdata.txt and src/MD.cpp (MD.cu on the GPU)
  v0_sequential/       original code
  v1_0_parallel/ ... v1_4_tuned/
  v1_5_tuned_simd/     final CPU version
  v2_0_cuda/ ... v2_2_cuda_split/
  v2_3_cuda_pairs_once/  final GPU version (src/MD.cu, Makefile, run.sh)
  explored/            other versions tried, not in the report (logs in results/raw/explore/)
variants/            the three race-free force-loop variants
Makefile             make check and make speedup for any Linux machine (runs benchmarks/local.sh)
benchmarks/          the Slurm jobs behind every measurement, numbered in order; local.sh; reference/ = original output
plotting/            the predictions (predict_*.py) and the scripts that build every table and figure from the logs
docs/                report/ = the phase 1 report, report_final/ = the final report (each _pt and _en), slides/ = the defence slides (Portuguese)
results/raw/         raw Slurm logs and perf output, one folder per experiment
results/data/        tables computed from raw/
results/figures/     PDF figures in English (en/) and Portuguese (pt/), PNG copies for this README (png/)
```
