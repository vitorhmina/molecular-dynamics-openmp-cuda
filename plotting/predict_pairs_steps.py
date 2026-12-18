"""Predictions for two GPU tests, made before running them, from earlier measurements only.

1) benchmarks/16_pairs_once.sh: each pair once (V2.3) instead of twice (V2.2), 201 steps.
     V2.2          measured: 38.1 ms at 5000 atoms (job 2349448); 1.9 s at 40000 (job 2349893)
     shared sums   half of the pairs, but each one also updates the second atom: assumed 20 %
                   more work per pair, so 0.5 * 1.2 = 0.6 of the time of V2.2
     atomic adds   3 per pair. Assumes that each of the 80 parts of the GPU's level 2 cache
                   does one per clock cycle (1.41 GHz), and that this is the limit
2) benchmarks/17_steps_*.sh: 5000 atoms, 200 to 5000 steps.
     time = fixed + step * (steps + 1).  The fixed part of the CPU versions is taken as zero.
3) benchmarks/19_sizes_v2_3.sh: V2.3 and V2.2 from 2000 to 40000 atoms, both built with -arch=sm_80.
     Starts from V2.2 (32 threads per atom) in the earlier 40 GB size test (job 2349894), medians:
       V2.3 steps = 0.6 * V2.2 steps, the same assumption as in 1)
       -arch=sm_80 makes the first force computation take 0.3 ms instead of the measured time
       (seen in job 2356394); everything else stays the same.

Writes results/data/16_pairs_once_predicted.csv, 17_steps_predicted.csv and
19_sizes_v2_3_predicted.csv.
Run:  python plotting/predict_pairs_steps.py
"""
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results/data"
SIZES_40 = ROOT / "results/raw/13_sizes/gpu.o2349894"     # earlier size test, A100 40 GB
FIRST_SM_80 = 0.0003                                     # seconds, first forces with -arch=sm_80
RUN_STEPS = 201                                          # 200 + 1, as in the original program

V2_2_STEPS = {5000: 0.0381, 40000: 1.9}                  # seconds, 201 steps
WORK_PER_PAIR = 1.2
ATOMICS_PER_SECOND = 80 * 1.41e9

STEPS = [200, 500, 1000, 2000, 5000]
TIME_200 = {                                             # seconds: (fixed, 201 steps)
    "gpu80_v2_2": (0.541 - 0.0381, 0.0381),              # results/data/13_sizes_measured.csv
    "gpu40_v2_2": (0.621 - 0.0381, 0.0381),
    "x86_128_vectorized": (0.0, 0.153),
    "x86_128_v1_5": (0.0, 0.326),
    "arm48_parallel_merge": (0.0, 0.381),
    "arm48_v1_5": (0.0, 0.509),
}


def steps_time(model, steps):
    fixed, run = TIME_200[model]
    return fixed + run / RUN_STEPS * (steps + 1)


def steps_crossover(cpu, gpu):
    """Number of steps from which the GPU is faster."""
    (fc, rc), (fg, rg) = TIME_200[cpu], TIME_200[gpu]
    return (fg - fc) / (rc - rg) * RUN_STEPS - 1


def pairs_once(atoms):
    """Seconds of the 201 steps: V2.2, V2.3 with shared sums, V2.3 with an atomic add per pair."""
    twice = V2_2_STEPS[atoms]
    atomics = 3 * atoms * (atoms - 1) / 2 * RUN_STEPS / ATOMICS_PER_SECOND
    return twice, 0.5 * WORK_PER_PAIR * twice, max(atomics, 0.5 * twice)


def sizes_v2_3():
    """Per size: measured V2.2 (whole, steps) and predicted V2.2 and V2.3 whole program, seconds."""
    runs = defaultdict(list)
    for line in open(SIZES_40):
        if line.startswith("version=v2_2 split=32 "):
            f = dict(x.split("=", 1) for x in line.split())
            runs[int(f["atoms"])].append((float(f["time_ms"]), float(f["steps_ms"]), float(f["first_ms"])))
    rows = []
    for n in sorted(runs):
        whole, steps, first = (statistics.median(c) / 1000 for c in zip(*runs[n]))
        v2_2 = whole - first + FIRST_SM_80
        v2_3 = v2_2 - (1 - 0.5 * WORK_PER_PAIR) * steps
        rows.append([n, whole, steps, v2_2, 0.5 * WORK_PER_PAIR * steps, v2_3])
    return rows


def write(name, header, rows):
    with open(DATA / name, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(name, *[header] + rows, sep="\n  ")


if __name__ == "__main__":
    write("16_pairs_once_predicted.csv", ["atoms", "v2_2_s", "v2_3_shared_s", "v2_3_atomic_s"],
          [[n] + [f"{t:.4f}" for t in pairs_once(n)] for n in V2_2_STEPS])
    write("17_steps_predicted.csv", ["steps"] + list(TIME_200),
          [[s] + [f"{steps_time(m, s):.3f}" for m in TIME_200] for s in STEPS])
    write("19_sizes_v2_3_predicted.csv",
          ["atoms", "v2_2_measured_s", "v2_2_steps_measured_s", "v2_2_sm_80_s", "v2_3_steps_s", "v2_3_s"],
          [[r[0]] + [f"{t:.4f}" for t in r[1:]] for r in sizes_v2_3()])
    for g in ("gpu80_v2_2", "gpu40_v2_2"):
        for c in list(TIME_200)[2:]:
            print(f"{g} overtakes {c} from {steps_crossover(c, g):.0f} steps")
