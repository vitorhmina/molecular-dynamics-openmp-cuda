"""Predicted total time of each version for 2000 to 40000 atoms (200-step argon run).

Uses ONLY measurements made with 5000 atoms, so that the size test (benchmarks/13_sizes_*.sh)
is a real check of the model. With x = atoms / 5000:

    time = pairs * x^2 + atoms * x + fixed

pairs  force computation: the number of pairs grows with the square of the atoms.
         CPU: one-thread time / threads.   GPU: measured time of the steps.
atoms  CPU only: the rest of the measured time (loops over the atoms, adding up the
         private copies, starting threads). Assumed to grow with the atoms.
fixed  GPU only: start-up, first forces, closing. Does not depend on the atoms, but changed
         from node to node. The first two GPU cases are the 80 GB nodes the prediction was
         first made with; the third is the 40 GB node every later GPU test ran on.

Writes results/data/13_sizes_predicted.csv.   Run:  python plotting/predict_sizes.py
"""
import csv
from pathlib import Path

SIZES = [2000, 3500, 5000, 7000, 10000, 14000, 20000, 28000, 40000]


def cpu(t1, threads, total):
    pairs = t1 / threads
    return pairs, total - pairs, 0.0


# seconds, medians at 5000 atoms: (pairs, atoms, fixed)
MODELS = {
    "arm48_v1_5": cpu(18.056, 48, 0.511),            # results/data/6_final_scaling.csv
    "arm48_parallel_merge": cpu(13.901, 48, 0.377),  # results/data/6_final_scaling.csv (v1_7)
    "x86_128_v1_5": cpu(12.608, 128, 0.320),         # results/data/7_x86_scaling.csv
    "x86_128_vectorized": cpu(9.136, 128, 0.1585),   # results/raw/explore/x86.o2265632, 2 runs
    "gpu_v2_2_fast_node": (0.0381, 0.0, 0.463 - 0.0381),  # job 2349448, whole program 0.463 s
    "gpu_v2_2_slow_node": (0.0381, 0.0, 0.877 - 0.2488),  # fixed part of V2.1 in job 2346753
    # A100 40 GB, the GPU type of every later test: V2.2 with 32 threads per atom in job 2349894
    # (results/raw/13_sizes/gpu.o2349894), medians of the steps and of the whole program minus steps
    "gpu_v2_2_40gb": (0.038864, 0.0, 0.581537),
}


def predict(model, n):
    pairs, atoms, fixed = MODELS[model]
    x = n / 5000
    return pairs * x * x + atoms * x + fixed


def crossover(cpu_model, gpu_model):
    """Smallest number of atoms, in steps of 10, from which the GPU is faster."""
    for n in range(500, 200001, 10):
        if predict(gpu_model, n) < predict(cpu_model, n):
            return n
    return None


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "results/data/13_sizes_predicted.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["atoms"] + list(MODELS))
        print("atoms".rjust(6), *MODELS)
        for n in SIZES:
            row = [f"{predict(m, n):.3f}" for m in MODELS]
            w.writerow([n] + row)
            print(f"{n:6d}", *(v.rjust(len(m)) for v, m in zip(row, MODELS)))
    for g in ("gpu_v2_2_fast_node", "gpu_v2_2_slow_node", "gpu_v2_2_40gb"):
        for c in list(MODELS)[:4]:
            print(f"{g} overtakes {c} from {crossover(c, g)} atoms")
