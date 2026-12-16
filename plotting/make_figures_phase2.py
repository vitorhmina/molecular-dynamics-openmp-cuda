"""Builds the figures of phase 2 (GPU) from the raw Slurm logs in results/raw/.

  fig_p2_threads.pdf  time of the 201 steps for 1 to 32 GPU threads per atom (job 12)
  fig_p2_sizes.pdf    whole program from 2000 to 40000 atoms: predicted and measured (job 13)
  fig_p2_parts.pdf    where the time of the GPU version goes, by number of atoms (job 13)

Same look and folders as make_figures.py (plotting/style.py: one IEEE column wide, Times 7-8 pt,
embedded fonts, vector PDF): results/figures/{en,pt}/, copied to docs/figures/{en,pt}/.
Tables: results/data/12_gpu_threads.csv and 13_sizes_measured.csv.
Usage (from anywhere):  python plotting/make_figures_phase2.py        Needs: pip install matplotlib
"""
import csv
import shutil
import statistics
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import style
from predict_sizes import SIZES, predict
from style import BAR, BASELINE, LABEL_PT, MARKERS, SERIES, dec, plt

ROOT = Path(__file__).resolve().parent.parent
RAW, DATA = ROOT / "results" / "raw", ROOT / "results" / "data"
THREADS_LOG = RAW / "12_cuda_split" / "split.o2349448"
SIZE_LOGS = {"arm": "arm.o2349895", "x86": "x86.o2349896", "gpu80": "gpu.o2349893", "gpu40": "gpu.o2349894"}
INK = "#333333"
COLORS = SERIES[:3] + ["#b0307a"]   # the yellow of SERIES is too close to its orange with 4 series


def read_runs(path):
    """Every timed run of a log as a dict; a run with wrong results stops the script."""
    runs = []
    for line in open(path, encoding="utf8"):
        if line.startswith("version="):
            run = dict(x.split("=", 1) for x in line.split() if "=" in x)
            if run["check"] != "ok":
                raise ValueError(f"wrong result in {path}: {line}")
            runs.append(run)
    return runs


def group(runs, *keys):
    out = {}
    for r in runs:
        out.setdefault(tuple(r.get(k, "") for k in keys), []).append(r)
    return out


def median_s(runs, key="time_ms"):
    return statistics.median(float(r[key]) for r in runs) / 1000


def write_csv(name, header, rows):
    with open(DATA / name, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


threads = group(read_runs(THREADS_LOG), "version", "block", "split")
write_csv("12_gpu_threads.csv", ["version", "threads_per_block", "threads_per_atom", "runs", "steps_median_s",
                                 "steps_min_s", "steps_max_s", "program_median_s"],
          [[*k, len(v), f"{median_s(v, 'steps_ms'):.4f}", f"{min(float(r['steps_ms']) for r in v) / 1000:.4f}",
            f"{max(float(r['steps_ms']) for r in v) / 1000:.4f}", f"{median_s(v):.3f}"] for k, v in threads.items()])

sizes = {m: group(read_runs(RAW / "13_sizes" / f), "version", "split", "atoms") for m, f in SIZE_LOGS.items()}
write_csv("13_sizes_measured.csv", ["machine", "version", "threads_per_atom", "atoms", "runs", "median_s", "min_s", "max_s"],
          [[m, *k, len(v), f"{median_s(v):.3f}", f"{min(int(r['time_ms']) for r in v) / 1000:.3f}",
            f"{max(int(r['time_ms']) for r in v) / 1000:.3f}"] for m, g in sizes.items() for k, v in g.items()])

TEXT = {
    "en": {
        "threads_x": "time of the 201 steps (ms), 5000 atoms", "threads_y": "threads per atom",
        "sizes_x": "number of atoms (log scale)", "sizes_y": "whole program (s, log scale)",
        "arm": "ARM, V1.5", "x86": "x86, V1.5", "x86twice": "x86, pairs twice", "gpu": "GPU (A100)",
        "pred": "predicted", "meas": "measured",
        "parts_x": "time (s), GPU version", "atoms": "atoms",
        "parts": ["start-up", "simulation", "closing", "outside the program"],
    },
    "pt": {
        "threads_x": "tempo dos 201 passos (ms), 5000 átomos", "threads_y": "threads por átomo",
        "sizes_x": "número de átomos (escala logarítmica)", "sizes_y": "programa completo (s, escala log.)",
        "arm": "ARM, V1.5", "x86": "x86, V1.5", "x86twice": "x86, pares 2 vezes", "gpu": "GPU (A100)",
        "pred": "previsto", "meas": "medido",
        "parts_x": "tempo (s), versão GPU", "atoms": "átomos",
        "parts": ["arranque", "simulação", "fecho", "fora do programa"],
    },
}


def fig_threads(t, out):
    """Linear bars from 0; every block has 128 threads, so only the threads per atom change."""
    splits = [1, 2, 4, 8, 16, 32]
    fig, ax = style.figure(1.5)
    for y, s in enumerate(splits):
        ms = 1000 * median_s(threads["v2_2", "128", str(s)], "steps_ms")
        ax.barh(y, ms, height=0.62, color=BAR)
        ax.text(ms + 3, y, dec(f"{ms:.0f} ms" if ms >= 100 else f"{ms:.1f} ms"), va="center", fontsize=LABEL_PT, color=INK)
    ax.set_yticks(range(len(splits)), [str(s) for s in splits])
    ax.invert_yaxis()
    ax.set_ylabel(t["threads_y"])
    style.time_axis(ax, t["threads_x"], log=False, xmax=285)
    style.save(fig, out / "fig_p2_threads.pdf")


# text key, machine log, version, threads per atom, prediction
SIZE_SERIES = [("arm", "arm", "v1_5_tuned_simd", "", "arm48_v1_5"),
               ("x86", "x86", "v1_5_tuned_simd", "", "x86_128_v1_5"),
               ("x86twice", "x86", "vectorized", "", "x86_128_vectorized"),
               ("gpu", "gpu80", "v2_2", "32", None)]


def fig_sizes(t, out):
    """Markers are medians; lines were predicted from the 5000-atom times only. The GPU has a band
    because its fixed time had two values, on two nodes. Straight lines = powers of the atoms."""
    fig, ax = style.figure(2.6)
    fine = [2000 * 20 ** (i / 60) for i in range(61)]
    for i, (name, machine, version, split, model) in enumerate(SIZE_SERIES):
        c = COLORS[i]
        if model:
            ax.plot(fine, [predict(model, n) for n in fine], color=c, linewidth=1)
        else:
            ax.fill_between(fine, [predict("gpu_v2_2_fast_node", n) for n in fine],
                            [predict("gpu_v2_2_slow_node", n) for n in fine], color=c, alpha=0.35, linewidth=0)
        y = [median_s(sizes[machine][version, split, str(n)]) for n in SIZES]
        ax.plot(SIZES, y, linestyle="none", marker=MARKERS[i], markersize=4.5, color=c,
                markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        ax.text(43500, y[-1], t[name], va="center", fontsize=LABEL_PT, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1800, 41500)
    ax.set_ylim(0.04, 40)
    ticks = [2000, 5000, 10000, 20000, 40000]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10]))
    ax.xaxis.set_minor_locator(NullLocator())
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: dec(f"{v:g}")))
    ax.set_xlabel(t["sizes_x"])
    ax.set_ylabel(t["sizes_y"])
    style.grid(ax, "both")
    ax.legend(handles=[Line2D([], [], color=BASELINE, linewidth=1, label=t["pred"]),
                       Line2D([], [], color=BASELINE, linestyle="none", marker="o", markersize=4.5, label=t["meas"])],
              loc="upper left", frameon=False)
    style.save(fig, out / "fig_p2_sizes.pdf")


def fig_parts(t, out):
    """One bar per size: the run with the median total time, so that the parts add up to it."""
    shown = [5000, 10000, 20000, 40000]
    colors = ["#7A7A7A", BAR, "#A8A8A8", "#CFCFCF"]   # only the simulation is useful work
    fig, ax = style.figure(1.55)
    for y, n in enumerate(shown):
        runs = sorted(sizes["gpu80"]["v2_2", "32", str(n)], key=lambda r: int(r["time_ms"]))
        r = {k: float(v) / 1000 for k, v in runs[len(runs) // 2].items() if k.endswith("_ms")}
        parts = [r["startup_ms"], r["setup_ms"] + r["first_ms"] + r["steps_ms"], r["close_ms"]]
        parts.append(r["time_ms"] - sum(parts))
        left = 0
        for p, c, label in zip(parts, colors, t["parts"]):
            ax.barh(y, p, left=left, height=0.62, color=c, edgecolor="white", linewidth=0.8,
                    label=label if y == 0 else None)
            left += p
        ax.text(left + 0.03, y, style.seconds(left), va="center", fontsize=LABEL_PT, color=INK)
    ax.set_yticks(range(len(shown)), [str(n) for n in shown])
    ax.invert_yaxis()
    ax.set_ylabel(t["atoms"])
    style.time_axis(ax, t["parts_x"], log=False, xmax=2.8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: dec(f"{v:g}")))
    fig.legend(loc="outside upper center", ncols=4, frameon=False, handlelength=1, columnspacing=1, handletextpad=0.4)
    style.save(fig, out / "fig_p2_parts.pdf")


if __name__ == "__main__":
    for lang, t in TEXT.items():
        style.DECIMAL_COMMA = lang == "pt"
        out = ROOT / "results" / "figures" / lang
        for draw in (fig_threads, fig_sizes, fig_parts):
            draw(t, out)
        for f in sorted(out.glob("fig_p2_*.pdf")):
            shutil.copyfile(f, ROOT / "docs" / "figures" / lang / f.name)
    print("figures written")
