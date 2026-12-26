"""Builds the figures of phase 2 (GPU) from the raw Slurm logs in results/raw/.

  fig_p2_threads.pdf  time of the 201 steps for 1 to 32 GPU threads per atom, V2.2 (job 12)
  fig_p2_sizes.pdf    whole program from 2000 to 40000 atoms: predicted and measured (jobs 13, 19)
  fig_p2_parts.pdf    where the time of the GPU version (V2.3) goes, by number of atoms (job 19)
  fig_p2_pairs.pdf    each pair once instead of twice on the GPU, relative to V2.2 (job 16)
  fig_p2_steps.pdf    whole program from 200 to 5000 steps, 5000 atoms (job 17)
  fig_p2_cpu.pdf      strong scaling of the fastest CPU version on x86 (job 18)
  fig_p2_groups.pdf   diagram, no data: which groups of 32 atoms meet in V2.2 and in V2.3
Every GPU result is from an A100 40 GB (dev-a100-40), so that all of them are comparable.

Same look and folders as make_figures.py (plotting/style.py: one IEEE column wide, Times 7-8 pt,
embedded fonts, vector PDF): results/figures/{en,pt}/, copied to docs/figures/{en,pt}/.
Tables: results/data/12_gpu_threads.csv, 13_sizes_measured.csv, 16_pairs_once_measured.csv,
17_steps_measured.csv, 18_x86_scaling.csv and 19_sizes_v2_3_measured.csv.
Usage (from anywhere):  python plotting/make_figures_phase2.py        Needs: pip install matplotlib
"""
import csv
import shutil
import statistics
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import style
from predict_sizes import MODELS, SIZES, predict
from style import BAR, BASELINE, LABEL_PT, MARKERS, SERIES, dec, plt

ROOT = Path(__file__).resolve().parent.parent
RAW, DATA = ROOT / "results" / "raw", ROOT / "results" / "data"
THREADS_LOG = RAW / "12_cuda_split" / "split.o2357014"
SIZE_LOGS = {"arm": "arm.o2349895", "x86": "x86.o2349896", "gpu80": "gpu.o2349893", "gpu40": "gpu.o2349894"}
PAIRS_LOG = RAW / "16_pairs_once" / "pairs.o2356394"
STEPS_LOGS = {"x86": "x86.o2352462", "arm": "arm.o2352463", "gpu40": "gpu.o2356396"}
SCALING_LOG = RAW / "18_x86_scaling" / "scaling.o2352464"
V2_3_LOG = RAW / "19_sizes_v2_3" / "gpu.o2358760"
WORK_PER_PAIR = 0.6          # V2.3 steps / V2.2 steps assumed in plotting/predict_pairs_steps.py
INK = "#333333"
style.PNG_DIR = ROOT / "results" / "figures" / "png"   # PNG copies of the English figures, for the README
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

pairs = group(read_runs(PAIRS_LOG), "version", "arch", "shares", "shared", "atoms")
write_csv("16_pairs_once_measured.csv", ["version", "arch", "warps_per_group", "shared_sums", "atoms", "runs",
                                         "steps_median_s", "steps_min_s", "steps_max_s"],
          [[*k, len(v), f"{median_s(v, 'steps_ms'):.4f}", f"{min(float(r['steps_ms']) for r in v) / 1000:.4f}",
            f"{max(float(r['steps_ms']) for r in v) / 1000:.4f}"] for k, v in pairs.items()])

steps = {m: group(read_runs(RAW / "17_steps" / f), "version", "steps") for m, f in STEPS_LOGS.items()}
write_csv("17_steps_measured.csv", ["machine", "version", "steps", "runs", "median_s", "min_s", "max_s"],
          [[m, *k, len(v), f"{median_s(v):.3f}", f"{min(int(r['time_ms']) for r in v) / 1000:.3f}",
            f"{max(int(r['time_ms']) for r in v) / 1000:.3f}"] for m, g in steps.items() for k, v in g.items()])
with open(DATA / "17_steps_predicted.csv") as f:
    steps_pred = {int(r["steps"]): r for r in csv.DictReader(f)}

scaling = group(read_runs(SCALING_LOG), "atoms", "threads")
write_csv("18_x86_scaling.csv", ["atoms", "threads", "runs", "median_s", "min_s", "max_s"],
          [[*k, len(v), f"{median_s(v):.3f}", f"{min(int(r['time_ms']) for r in v) / 1000:.3f}",
            f"{max(int(r['time_ms']) for r in v) / 1000:.3f}"] for k, v in scaling.items()])

v2_3 = group(read_runs(V2_3_LOG), "version", "atoms")
write_csv("19_sizes_v2_3_measured.csv", ["version", "atoms", "runs", "median_s", "min_s", "max_s", "steps_median_s"],
          [[*k, len(v), f"{median_s(v):.3f}", f"{min(int(r['time_ms']) for r in v) / 1000:.3f}",
            f"{max(int(r['time_ms']) for r in v) / 1000:.3f}", f"{median_s(v, 'steps_ms'):.4f}"]
           for k, v in v2_3.items()])

TEXT = {
    "en": {
        "threads_x": "time of the 201 steps (ms), 5000 atoms", "threads_y": "threads per atom",
        "sizes_x": "number of atoms (log scale)", "sizes_y": "whole program (s, log scale)",
        "arm": "ARM, V1.5", "x86": "x86, V1.5", "x86twice": "x86, V3", "gpu": "GPU, V2.3",
        "pred": "predicted", "meas": "measured",
        "parts_x": "time (s), GPU version V2.3", "atoms": "atoms",
        "parts": ["start-up", "simulation", "closing", "outside the program"],
        "pairs_x": "number of atoms (log scale)", "pairs_y": "time of the steps relative\nto V2.2 (log scale)",
        "twice": "each pair twice (V2.2)", "shared": "once, sums in shared memory (V2.3)",
        "atomic": "once, one atomic add per pair",
        "steps_x": "number of steps, 5000 atoms", "steps_y": "whole program (s)",
        "gpu22": "GPU, V2.2", "gpu23": "GPU, V2.3",
        "cpu_x": "threads (log scale)", "cpu_y": "whole program (s, log scale)",
        "ideal": "ideal", "n5000": "5000 atoms", "n20000": "20000 atoms",
        "g_rows": "group computing", "g_cols": "partner group",
        "g_a": "(a) V2.2: every pair twice", "g_b": "(b) V2.3: every pair once",
        "g_done": "pairs computed", "g_own": "inside the group (twice)",
    },
    "pt": {
        "threads_x": "tempo dos 201 passos (ms), 5000 átomos", "threads_y": "threads por átomo",
        "sizes_x": "número de átomos (escala logarítmica)", "sizes_y": "programa completo (s, escala log.)",
        "arm": "ARM, V1.5", "x86": "x86, V1.5", "x86twice": "x86, V3", "gpu": "GPU, V2.3",
        "pred": "previsto", "meas": "medido",
        "parts_x": "tempo (s), versão GPU V2.3", "atoms": "átomos",
        "parts": ["arranque", "simulação", "fecho", "fora do programa"],
        "pairs_x": "número de átomos (escala logarítmica)", "pairs_y": "tempo dos passos em relação\nà V2.2 (escala log.)",
        "twice": "cada par 2 vezes (V2.2)", "shared": "1 vez, somas em shared memory (V2.3)",
        "atomic": "1 vez, uma soma atómica por par",
        "steps_x": "número de passos, 5000 átomos", "steps_y": "programa completo (s)",
        "gpu22": "GPU, V2.2", "gpu23": "GPU, V2.3",
        "cpu_x": "threads (escala logarítmica)", "cpu_y": "programa completo (s, escala log.)",
        "ideal": "ideal", "n5000": "5000 átomos", "n20000": "20000 átomos",
        "g_rows": "grupo que calcula", "g_cols": "grupo parceiro",
        "g_a": "(a) V2.2: cada par 2 vezes", "g_b": "(b) V2.3: cada par 1 vez",
        "g_done": "pares calculados", "g_own": "dentro do grupo (2 vezes)",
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
               ("gpu", None, "v2_3", "", None)]


def fig_sizes(t, out):
    """Markers are medians; lines were predicted from the 5000-atom times only. The GPU line is
    V2.2 at 5000 atoms on the A100 40 GB (job 2349894, the GPU type V2.3 ran on): its fixed time
    (whole program minus steps) plus its steps times 0.6, the assumption made for V2.3 before
    measuring it. Straight lines = powers of the atoms."""
    fig, ax = style.figure(2.6)
    fine = [2000 * 20 ** (i / 60) for i in range(61)]
    for i, (name, machine, version, split, model) in enumerate(SIZE_SERIES):
        c = COLORS[i]
        if model:
            ax.plot(fine, [predict(model, n) for n in fine], color=c, linewidth=1)
        else:
            runs = sizes["gpu40"]["v2_2", "32", "5000"]
            fixed = statistics.median(int(r["time_ms"]) - float(r["steps_ms"]) for r in runs) / 1000
            steps = median_s(runs, "steps_ms")
            ax.plot(fine, [WORK_PER_PAIR * steps * (n / 5000) ** 2 + fixed for n in fine], color=c, linewidth=1)
        if machine:
            y = [median_s(sizes[machine][version, split, str(n)]) for n in SIZES]
        else:
            y = [median_s(v2_3[version, str(n)]) for n in SIZES]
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
        runs = sorted(v2_3["v2_3", str(n)], key=lambda r: int(r["time_ms"]))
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
    style.time_axis(ax, t["parts_x"], log=False, xmax=2.3)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: dec(f"{v:g}")))
    fig.legend(loc="outside upper center", ncols=4, frameon=False, handlelength=1, columnspacing=1, handletextpad=0.4)
    style.save(fig, out / "fig_p2_parts.pdf")


def fig_pairs(t, out):
    """Steps time of each way of computing the pairs divided by V2.2's in the same job (both built
    with -arch=sm_80). Filled markers measured, hollow ones predicted before the run."""
    shown = [5000, 10000, 20000, 40000]
    with open(DATA / "16_pairs_once_predicted.csv") as f:
        pred = {int(r["atoms"]): r for r in csv.DictReader(f)}
    base = {n: median_s(pairs["v2_2", "sm_80", "", "", str(n)], "steps_ms") for n in shown}
    fig, ax = style.figure(1.9)
    ax.axhline(1, color=BASELINE, linewidth=1)
    ax.text(4400, 1.07, t["twice"], va="bottom", fontsize=LABEL_PT, color=INK)
    # V2.3 has the colour and marker of fig_sizes; the atomic variant the next free pair
    for c, m, shared, key, col in [(COLORS[3], MARKERS[3], "1", "shared", "v2_3_shared_s"),
                                   (COLORS[1], MARKERS[1], "0", "atomic", "v2_3_atomic_s")]:
        y = [median_s(pairs["v2_3", "sm_80", "32", shared, str(n)], "steps_ms") / base[n] for n in shown]
        ax.plot(shown, y, color=c, linewidth=1, marker=m, markersize=4.5,
                markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        p = [float(pred[n][col]) / float(pred[n]["v2_2_s"]) for n in pred]
        ax.plot(list(pred), p, linestyle="none", marker=m, markersize=4.5, markerfacecolor="none",
                markeredgecolor=c, markeredgewidth=0.8, zorder=3)
        ax.text(4400, 8.6 if key == "atomic" else 0.53, t[key], ha="left",
                va="bottom" if key == "atomic" else "top", fontsize=LABEL_PT, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(4200, 48000)
    ax.set_ylim(0.33, 14)
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_locator(FixedLocator(shown))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: dec(f"{v:g}")))
    ax.set_xlabel(t["pairs_x"])
    ax.set_ylabel(t["pairs_y"])
    style.grid(ax, "y")
    ax.legend(handles=[Line2D([], [], color=BASELINE, linestyle="none", marker="o", markersize=4.5,
                              markerfacecolor="none", label=t["pred"]),
                       Line2D([], [], color=BASELINE, linestyle="none", marker="o", markersize=4.5, label=t["meas"])],
              loc="upper right", frameon=False)
    style.save(fig, out / "fig_p2_pairs.pdf")


# text key, machine log, version, prediction column (None: not predicted), colour, marker.
# Same colour and marker as in fig_sizes and fig_pairs; V2.2 is grey, as its line in fig_pairs.
STEPS_SERIES = [("x86twice", "x86", "vectorized", "x86_128_vectorized", COLORS[2], MARKERS[2]),
                ("gpu22", "gpu40", "v2_2_cuda_split", "gpu40_v2_2", "#7A7A7A", "s"),
                ("gpu23", "gpu40", "v2_3_cuda_pairs_once", None, COLORS[3], MARKERS[3])]


def fig_steps(t, out):
    """Linear axes from 0: time = fixed part + time per step * steps, so every series is a line."""
    shown = [200, 500, 1000, 2000, 5000]
    fig, ax = style.figure(2.2)
    for key, machine, version, model, c, m in STEPS_SERIES:
        if model:
            ax.plot(shown, [float(steps_pred[s][model]) for s in shown], color=c, linewidth=1)
        y = [median_s(steps[machine][version, str(s)]) for s in shown]
        ax.plot(shown, y, linestyle="none", marker=m, markersize=4.5, color=c,
                markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        ax.text(5150, y[-1] + (0.08 if key == "gpu22" else -0.08 if key == "gpu23" else 0), t[key],
                va="center", fontsize=LABEL_PT, color=INK)
    ax.set_xlim(0, 5000)
    ax.set_ylim(0, 3.3)
    ax.xaxis.set_major_locator(FixedLocator([0, 1000, 2000, 3000, 4000, 5000]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: dec(f"{v:g}")))
    ax.set_xlabel(t["steps_x"])
    ax.set_ylabel(t["steps_y"])
    style.grid(ax, "both")
    ax.legend(handles=[Line2D([], [], color=BASELINE, linewidth=1, label=t["pred"]),
                       Line2D([], [], color=BASELINE, linestyle="none", marker="o", markersize=4.5, label=t["meas"])],
              loc="lower right", frameon=False)
    style.save(fig, out / "fig_p2_steps.pdf")


def fig_cpu(t, out):
    """Log-log: ideal scaling is a line of slope -1 from the fewest threads measured."""
    fig, ax = style.figure(2.0)
    for i, (n, key) in enumerate([("5000", "n5000"), ("20000", "n20000")]):
        c = COLORS[i]
        th = sorted(int(k[1]) for k in scaling if k[0] == n)
        y = [median_s(scaling[n, str(p)]) for p in th]
        ax.plot(th, [y[0] * th[0] / p for p in th], color=c, linewidth=0.8, linestyle="--")
        ax.plot(th, y, color=c, linewidth=1, marker=MARKERS[i], markersize=4.5,
                markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        ax.text(th[0] * 1.15, y[0], t[key], va="bottom", fontsize=LABEL_PT, color=INK)
        ax.text(th[-1] * 1.12, y[-1], dec(f"{y[-1]:.2f} s"), va="center", fontsize=LABEL_PT, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(0.8, 260)
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16, 32, 64, 128]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10]))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _: dec(f"{v:g}")))
    ax.set_xlabel(t["cpu_x"])
    ax.set_ylabel(t["cpu_y"])
    style.grid(ax, "both")
    ax.legend(handles=[Line2D([], [], color=BASELINE, linewidth=0.8, linestyle="--", label=t["ideal"]),
                       Line2D([], [], color=BASELINE, linewidth=1, marker="o", markersize=4.5, label=t["meas"])],
              loc="upper right", frameon=False)
    style.save(fig, out / "fig_p2_cpu.pdf")


def fig_groups(t, out):
    """Diagram with 8 groups of 32 atoms. Row I = the group whose warp computes, column J = the
    partner group. V2.3 follows computeForces: group I meets the groups at distance d = 0 to
    groups/2 (after the last group comes the first again); with an even number of groups, the
    pairs at distance groups/2 are taken by the first half of the groups only."""
    g = 8
    v2_3 = {(i, (i + d) % g) for i in range(g) for d in range(g // 2 + 1) if not (2 * d == g and i >= d)}
    fig, axes = plt.subplots(1, 2, figsize=(style.COLUMN_IN, 1.95), layout="constrained")
    for ax, cells, title in [(axes[0], {(i, j) for i in range(g) for j in range(g)}, t["g_a"]),
                             (axes[1], v2_3, t["g_b"])]:
        for i in range(g):
            for j in range(g):
                c = "#CFCFCF" if i == j else BAR if (i, j) in cells else "white"
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=c, edgecolor="#9A9A9A", linewidth=0.4))
        ax.set_xlim(0, g)
        ax.set_ylim(g, 0)
        ax.set_aspect("equal")
        ax.set_xticks([k + 0.5 for k in range(g)], [str(k + 1) for k in range(g)])
        ax.set_yticks([k + 0.5 for k in range(g)], [str(k + 1) for k in range(g)])
        ax.tick_params(length=0, labelsize=7)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(title, fontsize=LABEL_PT)
        ax.set_xlabel(t["g_cols"], fontsize=LABEL_PT)
    axes[0].set_ylabel(t["g_rows"], fontsize=LABEL_PT)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=BAR, label=t["g_done"]),
                        plt.Rectangle((0, 0), 1, 1, facecolor="#CFCFCF", label=t["g_own"])],
               loc="outside lower center", ncols=2, frameon=False, handlelength=1, columnspacing=1.2)
    style.save(fig, out / "fig_p2_groups.pdf")


if __name__ == "__main__":
    for lang, t in TEXT.items():
        style.DECIMAL_COMMA = lang == "pt"
        out = ROOT / "results" / "figures" / lang
        for draw in (fig_threads, fig_sizes, fig_parts, fig_pairs, fig_steps, fig_cpu, fig_groups):
            draw(t, out)
        for f in sorted(out.glob("fig_p2_*.pdf")):
            shutil.copyfile(f, ROOT / "docs" / "figures" / lang / f.name)
    print("figures written")
