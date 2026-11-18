"""The two main figures of the report, built from the raw Slurm logs.

  report_variants.pdf  (point ii)       original sequential code vs force-loop variants 1-3 (16 and 48 threads)
  report_versions.pdf  (points iii-v)   original sequential code vs versions V1.0 -> V1.3 (48 threads)

Sized for one IEEE column: 3.5 in wide, Times-like font at 8 pt, fonts embedded (TrueType),
so in LaTeX use  \\includegraphics[width=\\columnwidth]{report_variants.pdf}  (no rescaling).
The time axis is logarithmic so the 325 s original fits next to the 2-35 s parallel runs.

Usage (from anywhere):   python plotting/plot_report.py
Writes results/data/report_variants.csv, results/data/report_versions.csv and
results/figures/report_variants.pdf, results/figures/report_versions.pdf.
Needs:  pip install matplotlib
"""
import csv
import re
from collections import OrderedDict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent          # repo root
RAW = ROOT / "results" / "raw"
DATA = ROOT / "results" / "data"
FIGS = ROOT / "results" / "figures"

SEQUENTIAL_S = 325.238          # v0_sequential, perf stat elapsed (results/raw/baseline)
IEEE_COLUMN_IN = 3.5            # \columnwidth of IEEEtran (two-column)
DARK, LIGHT, GREY = "#4C78A8", "#A8C3E0", "#9A9A9A"   # 48 threads, 16 threads, original

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42,          # embed TrueType fonts (IEEE PDF eXpress rejects Type 3)
    "ps.fonttype": 42,
})


def read_runs(path, key):
    """Return {(label, threads): [seconds]} from lines like 'variant=1 threads=48 rep=1 time_ms=7226'."""
    runs = OrderedDict()
    pattern = re.compile(rf"^{key}=(?P<label>\S+)(?: threads=(?P<t>\d+))? rep=\d+ time_ms=(?P<ms>\d+)")
    for line in open(path, encoding="utf-8", errors="replace"):
        m = pattern.match(line.strip())
        if m:
            runs.setdefault((m.group("label"), int(m.group("t") or 48)), []).append(int(m.group("ms")) / 1000)
    return runs


def mean(v):
    return sum(v) / len(v)


def label(t):
    """'7.2 s (45x)' next to each bar; the original gets just its time."""
    if t == SEQUENTIAL_S:
        return f" {t:.0f} s"
    decimals = 2 if t < 10 else 1
    return f" {t:.{decimals}f} s ({SEQUENTIAL_S / t:.0f}×)"


def time_axis(ax, xlabel):
    ax.set_xscale("log")
    ax.set_xlim(1, 2000)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_xlabel(xlabel)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", which="major", alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()


def write_csv(path, header, rows):
    DATA.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / name)        # no bbox_inches='tight': keeps the exact column width
    plt.close(fig)


# ---------------------------------------------------------------- variants (point ii)
variants = read_runs(RAW / "variants" / "variants.o2207882", "variant")
VARIANT_LABELS = OrderedDict([
    ("1", "V1: reduction(+:a)\nprivate copy of a[] per thread"),
    ("2", "V2: omp atomic\n6 atomic updates per pair"),
    ("3", "V3: no Newton's 3rd law\nevery pair computed twice"),
])
rows = [["original", 1, 1, f"{SEQUENTIAL_S:.3f}", "1.0", "100.0"]]
for v in VARIANT_LABELS:
    for t in (16, 48):
        s = variants[(v, t)]
        rows.append([v, t, len(s), f"{mean(s):.3f}", f"{SEQUENTIAL_S / mean(s):.1f}",
                     f"{100 * SEQUENTIAL_S / mean(s) / t:.1f}"])
write_csv(DATA / "report_variants.csv",
          ["variant", "threads", "runs", "mean_s", "speedup_vs_seq", "efficiency_pct"], rows)

fig, ax = plt.subplots(figsize=(IEEE_COLUMN_IN, 2.15), layout="constrained")
h = 0.38
ax.barh(0, SEQUENTIAL_S, height=h, color=GREY)
ax.text(SEQUENTIAL_S, 0, label(SEQUENTIAL_S), va="center", fontsize=7)
for y, v in enumerate(VARIANT_LABELS, start=1):
    for dy, t, color in ((-h / 2, 16, LIGHT), (h / 2, 48, DARK)):
        s = mean(variants[(v, t)])
        ax.barh(y + dy, s, height=h - 0.04, color=color, label=f"{t} threads" if y == 1 else None)
        ax.text(s, y + dy, label(s), va="center", fontsize=7)
ax.set_yticks(range(len(VARIANT_LABELS) + 1))
ax.set_yticklabels(["Original\nsequential code (1 thread)"] + list(VARIANT_LABELS.values()))
time_axis(ax, "Execution time (s), log scale")
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2, handlelength=1.2,
          borderaxespad=0.1, columnspacing=1.0)       # one row above the plot, clear of the bars
save(fig, "report_variants.pdf")

# ---------------------------------------------------------------- versions (points iii-v)
# Same flags (-O3 -ffast-math -march=native -fopenmp), 48 threads, OMP_SCHEDULE=static,1.
# V1.0 comes from the potential job (3 runs); V1.1, V1.2 and V1.3 from the fused job (5 runs).
# V1.1 was in both jobs (3.01 s and 3.05 s), so the two jobs agree.
# These logs were written before the versions were renumbered, so their binary names are the
# old ones: md_old = V1.0, md_v11 = V1.1, md_a = V1.2, md_v12 = V1.3.
potential = read_runs(RAW / "potential_v11" / "potential.o2222092", "binary")
fused = read_runs(RAW / "fused_v13" / "fused.o2222162", "binary")
VERSIONS = [
    ("V1.0", potential[("md_old", 48)], "variant 1 + parallel Potential"),
    ("V1.1", fused[("md_v11", 48)], "Potential: each pair once, no pow"),
    ("V1.2", fused[("md_a", 48)], "force loop: no pow, one division"),
    ("V1.3", fused[("md_v12", 48)], "potential fused into force loop"),
]
write_csv(DATA / "report_versions.csv",
          ["version", "change", "runs", "mean_s", "min_s", "max_s", "speedup_vs_seq"],
          [["original", "sequential code, 1 thread", 1, f"{SEQUENTIAL_S:.3f}", "", "", "1"]] +
          [[n, c, len(s), f"{mean(s):.3f}", f"{min(s):.3f}", f"{max(s):.3f}", f"{SEQUENTIAL_S / mean(s):.0f}"]
           for n, s, c in VERSIONS])

fig, ax = plt.subplots(figsize=(IEEE_COLUMN_IN, 2.15), layout="constrained")
ax.barh(0, SEQUENTIAL_S, height=0.6, color=GREY)
ax.text(SEQUENTIAL_S, 0, label(SEQUENTIAL_S), va="center", fontsize=7)
for y, (name, s, change) in enumerate(VERSIONS, start=1):
    ax.barh(y, mean(s), height=0.6, color=DARK)
    ax.plot(s, [y] * len(s), "k.", markersize=2)            # individual runs
    ax.text(max(s) * 1.06, y, label(mean(s)), va="center", fontsize=7)   # small gap after the dots
ax.set_yticks(range(len(VERSIONS) + 1))
ax.set_yticklabels(["Original\nsequential code (1 thread)"] + [f"{n}: {c}" for n, _, c in VERSIONS])
time_axis(ax, "Execution time (s) at 48 threads, log scale")
save(fig, "report_versions.pdf")

for p in ("report_variants.csv", "report_versions.csv"):
    print(f"--- {p}")
    print(open(DATA / p).read())
print("wrote", FIGS / "report_variants.pdf", "and", FIGS / "report_versions.pdf")
