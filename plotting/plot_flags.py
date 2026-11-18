"""Turns the output of bench_flags.sh into a table (CSV) and a bar chart (PDF).

Usage (from the repo root):
    python plotting/plot_flags.py results/raw/flags/flags.o2208393
Writes results/data/flags_table.csv and results/figures/flags_chart.pdf.
Needs:  pip install matplotlib
"""
import csv
import re
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent          # repo root
TABLE = ROOT / "results" / "data" / "flags_table.csv"
CHART = ROOT / "results" / "figures" / "flags_chart.pdf"

BASELINE = "-O3 -ffast-math"        # the flags currently in the Makefile

if len(sys.argv) != 2:
    sys.exit("usage: python plot_flags.py <flags.o file>")

# Lines look like:  flags='-O3 -ffast-math' rep=1 time_ms=7250
#                   wait=passive rep=1 time_ms=7250
pattern = re.compile(r"^(?P<label>(?:flags|wait)=.*?) rep=\d+ time_ms=(?P<ms>\d+)")
runs = OrderedDict()
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    m = pattern.match(line.strip())
    if m:
        label = m.group("label").replace("flags=", "").replace("'", "")
        if label.startswith("wait="):
            label = "OMP_WAIT_POLICY=" + label[len("wait="):]
        runs.setdefault(label, []).append(int(m.group("ms")) / 1000.0)

if not runs:
    sys.exit("no timing lines found - is this the right file?")

mean = {k: sum(v) / len(v) for k, v in runs.items()}
base = mean.get(BASELINE)

with open(TABLE, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["configuration", "runs", "mean_s", "min_s", "speedup_vs_baseline"])
    for k, v in runs.items():
        sp = f"{base / mean[k]:.3f}" if base else ""
        w.writerow([k, len(v), f"{mean[k]:.3f}", f"{min(v):.3f}", sp])

print(f"{'configuration':45s} {'runs':>4s} {'mean (s)':>9s} {'min (s)':>8s} {'speedup':>8s}")
for k, v in runs.items():
    sp = f"{base / mean[k]:.3f}" if base else "-"
    print(f"{k:45s} {len(v):4d} {mean[k]:9.3f} {min(v):8.3f} {sp:>8s}")

labels = list(runs.keys())
fig, ax = plt.subplots(figsize=(3.4, 0.45 * len(labels) + 0.9))
ypos = range(len(labels))
ax.barh(ypos, [mean[k] for k in labels], color="#4C78A8", height=0.6)
for y, k in zip(ypos, labels):                       # individual runs as dots
    ax.plot(runs[k], [y] * len(runs[k]), "k.", markersize=4)
    ax.text(mean[k], y, f" {mean[k]:.2f} s", va="center", fontsize=6)
ax.set_yticks(list(ypos))
ax.set_yticklabels(labels, fontsize=6)
ax.invert_yaxis()
ax.set_xlabel("Execution time (s), 48 threads", fontsize=7)
ax.tick_params(axis="x", labelsize=6)
ax.set_xlim(0, max(mean.values()) * 1.25)
fig.tight_layout()
fig.savefig(CHART)
print(f"\nwrote {TABLE} and {CHART}")