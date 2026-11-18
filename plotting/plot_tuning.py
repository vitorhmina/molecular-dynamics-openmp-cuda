"""Turns the output of bench_tuning_v13.sh into a table (CSV) and a chart (PDF).

Usage (from the repo root):
    python plotting/plot_tuning.py results/raw/tuning_v13/tuning12.o2246414
Writes results/data/tuning_v13_table.csv and results/figures/tuning_v13_chart.pdf.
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
TABLE = ROOT / "results" / "data" / "tuning_v13_table.csv"
CHART = ROOT / "results" / "figures" / "tuning_v13_chart.pdf"

# Section titles in the .o file, mapped to the short names used in the table/chart
SECTIONS = {"Loop schedule": "Schedule", "Thread binding": "Binding", "Wait policy": "Wait policy"}

if len(sys.argv) != 2:
    sys.exit("usage: python plot_tuning.py <tuning .o file>")

# Lines look like:  == 1) Loop schedule (no binding, default wait policy) ==
#                   schedule=static,1 rep=1 time_ms=1965
section_re = re.compile(r"^== \d\) (?P<title>[^(]+?) \(")
run_re = re.compile(r"^(?P<key>\w+)=(?P<value>\S+) rep=\d+ time_ms=(?P<ms>\d+)")
runs = OrderedDict()            # (section, setting) -> [seconds]
section = None
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    line = line.strip()
    m = section_re.match(line)
    if m:
        section = SECTIONS.get(m.group("title").strip(), m.group("title").strip())
        continue
    m = run_re.match(line)
    if m and section:
        runs.setdefault((section, m.group("value")), []).append(int(m.group("ms")) / 1000.0)

if not runs:
    sys.exit("no runs found in " + sys.argv[1])

mean = {k: sum(v) / len(v) for k, v in runs.items()}
best = {}
for (sec, setting), t in mean.items():
    if sec not in best or t < mean[(sec, best[sec])]:
        best[sec] = setting

TABLE.parent.mkdir(parents=True, exist_ok=True)
with open(TABLE, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["experiment", "setting", "runs", "mean_s", "min_s", "max_s", "vs_best_in_experiment"])
    for (sec, setting), v in runs.items():
        w.writerow([sec, setting, len(v), f"{mean[(sec, setting)]:.3f}", f"{min(v):.3f}",
                    f"{max(v):.3f}", f"{mean[(sec, setting)] / mean[(sec, best[sec])]:.3f}"])

print(f"{'experiment':12s} {'setting':12s} {'runs':>4s} {'mean (s)':>9s} {'min':>6s} {'max':>6s}")
for (sec, setting), v in runs.items():
    mark = "  <- best" if best[sec] == setting else ""
    print(f"{sec:12s} {setting:12s} {len(v):4d} {mean[(sec, setting)]:9.3f} {min(v):6.3f} {max(v):6.3f}{mark}")

# One panel per experiment, stacked, sharing the time axis
sections = list(OrderedDict.fromkeys(sec for sec, _ in runs))
counts = [sum(1 for s, _ in runs if s == sec) for sec in sections]
fig, axes = plt.subplots(len(sections), 1, sharex=True, figsize=(3.4, 0.32 * sum(counts) + 1.0),
                         gridspec_kw={"height_ratios": counts})
xmax = max(max(v) for v in runs.values()) * 1.22
for ax, sec in zip(axes, sections):
    keys = [k for k in runs if k[0] == sec]
    ypos = range(len(keys))
    ax.barh(ypos, [mean[k] for k in keys], color="#4C78A8", height=0.6)
    for y, k in zip(ypos, keys):                     # individual runs as dots
        ax.plot(runs[k], [y] * len(runs[k]), "k.", markersize=3)
        ax.text(max(runs[k]), y, f"  {mean[k]:.2f} s", va="center", fontsize=6)
    ax.set_yticks(list(ypos))
    ax.set_yticklabels([k[1] for k in keys], fontsize=6)
    ax.invert_yaxis()
    ax.set_title(sec, fontsize=7, loc="left", pad=2)
    ax.tick_params(axis="x", labelsize=6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[-1].set_xlim(0, xmax)
axes[-1].set_xlabel("Execution time (s), V1.3, 48 threads", fontsize=7)
fig.tight_layout(h_pad=0.6)
CHART.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(CHART)
print(f"\nwrote {TABLE} and {CHART}")
