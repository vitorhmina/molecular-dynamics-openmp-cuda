"""Builds every figure and table from the raw Slurm logs in results/raw/.

  fig_variants.pdf  report Fig. 1   original code vs force-loop variants V1-V3 (16 and 48 threads)
  fig_versions.pdf  report Fig. 2   original code vs versions V1.0-V1.3 (48 threads)
  fig_scaling.pdf   report Fig. 3   strong scaling of V1.1-V1.3 (+ V1.4 once its run exists)
  fig_flags.pdf     extra           compiler flags and wait policy (variant 1, 48 threads)
  fig_tuning.pdf    extra           schedule, binding and wait policy (V1.3, 48 threads)

All figures share plotting/style.py: one IEEE column wide, Times 7-8 pt, embedded fonts.
Usage (from anywhere):  python plotting/make_figures.py        Needs: pip install matplotlib
"""
import csv
import re
import statistics
from collections import OrderedDict
from pathlib import Path

import style
from style import BAR, BAR_LIGHT, BASELINE, MARKERS, SERIES

ROOT = Path(__file__).resolve().parent.parent
RAW, DATA, FIGS = ROOT / "results" / "raw", ROOT / "results" / "data", ROOT / "results" / "figures"
SEQUENTIAL_S = 325.238          # original code, perf stat elapsed (results/raw/baseline)


def mean(v):
    return sum(v) / len(v)


def speedup(t):
    return f" ({SEQUENTIAL_S / t:.0f}×)"


def read_runs(path, key):
    """{(label, threads): [s]} from lines like 'variant=1 threads=48 rep=1 time_ms=7226'."""
    runs = OrderedDict()
    pattern = re.compile(rf"^{key}=(?P<label>\S+)(?: threads=(?P<t>\d+))? rep=\d+ time_ms=(?P<ms>\d+)")
    for line in open(path, encoding="utf-8", errors="replace"):
        m = pattern.match(line.strip())
        if m:
            runs.setdefault((m.group("label"), int(m.group("t") or 48)), []).append(int(m.group("ms")) / 1000)
    return runs


def read_sections(path, section_names):
    """{(section, setting): [s]} for logs split by '== ... ==' headers (flags, tuning)."""
    runs, section = OrderedDict(), None
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.strip()
        if line.startswith("=="):
            section = next((v for k, v in section_names.items() if k in line), line)
            continue
        m = re.match(r"^(?:flags='(?P<flags>[^']*)'|\w+=(?P<value>\S+)) rep=\d+ time_ms=(?P<ms>\d+)", line)
        if m and section:
            setting = m.group("flags") if m.group("flags") is not None else m.group("value")
            runs.setdefault((section, setting), []).append(int(m.group("ms")) / 1000)
    return runs


def write_csv(name, header, rows):
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / name, "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)


def panels(runs, sections, labels, xlabel, log, xmax, name):
    """Stacked panels of bars, one per section (flags and tuning figures)."""
    counts = [sum(1 for s, _ in runs if s == sec) for sec in sections]
    fig, axes = style.figure(0.27 * sum(counts) + 0.75, rows=len(sections), height_ratios=counts)
    for ax, sec in zip(axes, sections):
        keys = [k for k in runs if k[0] == sec]
        style.bars(ax, [labels.get(k[1], k[1]) for k in keys], [runs[k] for k in keys], height=0.65, log=log)
        ax.set_title(sec, loc="left", pad=2)
        style.time_axis(ax, "", log=log, xmax=xmax)
    axes[-1].set_xlabel(xlabel)
    style.save(fig, FIGS / name)


# ------------------------------------------------------------------ hot spots (perf, original code)
# Self-time samples per symbol from 'perf record' / 'perf report' (top-level lines only).
samples = OrderedDict()
for line in open(RAW / "baseline" / "profile_baseline_N5000.txt", encoding="utf-8", errors="replace"):
    m = re.match(r"^\s+[\d.]+%\s+(\d+)\s+\S+\s+\S+\s+\[[.k]\]\s+(\S+)", line)
    if m:
        samples[m.group(2)] = samples.get(m.group(2), 0) + int(m.group(1))
total = sum(samples.values())
HOT = [("Potential", "Potential()"),
       ("computeAccelerations", "computeAccelerations()"),
       (None, "rest of the program")]
shares = [100 * samples.get(k, 0) / total for k, _ in HOT[:2]]
shares.append(100 - sum(shares))
write_csv("hotspots.csv", ["function", "samples", "share_pct", "seconds_of_325"],
          [[k or "rest", samples.get(k, total - samples["Potential"] - samples["computeAccelerations"]),
            f"{s:.2f}", f"{s * SEQUENTIAL_S / 100:.2f}"] for (k, _), s in zip(HOT, shares)])

fig, ax = style.figure(1.0)
for y, s in enumerate(shares):
    ax.barh(y, s, height=0.6, color=BAR if y < 2 else BASELINE)
    ax.text(max(s, 0.3) + 1, y, f"{s:.2f}% ({s * SEQUENTIAL_S / 100:.{0 if s > 1 else 2}f} s)",
            va="center", fontsize=style.LABEL_PT)
ax.set_yticks(range(len(HOT)))
ax.set_yticklabels([label for _, label in HOT])
ax.invert_yaxis()
style.time_axis(ax, "Share of CPU cycles (%), original code, perf record", log=False, xmax=100)
style.save(fig, FIGS / "fig_hotspots.pdf")

# ------------------------------------------------------------------ Fig. 1: variants
variants = read_runs(RAW / "variants" / "variants.o2207882", "variant")
VARIANTS = OrderedDict([
    ("1", "V1: reduction(+:a)\nprivate copy of a[] per thread"),
    ("2", "V2: omp atomic\n6 atomic updates per pair"),
    ("3", "V3: no Newton's 3rd law\nevery pair computed twice"),
])
write_csv("variants.csv", ["variant", "threads", "runs", "mean_s", "speedup_vs_original", "efficiency_pct"],
          [["original", 1, 1, f"{SEQUENTIAL_S:.3f}", "1.0", "100.0"]] +
          [[v, t, len(variants[(v, t)]), f"{mean(variants[(v, t)]):.3f}",
            f"{SEQUENTIAL_S / mean(variants[(v, t)]):.1f}",
            f"{100 * SEQUENTIAL_S / mean(variants[(v, t)]) / t:.1f}"] for v in VARIANTS for t in (16, 48)])

fig, ax = style.figure(1.95)
h = 0.38
ax.barh(0, SEQUENTIAL_S, height=h, color=BASELINE)
ax.text(SEQUENTIAL_S, 0, " " + style.seconds(SEQUENTIAL_S), va="center", fontsize=style.LABEL_PT)
for y, v in enumerate(VARIANTS, start=1):
    for dy, t, color in ((-h / 2, 16, BAR_LIGHT), (h / 2, 48, BAR)):
        s = mean(variants[(v, t)])
        ax.barh(y + dy, s, height=h - 0.04, color=color, label=f"{t} threads" if y == 1 else None)
        ax.text(s, y + dy, " " + style.seconds(s) + speedup(s), va="center", fontsize=style.LABEL_PT)
ax.set_yticks(range(len(VARIANTS) + 1))
ax.set_yticklabels(["Original\nsequential code (1 thread)"] + list(VARIANTS.values()))
ax.invert_yaxis()
style.time_axis(ax, "Execution time (s), log scale")
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2, handlelength=1.2,
          borderaxespad=0.1, columnspacing=1.0)
style.save(fig, FIGS / "fig_variants.pdf")

# ------------------------------------------------------------------ Fig. 2: versions
# Same flags (-O3 -ffast-math -march=native -fopenmp), 48 threads, OMP_SCHEDULE=static,1.
# V1.0 from the potential job (3 runs); V1.1-V1.3 from the fused job (5 runs). V1.1 ran in both
# (3.01 s and 3.05 s), so the jobs agree. These logs predate the renumbering of the versions:
# md_old = V1.0, md_v11 = V1.1, md_a = V1.2, md_v12 = V1.3.
potential = read_runs(RAW / "potential_v11" / "potential.o2222092", "binary")
fused = read_runs(RAW / "fused_v13" / "fused.o2222162", "binary")
VERSIONS = [
    ("V1.0", potential[("md_old", 48)], "variant 1 + parallel Potential"),
    ("V1.1", fused[("md_v11", 48)], "Potential: each pair once, no pow"),
    ("V1.2", fused[("md_a", 48)], "force loop: no pow, one division"),
    ("V1.3", fused[("md_v12", 48)], "potential fused into force loop"),
]
write_csv("versions.csv", ["version", "change", "runs", "mean_s", "min_s", "max_s", "speedup_vs_original"],
          [["original", "sequential code, 1 thread", 1, f"{SEQUENTIAL_S:.3f}", "", "", "1"]] +
          [[n, c, len(s), f"{mean(s):.3f}", f"{min(s):.3f}", f"{max(s):.3f}", f"{SEQUENTIAL_S / mean(s):.0f}"]
           for n, s, c in VERSIONS])

fig, ax = style.figure(1.8)
style.bars(ax, ["Original\nsequential code (1 thread)"] + [f"{n}: {c}" for n, _, c in VERSIONS],
           [[SEQUENTIAL_S]] + [s for _, s, _ in VERSIONS],
           extra=lambda t: "" if t == SEQUENTIAL_S else speedup(t))
ax.patches[0].set_color(BASELINE)
style.time_axis(ax, "Execution time (s) at 48 threads, log scale")
style.save(fig, FIGS / "fig_versions.pdf")

# ------------------------------------------------------------------ Fig. 3: strong scaling
# V1.1-V1.3: scalability campaign (3 runs per point, static,1, no binding); its CSV uses the
# old binary names. V1.4: bench_final_v14.sh (spread binding), added once that file exists.
OLD_NAMES = {"md_v11": "md_v1_1", "md_a": "md_v1_2", "md_v12": "md_v1_3"}
times = OrderedDict()
for path in (RAW / "scalability" / "scalability_results.csv", RAW / "final_v14" / "scaling_v14.csv"):
    if path.exists():
        for r in csv.DictReader(open(path)):
            key = (OLD_NAMES.get(r["version"], r["version"]), int(r["threads"]))
            times.setdefault(key, []).append(int(r["time_ms"]) / 1000)

summary, curves = [], OrderedDict()
for (v, p), s in sorted(times.items()):
    t1 = mean(times[(v, 1)])
    sp = t1 / mean(s)
    summary.append([v, "V" + v[4:].replace("_", "."), p, f"{mean(s):.6f}",
                    f"{statistics.stdev(s):.6f}" if len(s) > 1 else "", f"{min(s):.3f}", f"{max(s):.3f}",
                    f"{sp:.6f}", f"{100 * sp / p:.6f}"])
    curves.setdefault(v, []).append((p, sp))
write_csv("scaling_summary.csv", ["version", "label", "threads", "time_s", "std_s", "min_s", "max_s",
                                  "speedup", "efficiency_pct"], summary)

fig, ax = style.figure(2.1)
ax.plot([0, 48], [0, 48], "--", color=BASELINE, linewidth=0.8, label="ideal")
for i, (v, pts) in enumerate(curves.items()):
    p, sp = zip(*pts)
    if p[-1] != 48:            # incomplete run (e.g. job still going when copied): no curve yet
        print(f"skipping V{v[4:].replace('_', '.')} in fig_scaling: no 48-thread data yet")
        continue
    ax.plot(p, sp, color=SERIES[i], marker=MARKERS[i], markersize=3.5, linewidth=1.2,
            label=f"V{v[4:].replace('_', '.')}: {sp[-1]:.1f}×, E = {100 * sp[-1] / p[-1]:.0f}% at 48")
ax.set_xlim(0, 50)
ax.set_ylim(0, 50)
ax.set_xticks([1, 8, 16, 24, 32, 40, 48])
ax.set_xlabel("OpenMP threads")
ax.set_ylabel("Speedup $T_1/T_p$")
style.grid(ax, axis="both")
ax.legend(frameon=False, loc="upper left", handlelength=1.6)
style.save(fig, FIGS / "fig_scaling.pdf")

# ------------------------------------------------------------------ compiler flags (variant 1)
flags = read_sections(RAW / "flags" / "flags.o2208393",
                      {"Compiler flags": "Compiler flags", "WAIT_POLICY": "Wait policy (-O3 -ffast-math)"})
FLAG_LABELS = {"-O3 -ffast-math -march=native": "-O3 -ffast-math\n-march=native",
               "-O3 -ffast-math -march=native -funroll-loops": "-O3 -ffast-math -march=native\n-funroll-loops"}
write_csv("flags.csv", ["experiment", "setting", "runs", "mean_s", "min_s", "max_s"],
          [[sec, k, len(v), f"{mean(v):.3f}", f"{min(v):.3f}", f"{max(v):.3f}"] for (sec, k), v in flags.items()])
panels(flags, ["Compiler flags", "Wait policy (-O3 -ffast-math)"], FLAG_LABELS,
       "Execution time (s), variant 1, 48 threads, log scale", log=True, xmax=300, name="fig_flags.pdf")

# ------------------------------------------------------------------ schedule / binding / wait (V1.3)
tuning = read_sections(RAW / "tuning_v13" / "tuning12.o2246414",
                       {"Loop schedule": "Schedule", "Thread binding": "Binding (OMP_PLACES=cores)",
                        "Wait policy": "Wait policy"})
write_csv("tuning_v13.csv", ["experiment", "setting", "runs", "mean_s", "min_s", "max_s"],
          [[sec, k, len(v), f"{mean(v):.3f}", f"{min(v):.3f}", f"{max(v):.3f}"] for (sec, k), v in tuning.items()])
panels(tuning, ["Schedule", "Binding (OMP_PLACES=cores)", "Wait policy"], {"false": "none"},
       "Execution time (s), V1.3, 48 threads", log=False, xmax=4.4, name="fig_tuning.pdf")

# The report (kept outside git, also used on Overleaf) needs its own copy of the figures it uses.
REPORT_FIGS = ROOT / "report" / "figures"
if REPORT_FIGS.parent.exists():
    REPORT_FIGS.mkdir(exist_ok=True)
    for name in ("fig_hotspots.pdf", "fig_variants.pdf", "fig_versions.pdf", "fig_scaling.pdf"):
        (REPORT_FIGS / name).write_bytes((FIGS / name).read_bytes())
    print("copied the report figures to", REPORT_FIGS)

print("wrote", ", ".join(p.name for p in sorted(FIGS.glob("fig_*.pdf"))), "in", FIGS)
print("wrote", ", ".join(p.name for p in sorted(DATA.glob("*.csv"))), "in", DATA)
