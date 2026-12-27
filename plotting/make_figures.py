"""Builds every figure and table from the raw Slurm logs in results/raw/.

Part 1, the study up to V1.4 (tables, and fig_variants.pdf):
  fig_variants.pdf     force-loop variants V1-V3 (16 and 48 threads)
Part 2, the final version (code folder v1_5_tuned_simd, called V1.5 in the report):
  fig_v2_versions.pdf  from the original code to V1.5 at 48 threads
  fig_v2_scaling.pdf   strong scaling on A64FX (up to 96 threads) and x86 (up to 128)
  fig_v2_perf.pdf      perf stat (work per pair) and perf record (48 threads)

Tables go to results/data/*.csv. Figures go to results/figures/en/ (all) and results/figures/pt/
(the ones in the report); the English figures are also saved as PNG in results/figures/png/
for the README. The report's figures are then copied to docs/figures/{en,pt}/.
All figures share plotting/style.py: one IEEE column wide, Times 7-8 pt, embedded fonts, PDF
(vector, no images).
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
SEQUENTIAL_S = 325.238          # original code, perf stat elapsed (results/raw/0_baseline)
PAIRS = 5000 * 4999 // 2 * 202  # pairs per run: 202 force calculations (initial + 201 steps)

# Figures used in the report are drawn twice: English in results/figures/en/, Portuguese in
# results/figures/pt/.
LANGS = OrderedDict([("en", FIGS / "en"), ("pt", FIGS / "pt")])
REPORT_FIGURES = ("fig_variants.pdf", "fig_v2_versions.pdf", "fig_v2_scaling.pdf", "fig_v2_perf.pdf")

def each_language():
    """Yields (lang, output folder) and switches the decimal mark used by the value labels."""
    for lang, folder in LANGS.items():
        style.DECIMAL_COMMA = lang == "pt"
        yield lang, folder
    style.DECIMAL_COMMA = False


def mean(v):
    return sum(v) / len(v)


def speedup(t):
    return f" ({SEQUENTIAL_S / t:.0f}×)"


def latest_log(folder, prefix):
    """Newest Slurm log <prefix>.o<jobid> in results/raw/<folder>/ (a rerun replaces the old one)."""
    logs = sorted((RAW / folder).glob(f"{prefix}.o*"), key=lambda p: int(p.suffix[2:]))
    if not logs:
        raise FileNotFoundError(f"no {prefix}.o* log in {RAW / folder}")
    return logs[-1]


EARLIER = RAW / "5_scaling" / "earlier_jobs"   # scaling runs from before benchmarks/5_scaling.sh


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


def median(v):
    v = sorted(v)
    return (v[len(v) // 2] + v[(len(v) - 1) // 2]) / 2


# ================================================================== PART 1: the study up to V1.4
style.PNG_DIR = FIGS / "png"     # PNG copies of the English figures, shown in the README
ORIGINAL = {"en": "Original\nsequential code (1 thread)", "pt": "Código sequencial\noriginal (1 thread)"}

# ------------------------------------------------------------------ hot spots (perf, original code): table only
# Self-time samples per symbol from 'perf record' / 'perf report' (top-level lines only).
samples = OrderedDict()
for line in open(RAW / "0_baseline" / "profile_baseline_N5000.txt", encoding="utf-8", errors="replace"):
    m = re.match(r"^\s+[\d.]+%\s+(\d+)\s+\S+\s+\S+\s+\[[.k]\]\s+(\S+)", line)
    if m:
        samples[m.group(2)] = samples.get(m.group(2), 0) + int(m.group(1))
total = sum(samples.values())
HOT = [("Potential", "Potential()"),
       ("computeAccelerations", "computeAccelerations()"),
       (None, {"en": "rest of the program", "pt": "resto do programa"})]
shares = [100 * samples.get(k, 0) / total for k, _ in HOT[:2]]
shares.append(100 - sum(shares))
write_csv("0_hotspots.csv", ["function", "samples", "share_pct", "seconds_of_325"],
          [[k or "rest", samples.get(k, total - samples["Potential"] - samples["computeAccelerations"]),
            f"{s:.2f}", f"{s * SEQUENTIAL_S / 100:.2f}"] for (k, _), s in zip(HOT, shares)])

# ------------------------------------------------------------------ variants V1-V3 (fig_variants.pdf)
variants = read_runs(latest_log("1_force_variants", "variants"), "variant")
VARIANTS = OrderedDict([
    ("1", {"en": "V1: reduction(+:a)\nprivate copy of a[] per thread",
           "pt": "V1: reduction(+:a)\ncópia privada de a[] por thread"}),
    ("2", {"en": "V2: omp atomic\n6 atomic updates per pair",
           "pt": "V2: omp atomic\n6 atualizações atómicas por par"}),
    ("3", {"en": "V3: no Newton's 3rd law\nevery pair computed twice",
           "pt": "V3: sem a 3.ª lei de Newton\ncada par calculado duas vezes"}),
])
write_csv("1_force_variants.csv", ["variant", "threads", "runs", "mean_s", "speedup_vs_original", "efficiency_pct"],
          [["original", 1, 1, f"{SEQUENTIAL_S:.3f}", "1.0", "100.0"]] +
          [[v, t, len(variants[(v, t)]), f"{mean(variants[(v, t)]):.3f}",
            f"{SEQUENTIAL_S / mean(variants[(v, t)]):.1f}",
            f"{100 * SEQUENTIAL_S / mean(variants[(v, t)]) / t:.1f}"] for v in VARIANTS for t in (16, 48)])

for lang, out in each_language():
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
    ax.set_yticklabels([ORIGINAL[lang]] + [label[lang] for label in VARIANTS.values()])
    ax.invert_yaxis()
    style.time_axis(ax, {"en": "Execution time (s), log scale",
                         "pt": "Tempo de execução (s), escala logarítmica"}[lang])
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2, handlelength=1.2,
              borderaxespad=0.1, columnspacing=1.0)
    style.save(fig, out / "fig_variants.pdf")

# ------------------------------------------------------------------ V1.0-V1.4: table (Fig. 1 uses it)
# All versions in ONE job (benchmarks/4_all_versions.sh): the original code once, then V1.0-V1.4 at
# 48 threads, 5 alternating repeats. V1.0-V1.3 with OMP_SCHEDULE=static,1 and no binding, V1.4
# with its Makefile settings (dynamic,16 in the code, OMP_PLACES=cores, OMP_PROC_BIND=spread).
# Speedups in this figure are against the original run of the same job.
allv = read_runs(latest_log("4_all_versions", "all"), "version")
ORIGINAL_JOB_S = mean(allv[("v0", 48)])     # read_runs labels runs without threads= as 48
VERSIONS = [
    ("V1.0", allv[("v1_0", 48)], {"en": "private copies + parallel Potential",
                                  "pt": "cópias privadas + Potential paralelo"}),
    ("V1.1", allv[("v1_1", 48)], {"en": "Potential: each pair once, no pow",
                                  "pt": "Potential: cada par uma vez, sem pow"}),
    ("V1.2", allv[("v1_2", 48)], {"en": "force loop: no pow, one division",
                                  "pt": "ciclo das forças: sem pow, uma divisão"}),
    ("V1.3", allv[("v1_3", 48)], {"en": "energy computed in the force loop",
                                  "pt": "energia calculada no ciclo das forças"}),
    ("V1.4", allv[("v1_4", 48)], {"en": "dynamic,16 + threads pinned",
                                  "pt": "dynamic,16 + threads fixas"}),
]
write_csv("4_all_versions.csv", ["version", "change", "runs", "mean_s", "min_s", "max_s", "speedup_vs_original"],
          [["original", "sequential code, 1 thread", 1, f"{ORIGINAL_JOB_S:.3f}", "", "", "1"]] +
          [[n, c["en"], len(s), f"{mean(s):.3f}", f"{min(s):.3f}", f"{max(s):.3f}",
            f"{ORIGINAL_JOB_S / mean(s):.1f}"] for n, s, c in VERSIONS])

# ------------------------------------------------------------------ strong scaling V1.0-V1.4: table only
# benchmarks/5_scaling.sh: V1.0-V1.4 in one job (3 runs per point, each version with its own
# settings). Until that job has run, the two earlier jobs are used instead: V1.1-V1.3
# (static,1, old binary names) and V1.4 (spread binding), kept in raw/5_scaling/earlier_jobs/.
times = OrderedDict()
scaling_logs = sorted((RAW / "5_scaling").glob("scaling.o*"), key=lambda p: int(p.suffix[2:]))
if scaling_logs:
    for (v, t), s in read_runs(scaling_logs[-1], "version").items():
        times[("md_" + v, t)] = s
else:
    OLD_NAMES = {"md_v11": "md_v1_1", "md_a": "md_v1_2", "md_v12": "md_v1_3"}
    for path in (EARLIER / "scaling_v1_1_to_v1_3.csv", EARLIER / "scaling_v1_4.csv"):
        for r in csv.DictReader(open(path)):
            key = (OLD_NAMES.get(r["version"], r["version"]), int(r["threads"]))
            times.setdefault(key, []).append(int(r["time_ms"]) / 1000)

summary = []
for (v, p), s in sorted(times.items()):
    t1 = mean(times[(v, 1)])
    sp = t1 / mean(s)
    summary.append([v, "V" + v[4:].replace("_", "."), p, f"{mean(s):.6f}",
                    f"{statistics.stdev(s):.6f}" if len(s) > 1 else "", f"{min(s):.3f}", f"{max(s):.3f}",
                    f"{sp:.6f}", f"{100 * sp / p:.6f}"])
write_csv("5_scaling.csv", ["version", "label", "threads", "time_s", "std_s", "min_s", "max_s",
                                  "speedup", "efficiency_pct"], summary)

# ------------------------------------------------------------------ compiler flags (variant 1): table only
flags = read_sections(latest_log("2_compiler_flags", "flags"),
                      {"Compiler flags": "Compiler flags", "WAIT_POLICY": "Wait policy (-O3 -ffast-math)"})
FLAG_LABELS = {"-O3 -ffast-math -march=native": "-O3 -ffast-math\n-march=native",
               "-O3 -ffast-math -march=native -funroll-loops": "-O3 -ffast-math -march=native\n-funroll-loops"}
write_csv("2_compiler_flags.csv", ["experiment", "setting", "runs", "mean_s", "min_s", "max_s"],
          [[sec, k, len(v), f"{mean(v):.3f}", f"{min(v):.3f}", f"{max(v):.3f}"] for (sec, k), v in flags.items()])
# ------------------------------------------------------------------ schedule / binding / wait (V1.3): Annex B
tuning = read_sections(latest_log("3_omp_tuning", "tuning"),
                       {"Loop schedule": "Schedule", "Thread binding": "Binding (OMP_PLACES=cores)",
                        "Wait policy": "Wait policy"})
write_csv("3_omp_tuning.csv", ["experiment", "setting", "runs", "mean_s", "min_s", "max_s"],
          [[sec, k, len(v), f"{mean(v):.3f}", f"{min(v):.3f}", f"{max(v):.3f}"] for (sec, k), v in tuning.items()])

# ================================================================== PART 2: the final version (V1.5)

# ------------------------------------------------------------------ data
allv = read_runs(latest_log("4_all_versions", "all"), "version")     # V1.0-V1.4, one job
ORIGINAL_S = mean(allv[("v0", 48)])
final_log = latest_log("6_final", "final")
steps = read_runs(final_log, "step")                                  # V1.4 -> V1.9, one job
arm = read_runs(final_log, "version")                                 # scaling 1-96 threads
x86 = read_runs(latest_log("7_x86", "x86"), "version")                # scaling 1-128 threads

# digits per column and checks, per run
checks = {"ok": 0, "MISMATCH": 0}
worst = 0.0
digits_seen = set()
for line in open(final_log, encoding="utf-8", errors="replace"):
    m = re.search(r"check=(\w+) digits (.*) relerr=(\S+)", line)
    if m:
        checks[m.group(1)] = checks.get(m.group(1), 0) + 1
        digits_seen.add(m.group(2))
        worst = max(worst, float(m.group(3)))
print(f"6_final: {checks} runs, digits {sorted(digits_seen)}, worst relative error {worst:.1e}")

# perf stat lines: perfstat=v1_9 threads=1 cycles=... instructions=...
perf = OrderedDict()
for line in open(final_log, encoding="utf-8", errors="replace"):
    m = re.match(r"perfstat=(\S+) threads=(\d+) (.*)", line.strip())
    if m:
        vals = dict(kv.split("=") for kv in m.group(3).split() if "=" in kv)
        perf[(m.group(1), int(m.group(2)))] = {k.split(":")[0]: float(v) for k, v in vals.items()
                                               if v.replace(".", "").isdigit()}

# Log labels are the names used when the jobs ran: v1_9* = V1.5 (versions/v1_5_tuned_simd),
# v1_7 = versions/explored/parallel_merge (not in the report).
STEP_ROWS = [  # label in the log, text per language
    ("v1_4",         {"en": "V1.4 (no vectors in the force loop)",       "pt": "V1.4 (ciclo das forças sem vetores)"}),
    ("v1_4_a64fx",   {"en": "V1.4 compiled with -mcpu=a64fx",            "pt": "V1.4 compilada com -mcpu=a64fx"}),
    ("v1_9_simd",    {"en": "+ omp simd: 128-bit vectors (2 pairs)",     "pt": "+ omp simd: vetores de 128 bits (2 pares)"}),
    ("v1_9_simd512", {"en": "+ 512-bit vectors (8 pairs)",               "pt": "+ vetores de 512 bits (8 pares)"}),
    ("v1_9",         {"en": "+ fast division = V1.5 (final)",            "pt": "+ divisão rápida = V1.5 (final)"}),
    ("v1_7",         {"en": "V1.7: own buffers, parallel merge",         "pt": "V1.7: buffers próprios, soma paralela"}),
]
write_csv("6_final_steps.csv", ["step", "runs", "median_s", "min_s", "max_s", "speedup_vs_original"],
          [[k, len(steps[(k, 48)]), f"{median(steps[(k, 48)]):.3f}", f"{min(steps[(k, 48)]):.3f}",
            f"{max(steps[(k, 48)]):.3f}", f"{ORIGINAL_S / median(steps[(k, 48)]):.0f}"] for k, _ in STEP_ROWS])


def scaling_rows(runs):
    rows, curves = [], OrderedDict()
    for (v, p), s in sorted(runs.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        t1 = median(runs[(v, 1)])
        sp = t1 / median(s)
        rows.append([v, p, len(s), f"{median(s):.3f}", f"{min(s):.3f}", f"{max(s):.3f}",
                     f"{sp:.2f}", f"{100 * sp / p:.1f}", f"{ORIGINAL_S / median(s):.0f}"])
        curves.setdefault(v, []).append((p, median(s), sp))
    return rows, curves


HEAD = ["version", "threads", "runs", "median_s", "min_s", "max_s", "speedup_T1_Tp", "efficiency_pct",
        "speedup_vs_original"]
arm_rows, arm_curves = scaling_rows(arm)
x86_rows, x86_curves = scaling_rows(x86)
write_csv("6_final_scaling.csv", HEAD, arm_rows)
write_csv("7_x86_scaling.csv", HEAD, x86_rows)


# Parallel overhead: the time a run takes beyond a perfect split of the 1-thread time,
# Tp - T1/p (adding up the private copies, waiting at the end of the loop, distributing work).
overhead = []
for name, curves in (("arm", arm_curves), ("x86", x86_curves)):
    for v, pts in curves.items():
        t1 = pts[0][1]
        for p, t, _ in pts[1:]:
            overhead.append([name, v, p, f"{t:.3f}", f"{t1 / p:.3f}", f"{t - t1 / p:.3f}",
                             f"{100 * (t - t1 / p) / t:.0f}"])
write_csv("6_final_overhead.csv", ["machine", "version", "threads", "time_s", "T1_over_p_s",
                                   "overhead_s", "overhead_share_pct"], overhead)
write_csv("6_final_perf.csv", ["version", "threads", "cycles", "instructions", "IPC", "instructions_per_pair"],
          [[v, t, f"{d.get('cycles', 0):.4g}", f"{d.get('instructions', 0):.4g}",
            f"{d.get('instructions', 0) / d['cycles']:.2f}" if d.get("cycles") else "",
            f"{d.get('instructions', 0) / PAIRS:.1f}"] for (v, t), d in perf.items()])

# ------------------------------------------------------------------ figure: versions at 48 threads
OLD = [("v1_0", "V1.0", {"en": "private copies + parallel Potential", "pt": "cópias privadas + Potential paralelo"}),
       ("v1_1", "V1.1", {"en": "Potential: each pair once, no pow", "pt": "Potential: cada par uma vez, sem pow"}),
       ("v1_2", "V1.2", {"en": "force loop: no pow, one division", "pt": "ciclo das forças: sem pow, uma divisão"}),
       ("v1_3", "V1.3", {"en": "energy computed in the force loop", "pt": "energia calculada no ciclo das forças"}),
       ("v1_4", "V1.4", {"en": "dynamic,16 + threads pinned", "pt": "dynamic,16 + threads fixas"})]
NEW = [k for k, _ in STEP_ROWS if k not in ("v1_4", "v1_4_a64fx", "v1_7")]   # V1.7: measured, not in the report

for lang, out in each_language():
    # No bar for the original itself (1x, invisible): the caption gives its time.
    labels = [f"{n}: {c[lang]}" for _, n, c in OLD] + [dict(STEP_ROWS)[k][lang] for k in NEW]
    runs = [allv[(k, 48)] for k, _, _ in OLD] + [steps[(k, 48)] for k in NEW]
    fig, ax = style.figure(1.64)
    # Bars on a LINEAR scale, so bar length is proportional to the speedup over the original.
    # The bar is the MEDIAN of the runs (dots): one slow run in a job does not move it.
    for y, v in enumerate(runs):
        sp = [ORIGINAL_S / t for t in v]
        m = ORIGINAL_S / median(v)
        ax.barh(y, m, height=0.6, color=style.BAR)
        if len(v) > 1:
            ax.plot(sp, [y] * len(sp), "k.", markersize=2)
        txt = f"{m:.0f}× (" + style.seconds(median(v)) + ")"
        if max(sp) + 20 + 360 > 1030:                # no room after the bar: label inside it
            ax.text(min(sp) - 15, y, txt, ha="right", va="center", fontsize=style.LABEL_PT,
                    color="white")
        else:
            ax.text(max(sp) + 20, y, txt, ha="left", va="center", fontsize=style.LABEL_PT)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.axhline(len(OLD) - 0.5, color=BASELINE, linewidth=0.5, linestyle=":")
    ax.set_xlim(0, 1030)
    ax.set_xticks([0, 200, 400, 600, 800])
    ax.tick_params(axis="y", length=0)
    style.grid(ax)
    ax.set_xlabel({"en": "Speedup over the original (×), 48 threads",
                   "pt": "Aceleração face ao original (×)"}[lang])
    style.save(fig, out / "fig_v2_versions.pdf")

# ------------------------------------------------------------------ figure: strong scaling
NAMES = {"v1_4": "V1.4", "v1_9": "V1.5", "v1_7": "V1.7"}
for lang, out in each_language():
    # LINEAR axes, the same in both panels: the distance to the ideal line is the lost speedup.
    fig, axes = style.plt.subplots(2, 1, figsize=(style.COLUMN_IN, 1.95), layout="constrained")
    for ax, curves, cores, title in (
            (axes[0], arm_curves, 48, {"en": "ARM (A64FX), 48 cores (the target)", "pt": "ARM (A64FX), 48 núcleos (o alvo)"}),
            (axes[1], x86_curves, 128, {"en": "x86 (2× EPYC 7742), 128 cores (comparison)",
                                        "pt": "x86 (2× EPYC 7742), 128 núcleos (comparação)"})):
        ax.plot([0, 134], [0, 134], "--", color=BASELINE, linewidth=0.8)   # ideal: speedup = threads
        if cores == 48:
            ax.axvspan(48, 134, color=BASELINE, alpha=0.12, linewidth=0)
            ax.text(91, 5, {"en": "more threads than cores", "pt": "mais threads do que núcleos"}[lang],
                    ha="center", fontsize=style.LABEL_PT)
        for i, v in enumerate(["v1_4", "v1_9"]):
            if v not in curves:
                continue
            p, t, sp = zip(*curves[v])
            best = min(range(len(t)), key=lambda k: round(t[k], 2))
            ax.plot(p, sp, color=SERIES[i], marker=MARKERS[i], markersize=3, linewidth=1.1,
                    label=f"{NAMES[v]}: " + style.dec(f"{t[best]:.2f}") + f" s {'com' if lang == 'pt' else 'at'} {p[best]}")
        ax.set_xlim(0, 134)
        ax.set_xticks([1, 16, 32, 48, 64, 96, 128])
        ax.set_ylim(0, 78)
        ax.set_yticks([0, 16, 32, 48, 64])
        ax.set_title(title[lang], loc="left", pad=2)
        ax.set_ylabel({"en": "Speedup", "pt": "Aceleração"}[lang])
        style.grid(ax, axis="both")
        # A64FX: the empty corner is upper right (above the oversubscribed points)
        ax.legend(frameon=False, loc="upper right" if cores == 48 else "upper left",
                  handlelength=1.4, fontsize=style.LABEL_PT,
                  labelspacing=0.2, borderaxespad=0.2)
    axes[1].set_xlabel({"en": "OpenMP threads", "pt": "Threads OpenMP"}[lang])
    style.save(fig, out / "fig_v2_scaling.pdf")

# ------------------------------------------------------------------ figure: perf metrics
# Top: perf stat, instructions and cycles per pair (all cores added; the original's counters
# come from the profile of the original code, Annex C). Bottom: perf record at 48 threads.
ORIG_CYCLES, ORIG_INSTR = 650456439849, 216816275981   # results/raw profile of the original
PERF_ROWS = [("v0", 1), ("v1_4", 1), ("v1_9", 1), ("v1_4", 48), ("v1_9", 48)]
PERF_NAMES = {"v0": {"en": "Original", "pt": "Original"}, "v1_4": "V1.4", "v1_9": "V1.5"}


def perf_record_shares(log):
    """{binary: {symbol: percent}} from the perf report blocks of the final job."""
    shares = {}
    for line in open(log, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*([\d.]+)%\s+(md_\S+|\S+\.so\S*|\[kernel\S*\])\s+\[.\]\s+(\S+)", line)
        if m:
            if m.group(2).startswith("md_") and m.group(3) == "computeAccelerations":
                current = shares.setdefault(m.group(2), {})
            current[m.group(3)] = current.get(m.group(3), 0) + float(m.group(1))
    return shares


record = perf_record_shares(final_log)
write_csv("6_final_record.csv", ["binary", "force_loop_pct", "end_of_loop_wait_pct", "lock_wait_pct", "rest_pct"],
          [[b, f"{s['computeAccelerations']:.2f}",
            f"{s.get('gomp_team_barrier_wait_end', 0) + s.get('gomp_barrier_wait_end', 0):.2f}",
            f"{s.get('gomp_mutex_lock_slow', 0):.2f}",
            f"{100 - s['computeAccelerations'] - s.get('gomp_team_barrier_wait_end', 0) - s.get('gomp_barrier_wait_end', 0) - s.get('gomp_mutex_lock_slow', 0):.2f}"]
           for b, s in record.items()])

for lang, out in each_language():
    fig, (ax, bx) = style.plt.subplots(2, 1, figsize=(style.COLUMN_IN, 1.97), layout="constrained",
                                       gridspec_kw={"height_ratios": [2.6, 1]})
    labels, instr, cyc = [], [], []
    for v, t in PERF_ROWS:
        name = PERF_NAMES[v] if isinstance(PERF_NAMES[v], str) else PERF_NAMES[v][lang]
        labels.append(f"{name}, {t} thread" + ("s" if t > 1 else ""))
        c, i = (ORIG_CYCLES, ORIG_INSTR) if v == "v0" else (perf[(v, t)]["cycles"], perf[(v, t)]["instructions"])
        instr.append(i / PAIRS)
        cyc.append(c / PAIRS)
    # Points, not bars, on the log scale (a bar's length means nothing there). On a log scale
    # the gap between the two points is cycles / instructions = 1 / IPC.
    for y, (i, c) in enumerate(zip(instr, cyc)):
        ax.plot([i, c], [y, y], color=BAR_LIGHT, linewidth=2.0, solid_capstyle="butt", zorder=1)
        ax.plot(i, y, "o", color=SERIES[0], markersize=4.5, zorder=2,
                label={"en": "instructions", "pt": "instruções"}[lang] if y == 0 else None)
        ax.plot(c, y, "s", color=SERIES[1], markersize=4.5, zorder=2,
                label={"en": "cycles", "pt": "ciclos"}[lang] if y == 0 else None)
        ax.text(i / 1.15, y, style.dec(f"{i:.1f}"), ha="right", va="center", fontsize=style.LABEL_PT)
        ax.text(c * 1.15, y, style.dec(f"{c:.1f}"), ha="left", va="center", fontsize=style.LABEL_PT)
        ax.text(0.995, y, style.dec(f"{i / c:.2f}"), transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=style.LABEL_PT)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.axhline(2.5, color=BASELINE, linewidth=0.5, linestyle=":")
    ax.set_xscale("log")
    ax.set_xlim(3, 1500)
    ax.set_xticks([5, 10, 20, 50, 100, 200])
    ax.set_xticklabels(["5", "10", "20", "50", "100", "200"])
    ax.xaxis.set_minor_locator(style.plt.NullLocator())
    ax.tick_params(axis="y", length=0)
    style.grid(ax)
    ax.set_title({"en": "perf stat, per pair (log scale)",
                  "pt": "perf stat, por par (escala log.)"}[lang], loc="left", pad=2)
    ax.set_xlabel({"en": "Instructions / cycles per pair",
                   "pt": "Instruções / ciclos por par"}[lang],
                  fontsize=style.LABEL_PT, labelpad=1)
    # the right-hand column of numbers is instructions per cycle: name it under the column
    ax.text(0.995, -0.03, {"en": "instr./cycle", "pt": "instr./ciclo"}[lang], transform=ax.transAxes,
            ha="right", va="top", fontsize=style.LABEL_PT)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.99), ncol=2,
              fontsize=style.LABEL_PT, handlelength=1.0, columnspacing=0.8, borderaxespad=0)

    parts = [("computeAccelerations", {"en": "force loop", "pt": "ciclo das forças"}, SERIES[0]),
             (("gomp_team_barrier_wait_end", "gomp_barrier_wait_end"),
              {"en": "wait at end of loop", "pt": "espera no fim do ciclo"}, SERIES[1]),
             ("gomp_mutex_lock_slow", {"en": "wait for lock", "pt": "espera pelo trinco"}, SERIES[3])]
    bins = [("md_v1_4", "V1.4"), ("md_v1_9", "V1.5")]
    for y, (b, name) in enumerate(bins):
        left = 0
        for keys, label, color in parts:
            keys = keys if isinstance(keys, tuple) else (keys,)
            w = sum(record[b].get(k, 0) for k in keys)
            bx.barh(y, w, left=left, height=0.6, color=color, label=label[lang] if y == 0 else None)
            if w > 4:
                txt = style.dec(f"{w:.1f}")
                bx.text(left + w / 2, y, txt, ha="center", va="center",
                        fontsize=style.LABEL_PT, color="white" if w > 20 else "black")
            left += w
    bx.set_yticks(range(len(bins)))
    bx.set_yticklabels([n for _, n in bins])
    bx.invert_yaxis()
    bx.set_xlim(0, 100)
    bx.set_xticks([])
    for side in ("bottom", "top", "right"):
        bx.spines[side].set_visible(False)
    bx.tick_params(axis="y", length=0)
    bx.set_title({"en": "perf record, 48 threads: share of samples (%)",
                  "pt": "perf record, 48 threads: parte das amostras (%)"}[lang], loc="left", pad=2)
    bx.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=style.LABEL_PT,
              handlelength=1.0, columnspacing=0.8, borderaxespad=0)
    style.save(fig, out / "fig_v2_perf.pdf")

# ------------------------------------------------------------------ copy to the report
REPORT = ROOT / "docs" / "figures"
for lang, folder in LANGS.items():
    dest = REPORT / lang
    dest.mkdir(parents=True, exist_ok=True)
    for name in REPORT_FIGURES:
        (dest / name).write_bytes((folder / name).read_bytes())
print("copied", ", ".join(REPORT_FIGURES), "to", REPORT, "(en/, pt/)")
for row in overhead:
    if row[2] in (16, 32, 48, 64, 96, 128):
        print("overhead", row)
