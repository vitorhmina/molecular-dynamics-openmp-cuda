"""Shared look for every figure: one IEEE column wide, Times at 7-8 pt, embedded fonts,
the same colours, bars, run dots and value labels."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

COLUMN_IN = 3.5                                    # \columnwidth of IEEEtran (two-column)
BAR, BAR_LIGHT, BASELINE = "#4C78A8", "#A8C3E0", "#9A9A9A"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # categorical, fixed order
MARKERS = ["o", "s", "^", "D"]                      # second encoding for black-and-white print
LABEL_PT = 7

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embedded TrueType (IEEE rejects Type 3)
})


def figure(height_in, rows=1, height_ratios=None):
    """A figure exactly one column wide; rows > 1 gives stacked panels sharing the x axis."""
    if rows == 1:
        return plt.subplots(figsize=(COLUMN_IN, height_in), layout="constrained")
    return plt.subplots(rows, 1, sharex=True, figsize=(COLUMN_IN, height_in), layout="constrained",
                        gridspec_kw={"height_ratios": height_ratios})


def grid(ax, axis="x"):
    ax.grid(axis=axis, alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)


def time_axis(ax, xlabel, log=True, xmax=2000):
    """Horizontal time axis; log scale when the original 325 s run shares the plot."""
    if log:
        ax.set_xscale("log")
        ax.set_xlim(1, xmax)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    else:
        ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", length=0)
    grid(ax)


DECIMAL_COMMA = False   # set to True while drawing the Portuguese copy of a figure


def dec(text):
    """A formatted number with the decimal mark of the current language (comma in pt-PT)."""
    return text.replace(".", ",") if DECIMAL_COMMA else text


def seconds(t):
    """Value label: 2 decimals below 10 s, 1 decimal below 100 s, none above."""
    return dec(f"{t:.2f} s" if t < 10 else f"{t:.1f} s" if t < 100 else f"{t:.0f} s")


def bars(ax, labels, runs, color=BAR, height=0.6, extra=None, log=True):
    """One horizontal bar per entry (mean), individual runs as dots, value label after the dots.
    `extra(mean)` returns optional text appended to the label, e.g. a speedup."""
    for y, v in enumerate(runs):
        m = sum(v) / len(v)
        ax.barh(y, m, height=height, color=color)
        if len(v) > 1:
            ax.plot(v, [y] * len(v), "k.", markersize=2)
        x = max(v) * (1.06 if log else 1.0) + (0 if log else 0.03)
        ax.text(x, y, " " + seconds(m) + (extra(m) if extra else ""), va="center", fontsize=LABEL_PT)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()


PNG_DIR = None   # set by make_figures.py: English figures are also saved there as PNG (README)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # no bbox_inches='tight': keeps the exact column width. No creation date, so rebuilding
    # the same data gives an identical file (no spurious git changes).
    fig.savefig(path, metadata={"CreationDate": None})
    if PNG_DIR is not None and path.parent.name == "en":
        PNG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(PNG_DIR / path.with_suffix(".png").name, dpi=200, facecolor="white",
                    metadata={"Software": None})
    plt.close(fig)
