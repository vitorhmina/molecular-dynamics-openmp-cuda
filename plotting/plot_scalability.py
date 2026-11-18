#!/usr/bin/env python3
"""Generate strong-scaling charts and summary for the Deucalion MD experiment.

Typical use (from anywhere):
    python plotting/plot_scalability.py

Reads `results/raw/scalability/scalability_results.csv`; writes charts to `results/figures/` and
`results/data/scalability_summary.csv`. Requires pandas and matplotlib.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

LABELS = {'md_v1_1': 'V1.1', 'md_v1_2': 'V1.2', 'md_v1_3': 'V1.3'}
ORDER = ['md_v1_1', 'md_v1_2', 'md_v1_3']
THREADS = [1, 2, 4, 8, 12, 16, 24, 32, 48]
# The first scalability run (job 2238828) predates the renumbering of the versions and used
# these binary names; they are translated so old and new CSVs give the same labels.
OLD_NAMES = {'md_v11': 'md_v1_1', 'md_a': 'md_v1_2', 'md_v12': 'md_v1_3'}


def aggregate(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df['version'] = df['version'].replace(OLD_NAMES)
    expected_columns = {'version', 'threads', 'rep', 'time_ms'}
    if set(df.columns) != expected_columns:
        raise ValueError(f'Unexpected CSV columns: {list(df.columns)}')
    if df.isna().any().any():
        raise ValueError('Missing values in the input CSV')
    if df.duplicated(['version', 'threads', 'rep']).any():
        raise ValueError('Duplicate version/thread/repetition combinations')
    expected = {(v, t, r) for v in ORDER for t in THREADS for r in (1, 2, 3)}
    actual = set(df[['version', 'threads', 'rep']].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(f'Missing combinations: {expected - actual}; unexpected: {actual - expected}')
    if (df.time_ms <= 0).any():
        raise ValueError('All execution times must be positive')

    agg = df.groupby(['version', 'threads']).time_ms.agg(['mean', 'std', 'min', 'max']).reset_index()
    agg['time_s'] = agg['mean'] / 1000.0
    agg['std_s'] = agg['std'] / 1000.0
    reference = agg.loc[agg.threads == 1].set_index('version')['time_s']
    agg['speedup'] = agg.apply(lambda r: reference.loc[r['version']] / r['time_s'], axis=1)
    agg['efficiency_pct'] = 100.0 * agg['speedup'] / agg['threads']
    agg['label'] = agg.version.map(LABELS)
    return agg[['version', 'label', 'threads', 'time_s', 'std_s', 'min', 'max',
                'speedup', 'efficiency_pct']].sort_values(['version', 'threads'])


def charts(stats: pd.DataFrame, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9,
        'axes.titlesize': 11, 'axes.labelsize': 9,
        'legend.fontsize': 7.8, 'xtick.labelsize': 8,
        'ytick.labelsize': 8, 'savefig.dpi': 230,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
    })
    choices = [('execution_time', 'time_s', 'Mean execution time (s)', 'Execution time vs. threads'),
               ('speedup', 'speedup', 'Speedup  $T_1/T_p$', 'Strong scaling: speedup'),
               ('efficiency', 'efficiency_pct', 'Parallel efficiency (%)', 'Parallel efficiency')]
    for filename, field, ylabel, title in choices:
        fig, ax = plt.subplots(figsize=(4.8, 3.15))
        for v in ORDER:
            d = stats[stats.version == v].sort_values('threads')
            ax.plot(d.threads, d[field], '-o', label=LABELS[v], linewidth=1.8,
                    markersize=4.7)
        if filename == 'speedup':
            ax.plot(THREADS, THREADS, '--', color='0.48', linewidth=1.2, label='Ideal')
            ax.set_ylim(0, 50)
        elif filename == 'efficiency':
            ax.axhline(100, color='0.48', linestyle='--', linewidth=1.2, label='Ideal')
            ax.set_ylim(75, 103)
        else:
            ax.set_yscale('log')
            ax.set_ylim(1.4, 170)
        ax.set_xlim(0, 49)
        ax.set_xticks([1, 4, 8, 12, 16, 24, 32, 48])
        ax.set_xlabel('OpenMP threads')
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.legend(loc='best', frameon=False)
        fig.tight_layout(pad=1.15)
        for ext in ('pdf', 'png'):
            fig.savefig(folder / f'{filename}.{ext}', bbox_inches='tight', facecolor='white')
        plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent   # repo root
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=Path, default=root / 'results' / 'raw' / 'scalability' / 'scalability_results.csv')
    parser.add_argument('--out', type=Path, default=root / 'results' / 'figures')
    parser.add_argument('--summary', type=Path, default=root / 'results' / 'data' / 'scalability_summary.csv')
    args = parser.parse_args()
    summary = aggregate(args.csv)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False, float_format='%.6f')
    charts(summary, args.out)
    print('Validated 81 measurements; created', args.summary, 'and six chart files in', args.out)

if __name__ == '__main__':
    main()
