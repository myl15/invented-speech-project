"""Compare experimental conditions (e.g. 4 vs 8 candidates vs hard distractors).

Reads the summary.json that analyze.py writes for each condition and plots one panel per
metric: a dot per seed, a black tick at the mean.

    python -m invented_speech_project.analyze runs/split_seed*        --out runs/analysis/split
    python -m invented_speech_project.analyze runs/candidates8_seed*  --out runs/analysis/candidates8
    python -m invented_speech_project.analyze runs/hard_seed*         --out runs/analysis/hard
    python notebooks/compare_conditions.py split=runs/analysis/split \\
        candidates8=runs/analysis/candidates8 hard=runs/analysis/hard

The accuracy panels use analyze.py's fixed benchmark games (4 random candidates; 4 minimal
pairs), so conditions trained on harder games are scored on the same test.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import FIG_DIR, INK, INK2, SERIES, SURFACE, save

METRICS = [
    ("acc_standard", "accuracy: standard game", 0.25),
    ("acc_minimal", "accuracy: minimal pairs", 0.25),
    ("test_acc_standard", "held-out objects: standard game", 0.25),
    ("test_acc_minimal", "held-out objects: minimal pairs", 0.25),
    ("topsim_symbolic", "topsim (symbolic)", 0.0),
    ("topsim_acoustic", "topsim (acoustic)", 0.0),
    ("posdis", "posdis", None),
    ("distinct_msgs", "distinct messages", None),
]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("conditions", nargs="+", help="NAME=ANALYSIS_DIR (with summary.json)")
    p.add_argument("--out", type=Path, default=FIG_DIR / "compare_conditions.png")
    args = p.parse_args()

    conds = []
    for c in args.conditions:
        name, _, d = c.partition("=")
        runs = json.loads((Path(d) / "summary.json").read_text())["runs"]
        conds.append((name, runs))
    attrs = conds[0][1][0]["attributes"]
    metrics = METRICS + [(f"mi_{a}", f"share of {a} encoded", None) for a in attrs]
    missing = {k for k, _, _ in metrics for _, runs in conds for r in runs if k not in r}
    if missing:
        print(f"note: no {sorted(missing)} in some summaries (re-run analyze.py to get them)")
    metrics = [m for m in metrics if any(m[0] in r for _, runs in conds for r in runs)]

    ncols = 4
    nrows = math.ceil(len(metrics) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.0 * nrows + 0.5),
                             squeeze=False, layout="constrained")
    rng = np.random.default_rng(0)
    x = np.arange(len(conds))
    table = {}
    for ax, (key, title, ref) in zip(axes.flat, metrics):
        for i, (name, runs) in enumerate(conds):
            vals = np.array([r.get(key, np.nan) for r in runs], dtype=float)
            vals = vals[~np.isnan(vals)]
            table[key, name] = vals
            if len(vals) == 0:
                continue
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=40, color=SERIES[0],
                       edgecolor=SURFACE, linewidth=1.5, zorder=3)
            ax.hlines(vals.mean(), i - 0.25, i + 0.25, color=INK, lw=2.5, zorder=4)
        if ref is not None:
            ax.axhline(ref, color=INK2, lw=1, ls=":")
        ax.set_xticks(x, [n for n, _ in conds], fontsize=9)
        ax.set_xlim(-0.6, len(conds) - 0.4)
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)
    fig.suptitle("Conditions compared (dots: seeds, black tick: mean, dotted: chance / zero)",
                 x=0.01, ha="left")
    save(fig, args.out)
    plt.close(fig)

    print(f"\n{'metric':<22}" + "".join(f"{n:>20}" for n, _ in conds))
    for key, _, _ in metrics:
        cells = []
        for name, _ in conds:
            v = table.get((key, name), np.array([]))
            cells.append(f"{v.mean():.3f} ± {v.std():.3f}" if len(v) else "-")
        print(f"{key:<22}" + "".join(f"{c:>20}" for c in cells))


if __name__ == "__main__":
    main()
