"""In what order do the agents start encoding each attribute?

For every lexicon snapshot: I(message; attribute) / H(attribute) over the training objects,
i.e. the fraction of the attribute that is recoverable from the speaker's message
(1 = fully encoded, 0 = ignored).

    python notebooks/attribute_acquisition.py runs/split_seed*

Writes <out>.png (one panel per run) and <out>_mean.png (mean and range over runs), and
prints the first step at which each attribute crosses --threshold.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import FIG_DIR, INK2, SERIES, _H, _MI, read_lexicon, save


def acquisition_curves(lex) -> dict[str, np.ndarray]:
    M = lex.meanings[lex.train_ids]
    return {name: np.array([_MI(msgs[lex.train_ids], M[:, a]) / _H(M[:, a])
                            for msgs in lex.messages])
            for a, name in enumerate(lex.attributes)}


def first_crossing(steps, curve, threshold):
    idx = np.nonzero(curve >= threshold)[0]
    return int(steps[idx[0]]) if len(idx) else None


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=FIG_DIR / "attribute_acquisition.png")
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    data = [(rd.name, read_lexicon(rd)) for rd in sorted(args.runs)]
    attrs = list(data[0][1].attributes)
    color = {a: SERIES[i] for i, a in enumerate(attrs)}      # fixed per attribute
    curves = [(name, lex.steps, acquisition_curves(lex)) for name, lex in data]

    # One panel per run.
    ncols = min(len(curves), 3)
    nrows = math.ceil(len(curves) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.3 * nrows + 0.6),
                             squeeze=False, sharey=True, layout="constrained")
    for ax, (name, steps, cv) in zip(axes.flat, curves):
        for a in attrs:
            ax.plot(steps, cv[a], color=color[a], label=a)
        ax.axhline(args.threshold, color=INK2, lw=1, ls=":")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(name, loc="left")
        ax.set_xlabel("step")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of attribute encoded")
    for ax in list(axes.flat)[len(curves):]:
        ax.set_visible(False)
    axes.flat[0].legend(loc="upper left")
    fig.suptitle("When does each attribute get encoded?  I(message; attribute) / H(attribute)",
                 x=0.01, ha="left")
    save(fig, args.out)
    plt.close(fig)

    # Mean over runs, with min-max band (interpolated onto the first run's steps).
    grid = curves[0][1]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for a in attrs:
        Y = np.array([np.interp(grid, steps, cv[a]) for _, steps, cv in curves])
        ax.fill_between(grid, Y.min(0), Y.max(0), color=color[a], alpha=0.15, lw=0)
        ax.plot(grid, Y.mean(0), color=color[a], label=a)
        ax.annotate(a, (grid[-1], Y.mean(0)[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK2)
    ax.axhline(args.threshold, color=INK2, lw=1, ls=":")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("step")
    ax.set_ylabel("share of attribute encoded")
    ax.set_title(f"Attribute acquisition, mean over {len(curves)} runs (band: min-max)",
                 loc="left")
    ax.legend(loc="upper left")
    save(fig, args.out.with_name(args.out.stem + "_mean.png"))
    plt.close(fig)

    print(f"\nfirst step with share >= {args.threshold}:")
    print(f"{'run':<26}" + "".join(f"{a:>10}" for a in attrs))
    for name, steps, cv in curves:
        cells = [first_crossing(steps, cv[a], args.threshold) for a in attrs]
        print(f"{name:<26}" + "".join(f"{'never' if c is None else c:>10}" for c in cells))


if __name__ == "__main__":
    main()
