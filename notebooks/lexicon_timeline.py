"""Watch the vocabulary form: every object's message over training.

One panel per token position: rows are objects (grouped by attribute), columns are lexicon
snapshots, colour is the token. Words crystallise into horizontal bands; a band that spans a
whole attribute group means that position names that attribute. The strip below shows the
share of objects whose message changed since the previous snapshot.

    python notebooks/lexicon_timeline.py runs/split_seed0
    python notebooks/lexicon_timeline.py runs/split_seed0 --sort color size shape
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from common import FIG_DIR, SERIES, SURFACE, _H, _MI, read_lexicon, save, token_colors


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("--sort", nargs="+", help="attribute sort order (default: most encoded first)")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = args.out or FIG_DIR / f"lexicon_timeline_{args.run.name}.png"

    lex = read_lexicon(args.run)
    attrs = list(lex.attributes)
    M = lex.meanings
    final = lex.messages[-1]
    if args.sort:
        order_attrs = [attrs.index(a) for a in args.sort]
    else:   # most-encoded attribute first, so the clearest bands are the outer grouping
        enc = [_MI(final, M[:, a]) / _H(M[:, a]) for a in range(len(attrs))]
        order_attrs = list(np.argsort(enc)[::-1])
    rows = np.lexsort([M[:, a] for a in reversed(order_attrs)])
    test = set(lex.test_ids.tolist())
    labels = [lex.objects[i] + ("  *" if i in test else "") for i in rows]

    S, n, L = lex.messages.shape
    V = len(lex.tokens)
    cmap = ListedColormap(token_colors(lex.tokens))
    fig = plt.figure(figsize=(2.6 * L + 2.4, 0.16 * n + 2.6), layout="constrained")
    gs = fig.add_gridspec(2, L, height_ratios=[0.16 * n, 1.1])
    top = M[rows, order_attrs[0]]
    bounds = np.nonzero(np.diff(top))[0] + 0.5            # between attribute groups
    for j in range(L):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(lex.messages[:, rows, j].T, cmap=cmap, vmin=-0.5, vmax=V - 0.5,
                  aspect="auto", interpolation="nearest",
                  extent=(-0.5, S - 0.5, n - 0.5, -0.5))
        for b in bounds:
            ax.axhline(b, color=SURFACE, lw=2)
        ax.grid(False)
        tick_idx = np.linspace(0, S - 1, min(S, 6)).round().astype(int)
        ax.set_xticks(tick_idx, [str(lex.steps[i]) for i in tick_idx], fontsize=8)
        ax.set_title(f"position {j + 1}", loc="left")
        if j == 0:
            ax.set_yticks(range(n), labels, fontsize=6.5)
        else:
            ax.set_yticks([])

    ax = fig.add_subplot(gs[1, :])
    changed = (lex.messages[1:] != lex.messages[:-1]).any(-1).mean(-1)
    ax.plot(lex.steps[1:], 100 * changed, color=SERIES[0], marker="o" if S <= 25 else None)
    ax.set_ylabel("% changed", fontsize=9)
    ax.set_xlabel("step")
    ax.set_ylim(0, 100)

    handles = [Patch(color=c, label=t) for t, c in zip(lex.tokens, token_colors(lex.tokens))]
    fig.legend(handles=handles, loc="outside right upper", title="token")
    sort_txt = " > ".join(attrs[a] for a in order_attrs)
    fig.suptitle(f"{args.run.name}: message of every object over training "
                 f"(rows sorted {sort_txt}; * = held out)", x=0.01, ha="left")
    save(fig, out)
    plt.close(fig)
    print(f"final step {lex.steps[-1]}: {len({tuple(m) for m in final.tolist()})} distinct "
          f"messages for {n} objects")


if __name__ == "__main__":
    main()
