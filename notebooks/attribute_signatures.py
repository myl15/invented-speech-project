"""What does "red" sound like? The acoustic signature of every attribute value.

For each attribute value: the mean clean log-mel spectrogram of the messages of all objects
with that value, minus the mean over all objects. Red regions are louder than average for
that value, blue regions quieter; a value the language ignores is flat gray. Dotted lines
are token boundaries, so you can see which position carries the attribute.

    python notebooks/attribute_signatures.py runs/split_seed0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import (BLUES, DIVERGING, FIG_DIR, _clean_logmels, _messages, load_run, meanings_of,
                    save, spectrogram_axes)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("--checkpoint", default="checkpoint.pt")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = args.out or FIG_DIR / f"attribute_signatures_{args.run.name}.png"

    r = load_run(args.run, args.checkpoint)
    msgs = _messages(r.speaker, r.env)
    lm = _clean_logmels(r.channel, msgs).numpy()            # (n, mels, frames)
    grand = lm.mean(0)
    attrs = r.env.attributes
    M = meanings_of(attrs)
    ch = r.cfg["channel"]
    geom = dict(n_mels=lm.shape[1], n_frames=lm.shape[2], fs=r.channel.fs,
                seg_dur=ch.get("seg_dur", 0.12), msg_len=r.channel.msg_len)

    diffs = {(a, v): lm[M[:, a] == v].mean(0) - grand
             for a, vals in enumerate(attrs.values()) for v in range(len(vals))}
    vmax = max(np.abs(d).max() for d in diffs.values())
    ncols = max(len(v) for v in attrs.values())
    fig, axes = plt.subplots(len(attrs) + 1, ncols, squeeze=False, layout="constrained",
                             figsize=(2.7 * ncols + 1.2, 2.0 * (len(attrs) + 1) + 0.6))
    for ax in axes.flat:
        ax.set_visible(False)

    ax = axes[0, 0]
    ax.set_visible(True)
    im0 = ax.imshow(grand, origin="lower", aspect="auto", cmap=BLUES)
    spectrogram_axes(ax, **geom)
    ax.set_title("mean over all objects", loc="left", fontsize=10)
    ax.set_ylabel("Hz")
    # Colourbar in the (empty) neighbouring cell so column widths stay equal.
    holder = axes[0, 1]
    holder.set_visible(True)
    holder.axis("off")
    fig.colorbar(im0, cax=holder.inset_axes([0.0, 0.0, 0.06, 1.0]), label="normalised log power")

    for a, (name, vals) in enumerate(attrs.items()):
        for v, val in enumerate(vals):
            ax = axes[a + 1, v]
            ax.set_visible(True)
            im = ax.imshow(diffs[a, v], origin="lower", aspect="auto", cmap=DIVERGING,
                           vmin=-vmax, vmax=vmax)
            spectrogram_axes(ax, **geom, labels=(v == 0 or a == len(attrs) - 1))
            if v != 0:
                ax.set_yticklabels([])
            n_obj = int((M[:, a] == v).sum())
            ax.set_title(f"{name} = {val}  (n={n_obj})", loc="left", fontsize=10)
            if v == 0:
                ax.set_ylabel("Hz")
            if a == len(attrs) - 1:
                ax.set_xlabel("time (s)")
    fig.colorbar(im, ax=axes[1:, :].ravel().tolist(), label="difference from mean",
                 shrink=0.6)
    fig.suptitle(f"{r.name}: acoustic signature of each attribute value "
                 "(value mean minus overall mean)", x=0.01, ha="left")
    save(fig, out)
    plt.close(fig)

    # How strong is each attribute's signature? Mean absolute difference per position.
    seg = geom["n_frames"] / geom["msg_len"]
    print(f"\nmean |difference| by token position (larger = that position marks the attribute)")
    print(f"{'attribute':<12}" + "".join(f"{'pos ' + str(j + 1):>9}" for j in range(geom['msg_len'])))
    for a, name in enumerate(attrs):
        D = np.stack([np.abs(diffs[a, v]) for v in range(len(attrs[name]))]).mean(0)
        cells = [D[:, int(j * seg):int((j + 1) * seg)].mean() for j in range(geom["msg_len"])]
        print(f"{name:<12}" + "".join(f"{c:>9.3f}" for c in cells))


if __name__ == "__main__":
    main()
