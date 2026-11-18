"""How does the listener hear the language? Its perceptual space, coloured by meaning.

Every object's message is played --per-object times through the noisy channel; the
listener's audio encoder turns each utterance into an embedding. The embeddings are
projected to 2-D with PCA, and the same projection is drawn once per attribute, coloured by
that attribute's value. Tight, separate colour clusters = the listener's perception is
organised by that attribute.

The panel titles give numbers that do not depend on the projection: nearest-centroid
decoding accuracy of the attribute from the full embedding (chance = 1 / number of values).
"new": each object is classified against centroids of the *other* objects, so only a
reusable, compositional signal counts. "seen": centroids include the object itself.
A big gap means the attribute is encoded only in combination with others (holistically).

    python notebooks/perceptual_space.py runs/split_seed0
    python notebooks/perceptual_space.py runs/split_seed0 --snr 0   # a noisier channel
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from common import FIG_DIR, SURFACE, _messages, load_run, meanings_of, save, value_colors


@torch.no_grad()
def embed(r, per_object: int, seed: int = 0):
    """(n_objects * per_object, embed_dim) embeddings and the object id of each row."""
    msgs = torch.from_numpy(_messages(r.speaker, r.env))
    gen = torch.Generator().manual_seed(seed)
    tokens = msgs.repeat(per_object, 1)
    obj = np.tile(np.arange(len(msgs)), per_object)
    E = torch.cat([r.listener.encode_audio(r.channel(chunk, gen))
                   for chunk in tokens.split(256)])
    return E.numpy(), obj


def centroid_accuracy(E, obj, labels, leave_object_out: bool = True) -> float:
    """Nearest-centroid decoding of `labels` from embeddings. With leave_object_out, an
    object's utterances are classified against centroids built from the *other* objects,
    so only a signal shared across objects (a reusable 'word') counts; this can fall below
    chance when an attribute is encoded only in combination with another attribute."""
    correct = 0
    for o in np.unique(obj):
        mask = obj == o
        cents, ids = [], []
        for v in np.unique(labels):
            sel = ((~mask) if leave_object_out else np.ones_like(mask)) & (labels == v)
            if sel.any():
                cents.append(E[sel].mean(0))
                ids.append(v)
        d = ((E[mask][:, None, :] - np.array(cents)[None]) ** 2).sum(-1)
        correct += (np.array(ids)[d.argmin(1)] == labels[mask]).sum()
    return correct / len(E)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("--checkpoint", default="checkpoint.pt")
    p.add_argument("--per-object", type=int, default=12, help="noisy utterances per object")
    p.add_argument("--snr", default="train",
                   help="channel SNR in dB, 'clean' for no noise, default: the training SNR")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = args.out or FIG_DIR / f"perceptual_space_{args.run.name}.png"

    r = load_run(args.run, args.checkpoint)
    if args.snr != "train":
        r.channel.snr_db = None if args.snr == "clean" else float(args.snr)
    E, obj = embed(r, args.per_object)
    Ec = E - E.mean(0)
    _, s, Vt = np.linalg.svd(Ec, full_matrices=False)
    P = Ec @ Vt[:2].T
    var = s ** 2 / (s ** 2).sum()
    attrs = r.env.attributes
    M = meanings_of(attrs)

    fig, axes = plt.subplots(1, len(attrs), figsize=(4.3 * len(attrs), 4.4), squeeze=False,
                             sharex=True, sharey=True, layout="constrained")
    rng = np.random.default_rng(0)
    draw = rng.permutation(len(P))      # random draw order so no value is always on top
    print(f"{'attribute':<12}{'decoding (new objects)':>24}{'(seen objects)':>16}{'chance':>9}")
    for ax, (a, (name, vals)) in zip(axes[0], enumerate(attrs.items())):
        labels = M[obj, a]
        cols = np.array(value_colors(vals))
        ax.scatter(P[draw, 0], P[draw, 1], s=16, c=cols[labels[draw]], alpha=0.75,
                   edgecolor=SURFACE, linewidth=0.4)
        for v, (val, c) in enumerate(zip(vals, cols)):
            ax.scatter([], [], s=30, color=c, label=val)
        acc = centroid_accuracy(E, obj, labels)
        acc_seen = centroid_accuracy(E, obj, labels, leave_object_out=False)
        ax.set_title(f"{name}: decoded {acc:.2f} new / {acc_seen:.2f} seen\n"
                     f"(chance {1 / len(vals):.2f})", loc="left", fontsize=10)
        ax.set_xlabel(f"PC1 ({100 * var[0]:.0f}% var.)")
        ax.legend(loc="best", fontsize=8, markerscale=1)
        print(f"{name:<12}{acc:>24.3f}{acc_seen:>16.3f}{1 / len(vals):>9.3f}")
    axes[0, 0].set_ylabel(f"PC2 ({100 * var[1]:.0f}% var.)")
    snr = r.channel.snr_db
    fig.suptitle(f"{r.name}: listener embeddings of {len(E)} noisy utterances "
                 f"({args.per_object} per object, SNR {'clean' if snr is None else f'{snr:g} dB'})",
                 x=0.01, ha="left")
    save(fig, out)
    plt.close(fig)


if __name__ == "__main__":
    main()
