"""Analyse trained runs: what kind of signalling system emerged, and how does it use sound?

    python -m invented_speech_project.analyze runs/default_seed* --out runs/analysis/default

For every run (final checkpoint.pt) it computes:

  Structure
    topsim_symbolic   Spearman corr. between meaning distance (# attributes that differ) and
                      edit distance between the token sequences.
    topsim_acoustic   Same, but message distance = Euclidean distance between the clean
                      log-mel spectrograms (averaged over the channel's jitter variants).
                      Does a similar meaning get a similar *sound*?
    *_p               Permutation-test p-value (messages shuffled across objects).
    posdis, bosdis    Positional / bag-of-symbols disentanglement (Chaabouni et al. 2020).
                      High posdis: each token position specialises in one attribute.
    mi_<attr>         I(message; attribute) / H(attribute): how much of the attribute the
                      whole message carries (1 = fully recoverable).
    distinct_msgs     Number of different messages over all objects (< n_objects = homonyms).

  Sound
    token usage vs. acoustic distinctiveness of each token; accuracy as SNR is lowered.

  Generalisation (if the run held objects out)
    test accuracy, and its relation to topsim across runs.

  Dynamics
    the structural metrics at every intermediate checkpoint_<step>.pt.

Outputs: summary.json and figures in --out, plus per-run spectrogram gallery and lexicon
(and .wav files with --wav).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.io import wavfile  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from invented_speech_project import evaluate  # noqa: E402
from invented_speech_project.audio import FormantSynthesizer  # noqa: E402
from invented_speech_project.game import Game  # noqa: E402
from invented_speech_project.models import LogMel, tokens_to_index  # noqa: E402
from invented_speech_project.train import build  # noqa: E402

# Categorical slots in fixed order (one per run), recessive ink/grid, one-hue sequential ramp.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f0efec", "#9ec5f4", "#5598e7", "#256abf", "#0d366b"])
SNRS = [None, 30, 20, 10, 5, 0, -5, -10]


def run_style(k: int) -> dict:
    """Line style for the k-th run. The 8 colours repeat beyond 8 runs; each further cycle
    switches to a dashed line and a different marker, so runs stay distinguishable."""
    cycle = k // len(SERIES)
    return {"color": SERIES[k % len(SERIES)], "ls": ["-", "--", ":"][cycle % 3],
            "marker": ["o", "s", "^"][cycle % 3]}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 10, "axes.titlesize": 11, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6,
})


# ==========================================================================
# Metrics (pure functions of meanings and messages)
# ==========================================================================

def _H(x) -> float:
    """Entropy in bits of the empirical distribution of rows of x (uniform over objects)."""
    x = np.asarray(x).reshape(len(x), -1)
    _, counts = np.unique(x, axis=0, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def _MI(x, y) -> float:
    return _H(x) + _H(y) - _H(np.column_stack([x, y]))


def _edit_distance(a, b) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def meaning_distances(meanings: np.ndarray) -> np.ndarray:
    """(n, n) number of attributes on which two objects differ."""
    return (meanings[:, None, :] != meanings[None, :, :]).sum(-1)


def symbolic_distances(msgs: np.ndarray) -> np.ndarray:
    n = len(msgs)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = _edit_distance(msgs[i].tolist(), msgs[j].tolist())
    return D


def topsim(meaning_D: np.ndarray, msg_D: np.ndarray, n_perm: int = 1000,
           rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    """(topsim, permutation p-value, 95th percentile of the null)."""
    rng = rng or np.random.default_rng(0)
    iu = np.triu_indices(len(msg_D), 1)
    m = meaning_D[iu]
    if np.ptp(msg_D[iu]) == 0:
        return float("nan"), float("nan"), float("nan")
    obs = spearmanr(m, msg_D[iu]).statistic
    null = []
    for _ in range(n_perm):
        p = rng.permutation(len(msg_D))
        null.append(spearmanr(m, msg_D[p][:, p][iu]).statistic)
    null = np.asarray(null)
    return float(obs), float((1 + (null >= obs).sum()) / (1 + n_perm)), float(np.quantile(null, 0.95))


def _gap_score(features: np.ndarray, meanings: np.ndarray) -> float:
    """Mean over features with H>0 of (top MI - second MI) / H(feature)."""
    scores = []
    for f in features.T:
        h = _H(f)
        if h == 0:
            continue
        mis = sorted((_MI(f, meanings[:, a]) for a in range(meanings.shape[1])), reverse=True)
        scores.append((mis[0] - (mis[1] if len(mis) > 1 else 0.0)) / h)
    return float(np.mean(scores)) if scores else 0.0


def posdis(meanings: np.ndarray, msgs: np.ndarray) -> float:
    return _gap_score(msgs, meanings)


def bosdis(meanings: np.ndarray, msgs: np.ndarray, vocab_size: int) -> float:
    counts = np.stack([(msgs == v).sum(1) for v in range(vocab_size)], axis=1)
    return _gap_score(counts, meanings)


def position_attribute_mi(meanings: np.ndarray, msgs: np.ndarray) -> np.ndarray:
    """(msg_len, n_attributes): I(token at position j; attribute a) / H(a)."""
    return np.array([[_MI(msgs[:, j], meanings[:, a]) / _H(meanings[:, a])
                      for a in range(meanings.shape[1])] for j in range(msgs.shape[1])])


# ==========================================================================
# Per-run analysis
# ==========================================================================

def _meanings(env) -> np.ndarray:
    vals = list(env.attributes.values())
    return np.array([[vals[a].index(v) for a, v in enumerate(o.values)] for o in env.objects])


@torch.no_grad()
def _messages(speaker, env) -> np.ndarray:
    speaker.eval()
    m = speaker(torch.from_numpy(env.features), greedy=True).tokens.numpy()
    speaker.train()
    return m


@torch.no_grad()
def _clean_logmels(channel, msgs: np.ndarray) -> torch.Tensor:
    """(n, n_mels, frames) log-mel of each message, averaged over the jitter variants,
    without the additive channel noise."""
    idx = tokens_to_index(torch.from_numpy(msgs), channel.vocab_size)
    audio = channel.bank[:, idx]                                    # (V, n, samples)
    lm = LogMel(fs=channel.fs)(audio.reshape(-1, audio.shape[-1]))
    return lm.reshape(audio.shape[0], len(msgs), *lm.shape[1:]).mean(0)


def _structure(meanings, msgs, vocab_size, meaning_D, n_perm, rng, logmels=None) -> dict:
    out = {}
    out["topsim_symbolic"], out["topsim_symbolic_p"], out["topsim_symbolic_null95"] = topsim(
        meaning_D, symbolic_distances(msgs), n_perm, rng)
    if logmels is not None:
        flat = logmels.reshape(len(msgs), -1)
        out["topsim_acoustic"], out["topsim_acoustic_p"], out["topsim_acoustic_null95"] = topsim(
            meaning_D, torch.cdist(flat, flat).numpy(), n_perm, rng)
    out["posdis"] = posdis(meanings, msgs)
    out["bosdis"] = bosdis(meanings, msgs, vocab_size)
    shuffled = [msgs[rng.permutation(len(msgs))] for _ in range(100)]
    out["posdis_null"] = float(np.mean([posdis(meanings, s) for s in shuffled]))
    out["bosdis_null"] = float(np.mean([bosdis(meanings, s, vocab_size) for s in shuffled]))
    out["distinct_msgs"] = int(len({tuple(m) for m in msgs.tolist()}))
    return out


def analyze_run(run_dir: Path, out_dir: Path, n_perm: int, eval_batches: int,
                write_wav: bool) -> dict:
    ckpt = torch.load(run_dir / "checkpoint.pt", weights_only=False)
    cfg = ckpt["config"]
    env, channel, speaker, listener = build(cfg)
    speaker.load_state_dict(ckpt["speaker"])
    listener.load_state_dict(ckpt["listener"])
    rng = np.random.default_rng(0)
    attrs = list(env.attributes)
    meanings = _meanings(env)
    meaning_D = meaning_distances(meanings)
    msgs = _messages(speaker, env)
    logmels = _clean_logmels(channel, msgs)

    res = {"run": run_dir.name, "seed": cfg["seed"], "attributes": attrs,
           "tokens": channel.tokens, "train_snr_db": cfg["channel"].get("snr_db")}
    res.update(_structure(meanings, msgs, channel.vocab_size, meaning_D, n_perm, rng, logmels))
    res["position_mi"] = position_attribute_mi(meanings, msgs).tolist()
    for a, name in enumerate(attrs):
        res[f"mi_{name}"] = _MI(msgs, meanings[:, a]) / _H(meanings[:, a])
    res["token_counts"] = np.bincount(msgs.ravel(), minlength=channel.vocab_size).tolist()
    res["train_acc"] = evaluate.accuracy(speaker, listener, env, channel, "train", eval_batches)
    res["test_acc"] = evaluate.accuracy(speaker, listener, env, channel, "test", eval_batches)
    # Fixed benchmark games, identical for every condition (same objects and split; the
    # listener scores any number of candidates). "minimal" = each scene is a centre object
    # plus three of its minimal pairs, with the target picked at random among the four, so
    # most distractors differ from the target in one attribute and only a full encoding
    # gets near 100%.
    g = {**cfg["game"], "n_candidates": 4}
    for name, w in [("standard", 1.0), ("minimal", 1e9)]:
        bench = Game(seed=cfg["seed"], **{**g, "neighbor_weight": w})
        res[f"acc_{name}"] = evaluate.accuracy(speaker, listener, bench, channel, "train",
                                               eval_batches)
        res[f"test_acc_{name}"] = evaluate.accuracy(speaker, listener, bench, channel, "test",
                                                    eval_batches)

    # Robustness: same trained pair, noisier channel at evaluation time.
    train_snr = channel.snr_db
    res["snr_curve"] = []
    for snr in SNRS:
        channel.snr_db = snr
        res["snr_curve"].append(
            [snr, evaluate.accuracy(speaker, listener, env, channel, "train", eval_batches)])
    channel.snr_db = train_snr

    # Dynamics over intermediate checkpoints.
    res["dynamics"] = []
    steps = sorted((int(m.group(1)), p) for p in run_dir.glob("checkpoint_*.pt")
                   if (m := re.fullmatch(r"checkpoint_(\d+)\.pt", p.name)))
    for step, path in steps:
        c = torch.load(path, weights_only=False)
        speaker.load_state_dict(c["speaker"])
        listener.load_state_dict(c["listener"])
        m = _messages(speaker, env)
        d = _structure(meanings, m, channel.vocab_size, meaning_D, n_perm // 5, rng,
                       _clean_logmels(channel, m))
        d["step"] = step
        d["train_acc"] = evaluate.accuracy(speaker, listener, env, channel, "train", eval_batches)
        res["dynamics"].append(d)

    # Per-run artefacts: lexicon, spectrogram gallery, audio.
    run_out = out_dir / run_dir.name
    run_out.mkdir(parents=True, exist_ok=True)
    test = set(env.test_ids.tolist())
    names = [" ".join(channel.tokens[t] for t in m) for m in msgs]
    (run_out / "lexicon.txt").write_text("".join(
        f"{str(o):<28} {n:<14} {'test' if i in test else 'train'}\n"
        for i, (o, n) in enumerate(zip(env.objects, names))))
    _plot_gallery(env, logmels.numpy(), names, test, run_out / "spectrograms.png", run_dir.name)
    if write_wav:
        (run_out / "wav").mkdir(exist_ok=True)
        idx = tokens_to_index(torch.from_numpy(msgs), channel.vocab_size)
        for o, i in zip(env.objects, idx.tolist()):
            y = channel.bank[0, i].numpy()
            wavfile.write(run_out / "wav" / f"{str(o).replace(' ', '_')}.wav", channel.fs,
                          (np.clip(y, -1, 1) * 32767).astype(np.int16))
    return res


# ==========================================================================
# Figures
# ==========================================================================

def _label(fig, ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", color=INK)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def _plot_gallery(env, logmels, names, test, path, title):
    """Rows: combinations of every attribute except the second; columns: the second."""
    attrs = list(env.attributes.values())
    col_attr = 1 if len(attrs) > 1 else 0
    cols = attrs[col_attr]
    row_keys = sorted({tuple(v for a, v in enumerate(o.values) if a != col_attr)
                       for o in env.objects},
                      key=lambda k: [attrs[a].index(v) for a, v in
                                     zip([a for a in range(len(attrs)) if a != col_attr], k)])
    fig, axes = plt.subplots(len(row_keys), len(cols), squeeze=False,
                             figsize=(2.0 * len(cols) + 1.2, 1.15 * len(row_keys) + 0.8))
    lookup = {o.values: i for i, o in enumerate(env.objects)}
    for r, rk in enumerate(row_keys):
        for c, cv in enumerate(cols):
            vals = list(rk)
            vals.insert(col_attr, cv)
            i = lookup[tuple(vals)]
            ax = axes[r, c]
            ax.imshow(logmels[i], origin="lower", aspect="auto", cmap=BLUES)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(i in test)
                s.set_color(INK); s.set_linestyle("--")
            ax.set_title(names[i] + ("  (held out)" if i in test else ""), fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(" ".join(reversed(rk)), rotation=0, ha="right", va="center",
                              fontsize=9, color=INK2)
            if r == 0:
                ax.annotate(cv, (0.5, 1.45), xycoords="axes fraction", ha="center",
                            fontsize=10, color=INK, weight="bold")
    fig.suptitle(f"{title}: clean log-mel spectrogram of each object's message\n"
                 "(x: time, y: mel frequency, darker = louder; dashed frame = held out)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_training_curves(run_dirs, out):
    """One panel per measure, shared accuracy axis, one line per seed (same colour in every
    panel): training batches (sampled messages, as optimised), and the periodic evaluations
    on training objects and on held-out objects (greedy messages)."""
    runs = []
    for rd in run_dirs:
        recs = [json.loads(l) for l in open(rd / "metrics.jsonl")]
        cfg = torch.load(rd / "checkpoint.pt", weights_only=False)["config"]
        runs.append((rd.name, recs, cfg["game"].get("n_candidates", 4)))
    panels = [("acc", "Training batches (sampled messages)"),
              ("eval_train_acc", "Evaluation: training objects"),
              ("eval_test_acc", "Evaluation: held-out objects")]
    has = {key: any(key in r and not np.isnan(r[key]) for _, recs, _ in runs for r in recs)
           for key, _ in panels}
    panels = [p for p in panels if has[p[0]]]

    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.0), sharex=True,
                             sharey=True, squeeze=False, layout="constrained")
    for ax, (key, title) in zip(axes[0], panels):
        for k, (name, recs, n_cand) in enumerate(runs):
            pts = [(r["step"], r[key]) for r in recs if key in r and not np.isnan(r[key])]
            if pts:
                xs, ys = zip(*pts)
                st = run_style(k)
                ax.plot(xs, ys, color=st["color"], ls=st["ls"], label=name,
                        marker=st["marker"] if key != "acc" else None, markersize=4)
        chance = 1 / runs[0][2]
        ax.axhline(chance, color=INK2, lw=1, ls=":")
        ax.annotate("chance", (0, chance), xycoords=("axes fraction", "data"), xytext=(4, 4),
                    textcoords="offset points", color=INK2, fontsize=9)
        ax.set_ylim(0, 1)
        _label(fig, ax, title, "step")
    axes[0, 0].set_ylabel("accuracy")
    axes[0, -1].legend(loc="lower right", fontsize=8, ncols=2 if len(runs) > 8 else 1)
    fig.suptitle("Accuracy over training (evaluation uses each run's own game and greedy "
                 "messages)", x=0.01, ha="left", color=INK)
    fig.savefig(out, dpi=130); plt.close(fig)


def _plot_topsim(results, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(results))
    w = 0.36
    for j, (key, lab) in enumerate([("topsim_symbolic", "symbolic (edit distance)"),
                                    ("topsim_acoustic", "acoustic (log-mel distance)")]):
        xs = x + (j - 0.5) * w
        ax.bar(xs, [r[key] for r in results], w * 0.92, color=SERIES[j], label=lab)
        for xi, r in zip(xs, results):   # null 95th percentile per bar
            ax.hlines(r[f"{key}_null95"], xi - w * 0.46, xi + w * 0.46, color=INK, lw=1.5,
                      linestyles="--")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, [r["run"] for r in results], rotation=15)
    _label(fig, ax, "Topographic similarity (dashed: 95th pct. of shuffled-lexicon null)",
           None, "Spearman ρ")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def _plot_disentanglement(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    x = np.arange(len(results))
    for ax, key in zip(axes, ["posdis", "bosdis"]):
        ax.bar(x, [r[key] for r in results], 0.55, color=SERIES[0], label="trained")
        ax.hlines([r[f"{key}_null"] for r in results], x - 0.3, x + 0.3, color=INK, lw=1.5,
                  linestyles="--", label="shuffled lexicon")
        ax.set_xticks(x, [r["run"] for r in results], rotation=15)
        _label(fig, ax, key)
    axes[0].set_ylabel("score (0-1)")
    axes[1].legend(loc="upper right")
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def _plot_position_mi(results, out):
    n = len(results)
    ncols = min(n, 5)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols + 1.2, 3.0 * nrows + 0.4),
                             squeeze=False, layout="constrained")
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for k, (ax, r) in enumerate(zip(axes.flat, results)):
        M = np.array(r["position_mi"])
        im = ax.imshow(M, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(M.shape[1]), r["attributes"])
        ax.set_yticks(range(M.shape[0]),
                      [f"pos {j + 1}" for j in range(M.shape[0])] if k % ncols == 0 else [])
        for (j, a), v in np.ndenumerate(M):
            ax.text(a, j, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color=SURFACE if v > 0.55 else INK)
        ax.set_title(r["run"], fontsize=10, color=INK)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="I(position; attribute) / H(attribute)")
    fig.suptitle("Which token position carries which attribute", x=0.01, ha="left", color=INK)
    fig.savefig(out, dpi=130); plt.close(fig)


def _plot_token_usage(results, distinct, tokens, out):
    usage = np.sum([r["token_counts"] for r in results], axis=0).astype(float)
    usage /= usage.sum()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.scatter(distinct, usage, s=60, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=3)
    for t, x, y in zip(tokens, distinct, usage):
        ax.annotate(t, (x, y), xytext=(6, 4), textcoords="offset points", color=INK)
    speech = [i for i, t in enumerate(tokens) if t != "_"]
    rho = spearmanr(np.asarray(distinct)[speech], usage[speech]).statistic
    _label(fig, ax, f"Token usage vs. acoustic distinctiveness\n"
                    f"Spearman ρ = {rho:.2f} over speech tokens (silence '_' excluded)",
           "mean spectral distance to the other speech tokens (dB)",
           "share of all tokens used (all runs)")
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)
    return float(rho)


def _plot_robustness(results, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    finite = [s for s in SNRS if s is not None]
    xpos = {s: i for i, s in enumerate([None] + finite)}
    for k, r in enumerate(results):
        xs = [xpos[s] for s, _ in r["snr_curve"]]
        st = run_style(k)
        ax.plot(xs, [a for _, a in r["snr_curve"]], marker=st["marker"], color=st["color"],
                ls=st["ls"], label=r["run"])
    ax.set_xticks(list(xpos.values()), ["clean"] + [f"{s}" for s in finite])
    train_snr = results[0]["train_snr_db"]
    if train_snr in xpos:
        ax.axvline(xpos[train_snr], color=INK2, lw=1, ls=":")
        ax.annotate("training SNR", (xpos[train_snr], 0.02), xytext=(4, 0),
                    textcoords="offset points", color=INK2, fontsize=9)
    ax.axhline(0.25, color=INK2, lw=1, ls=":")
    ax.set_ylim(0, 1)
    _label(fig, ax, "Accuracy as channel noise increases (evaluation only)", "SNR (dB)",
           "accuracy")
    ax.legend(loc="lower left", fontsize=8, ncols=2 if len(results) > 8 else 1)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def _plot_dynamics(results, out):
    keys = [("train_acc", "accuracy"), ("topsim_symbolic", "topsim (symbolic)"),
            ("topsim_acoustic", "topsim (acoustic)"), ("posdis", "posdis")]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.4))
    for ax, (key, lab) in zip(axes, keys):
        for k, r in enumerate(results):
            d = r["dynamics"]
            st = run_style(k)
            ax.plot([x["step"] for x in d], [x[key] for x in d], marker=st["marker"],
                    color=st["color"], ls=st["ls"], label=r["run"])
        _label(fig, ax, lab, "step")
    axes[-1].legend(loc="best", fontsize=8)
    fig.suptitle("Over training (intermediate checkpoints)", x=0.01, ha="left", color=INK)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def _plot_generalisation(results, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, key in zip(axes, ["topsim_symbolic", "posdis"]):
        for k, r in enumerate(results):
            st = run_style(k)
            ax.scatter(r[key], r["test_acc"], s=70, color=st["color"], marker=st["marker"],
                       edgecolor=SURFACE, linewidth=2, label=r["run"], zorder=3)
        _label(fig, ax, f"held-out accuracy vs {key}", key)
    axes[0].set_ylabel("held-out accuracy")
    axes[1].legend(loc="best", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


# ==========================================================================
# CLI
# ==========================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", type=Path, help="run directories (with checkpoint.pt)")
    p.add_argument("--out", type=Path, default=Path("runs/analysis"))
    p.add_argument("--n-perm", type=int, default=1000, help="permutations for topsim p-values")
    p.add_argument("--eval-batches", type=int, default=5)
    p.add_argument("--wav", action="store_true", help="also write each object's message as .wav")
    args = p.parse_args()
    run_dirs = sorted((d for d in args.runs if (d / "checkpoint.pt").exists()),
                      key=lambda d: [int(t) if t.isdigit() else t
                                     for t in re.split(r"(\d+)", str(d))])
    if not run_dirs:
        p.error("no run directory contains checkpoint.pt")
    args.out.mkdir(parents=True, exist_ok=True)

    inventories = {str(torch.load(rd / "checkpoint.pt", weights_only=False)["config"]["channel"]
                       .get("tokens")) for rd in run_dirs}
    if len(inventories) > 1:
        p.error("these runs use different token inventories; analyse each condition separately "
                "(compare them afterwards with notebooks/compare_conditions.py)")

    results = []
    for rd in run_dirs:
        print(f"analysing {rd} ...", flush=True)
        results.append(analyze_run(rd, args.out, args.n_perm, args.eval_batches, args.wav))

    cfg = torch.load(run_dirs[0] / "checkpoint.pt", weights_only=False)["config"]["channel"]
    synth = FormantSynthesizer(fs=cfg.get("fs", 16000), tokens=cfg.get("tokens"))
    tokens, D = synth.token_distance_matrix(seg_dur=cfg.get("seg_dur", 0.12))
    speech = [i for i, t in enumerate(tokens) if t != "_"]
    distinct = [float(np.mean([D[i, j] for j in speech if j != i])) for i in range(len(tokens))]

    _plot_training_curves(run_dirs, args.out / "training_curves.png")
    _plot_topsim(results, args.out / "topsim.png")
    _plot_disentanglement(results, args.out / "disentanglement.png")
    _plot_position_mi(results, args.out / "position_mi.png")
    usage_rho = _plot_token_usage(results, distinct, tokens, args.out / "token_usage.png")
    _plot_robustness(results, args.out / "robustness.png")
    if any(len(r["dynamics"]) > 1 for r in results):
        _plot_dynamics(results, args.out / "dynamics.png")
    if all(not np.isnan(r["test_acc"]) for r in results):
        _plot_generalisation(results, args.out / "generalisation.png")

    summary = {"runs": results, "token_distinctiveness": dict(zip(tokens, distinct)),
               "token_usage_vs_distinctiveness_rho": usage_rho}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    attrs = results[0]["attributes"]
    head = (f"{'run':<20}{'train':>7}{'test':>7}{'std':>7}{'minpair':>8}{'msgs':>6}"
            f"{'ts_sym':>8}{'p':>7}{'ts_ac':>8}"
            f"{'p':>7}{'posdis':>8}{'bosdis':>8}" + "".join(f"{'mi_' + a:>10}" for a in attrs))
    print("\n" + head)
    for r in results:
        print(f"{r['run']:<20}{r['train_acc']:>7.3f}{r['test_acc']:>7.3f}"
              f"{r['acc_standard']:>7.3f}{r['acc_minimal']:>8.3f}{r['distinct_msgs']:>6}"
              f"{r['topsim_symbolic']:>8.3f}{r['topsim_symbolic_p']:>7.3f}"
              f"{r['topsim_acoustic']:>8.3f}{r['topsim_acoustic_p']:>7.3f}"
              f"{r['posdis']:>8.3f}{r['bosdis']:>8.3f}"
              + "".join(f"{r['mi_' + a]:>10.3f}" for a in attrs))
    print(f"\nnull means: posdis {np.mean([r['posdis_null'] for r in results]):.3f}, "
          f"bosdis {np.mean([r['bosdis_null'] for r in results]):.3f}")
    print(f"token usage vs acoustic distinctiveness: Spearman ρ = {usage_rho:.2f}")
    print(f"wrote figures and summary.json to {args.out}")


if __name__ == "__main__":
    main()
