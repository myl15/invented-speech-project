"""Shared helpers for the visualisation scripts in notebooks/.

Run the scripts from the project root, e.g.
    python notebooks/attribute_acquisition.py runs/split_seed*
Figures go to runs/figures/ unless --out is given.
"""
from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch
import yaml
from matplotlib.colors import LinearSegmentedColormap

# Importing analyze also applies the shared matplotlib style (and the Agg backend).
from invented_speech_project.analyze import (  # noqa: F401
    BLUES, GRID, INK, INK2, SERIES, SURFACE, _H, _MI, _clean_logmels, _messages)
from invented_speech_project.audio import FormantSynthesizer
from invented_speech_project.game import Game
from invented_speech_project.models import Speaker
from invented_speech_project.train import build

FIG_DIR = Path("runs/figures")
SILENCE_GRAY = "#b9b8b2"
# Diverging blue <-> red with a neutral gray midpoint.
DIVERGING = LinearSegmentedColormap.from_list(
    "div", ["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f2a3a2", "#e34948", "#8a1c1b"])
# Attribute values that name a colour are drawn in (the palette's version of) that colour.
NAMED_COLORS = {"red": "#e34948", "green": "#008300", "blue": "#2a78d6", "yellow": "#eda100",
                "orange": "#eb6834", "purple": "#6250d6", "pink": "#e87ba4"}


def token_colors(tokens: list[str]) -> list[str]:
    """Speech tokens take the categorical slots in order; silence is neutral gray."""
    out, k = [], 0
    for t in tokens:
        if t == "_":
            out.append(SILENCE_GRAY)
        else:
            out.append(SERIES[k % len(SERIES)])
            k += 1
    return out


def value_colors(values: list[str]) -> list[str]:
    if all(v in NAMED_COLORS for v in values):
        return [NAMED_COLORS[v] for v in values]
    return SERIES[:len(values)]


def run_config(run_dir: Path) -> dict:
    p = Path(run_dir) / "config.yaml"
    if p.exists():
        return yaml.safe_load(p.read_text())
    return torch.load(Path(run_dir) / "checkpoint.pt", weights_only=False)["config"]


def meanings_of(attributes: dict) -> np.ndarray:
    """(n_objects, n_attributes) value indices, in the same order as Game.objects."""
    return np.array(list(itertools.product(*[range(len(v)) for v in attributes.values()])))


class Lexicon(NamedTuple):
    steps: np.ndarray        # (S,)
    messages: np.ndarray     # (S, n_objects, msg_len) token ids
    objects: list[str]
    attributes: dict
    tokens: list[str]
    train_ids: np.ndarray
    test_ids: np.ndarray

    @property
    def meanings(self) -> np.ndarray:
        return meanings_of(self.attributes)


def read_lexicon(run_dir: Path) -> Lexicon:
    """Every object's greedy message over training. Uses lexicon.jsonl when the run has one;
    otherwise rebuilds a coarse version from the intermediate checkpoints."""
    run_dir = Path(run_dir)
    path = run_dir / "lexicon.jsonl"
    if path.exists():
        lines = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        head, snaps = lines[0], lines[1:]
        return Lexicon(np.array([s["step"] for s in snaps]),
                       np.array([s["messages"] for s in snaps]), head["objects"],
                       head["attributes"], head["tokens"], np.array(head["train_ids"]),
                       np.array(head["test_ids"]))

    print(f"note: {run_dir} has no lexicon.jsonl; using its checkpoints (coarse)")
    cfg = run_config(run_dir)
    env = Game(seed=cfg["seed"], **cfg["game"])
    ch = cfg["channel"]
    tokens = FormantSynthesizer(fs=ch.get("fs", 16000), tokens=ch.get("tokens")).tokens
    speaker = Speaker(env.obs_dim, len(tokens), ch["msg_len"], **cfg["model"]["speaker"])
    ckpts = sorted((int(m.group(1)), p) for p in run_dir.glob("checkpoint_*.pt")
                   if (m := re.fullmatch(r"checkpoint_(\d+)\.pt", p.name)))
    steps, msgs = [], []
    for step, p in ckpts:
        speaker.load_state_dict(torch.load(p, weights_only=False)["speaker"])
        steps.append(step)
        msgs.append(_messages(speaker, env))
    return Lexicon(np.array(steps), np.array(msgs), [str(o) for o in env.objects],
                   env.attributes, tokens, env.train_ids, env.test_ids)


def load_run(run_dir: Path, checkpoint: str = "checkpoint.pt") -> SimpleNamespace:
    """Config, game, channel and trained agents of one run."""
    ckpt = torch.load(Path(run_dir) / checkpoint, weights_only=False)
    env, channel, speaker, listener = build(ckpt["config"])
    speaker.load_state_dict(ckpt["speaker"])
    listener.load_state_dict(ckpt["listener"])
    speaker.eval()
    listener.eval()
    return SimpleNamespace(cfg=ckpt["config"], env=env, channel=channel, speaker=speaker,
                           listener=listener, name=Path(run_dir).name)


def mel_center_hz(n_mels: int, fs: int, f_min: float = 50.0) -> np.ndarray:
    """Centre frequency of each LogMel band (matches models._mel_filterbank)."""
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    return mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(fs / 2), n_mels + 2))[1:-1]


def spectrogram_axes(ax, n_mels: int, n_frames: int, fs: int, seg_dur: float, msg_len: int,
                     hop_s: float = 0.010, labels: bool = True):
    """Hz ticks on the mel axis, seconds on the time axis, dotted token boundaries."""
    centers = mel_center_hz(n_mels, fs)
    ticks = [f for f in (250, 500, 1000, 2000, 4000) if centers[0] <= f <= centers[-1]]
    ax.set_yticks(np.interp(ticks, centers, np.arange(n_mels)),
                  [f"{f // 1000}k" if f >= 1000 else str(f) for f in ticks] if labels else [])
    tt = np.arange(0, n_frames * hop_s + 1e-9, 0.1)
    ax.set_xticks(tt / hop_s, [f"{t:.1f}" for t in tt] if labels else [])
    for k in range(1, msg_len):
        ax.axvline(k * seg_dur / hop_s, color=INK, lw=0.8, ls=":")
    ax.grid(False)


def save(fig, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    print(f"wrote {path}")
