"""Collect everything the slides need into presentation/assets/ (no Manim required).

    python presentation/prepare_assets.py                    # uses SHOWCASE below
    python presentation/prepare_assets.py --seed 1           # another representative seed

Run notebooks/export_language.py on the runs first. Writes:

  assets/languages/<run>.json   copies of the exports the slides animate
  assets/results.json           mean / per-seed metrics per condition (runs/analysis/*)
  assets/iterated.json          one generation hand-over (teacher vs. student lexicon)
  assets/audio/*.wav            every message of the showcased languages, slowed for people
  assets/spectrograms/*.png     log spectrogram of each of those messages
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.signal import spectrogram  # noqa: E402

from export_language import load_language, render_message, write_wav  # noqa: E402
from invented_speech_project.analyze import BLUES  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
EXPORTS = ROOT / "runs/exports"
ANALYSIS = ROOT / "runs/analysis"

# Conditions in results.json, with their display names (RewardAttempts groups them).
CONDITIONS = {"split": "baseline (0/1 reward)", "logprob": "log-prob reward",
              "generalize": "blind-spot reward", "explore": "5x exploration bonus",
              "hard": "hard distractors", "bottleneck": "only 4 sounds",
              "resets": "listener resets", "split_long": "baseline, 2x longer",
              "iterated": "iterated, 4 generations",
              "iterated_extended": "iterated, 19 generations",
              "ceiling": "designed language"}
# Runs the slides animate (condition -> seed is set by --seed).
SHOWCASE = ["split", "split_long", "iterated_extended", "ceiling"]
SLOW = 1.6          # token duration multiplier for the audio people hear in the talk


def results() -> dict:
    out = {}
    for cond, label in CONDITIONS.items():
        path = ANALYSIS / cond / "summary.json"
        if not path.exists():
            print(f"  (no {path.relative_to(ROOT)}; {cond} left out of results.json)")
            continue
        runs = sorted(json.loads(path.read_text())["runs"], key=lambda r: r["seed"])
        keys = ["test_acc_standard", "test_acc_minimal", "acc_standard", "topsim_symbolic",
                "posdis", "bosdis", "distinct_msgs"]
        out[cond] = {"label": label, "seeds": [r["seed"] for r in runs],
                     **{k: [r[k] for r in runs] for k in keys},
                     **{f"{k}_mean": float(np.mean([r[k] for r in runs])) for k in keys}}
    return out


def handover(lang: dict, generation: int, shown_fraction: float = 0.6, seed: int = 0) -> dict:
    """Teacher = lexicon at the end of `generation`; student = first snapshot of the next.
    Which objects the student was shown is not logged per object, so a random 60% of the
    training objects stands in for it (the share is the real one)."""
    snaps = lang["snapshots"]
    teacher = [s for s in snaps if s["generation"] == generation][-1]
    student = [s for s in snaps if s["generation"] == generation + 1][0]
    rng = np.random.default_rng(seed)
    train = np.array(lang["train_ids"])
    shown = sorted(rng.permutation(train)[:round(shown_fraction * len(train))].tolist())
    rec = next(g for g in lang["generations"] if g["generation"] == generation + 1)
    return {"run": lang["run"], "generation": generation,
            "teacher_step": teacher["step"], "student_step": student["step"],
            "teacher": teacher["messages"], "student": student["messages"],
            "shown": shown, "train_ids": lang["train_ids"], "test_ids": lang["test_ids"],
            "logged": {k: rec[k] for k in rec if k.endswith("match")},
            "objects": lang["objects"], "meanings": lang["meanings"],
            "attributes": lang["attributes"], "tokens": lang["tokens"]}


def spectrogram_png(key: str, path: Path, seg_dur: float, fs: int):
    y = render_message(key, seg_dur, fs)
    f, t, S = spectrogram(y, fs=fs, nperseg=256, noverlap=224)
    fig, ax = plt.subplots(figsize=(4, 2.2))
    db = 10 * np.log10(S + 1e-12)
    ax.pcolormesh(t, f, db, cmap=BLUES, shading="auto", vmin=db.max() - 60, vmax=db.max())
    ax.set_ylim(0, 6000)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, dpi=150, transparent=True)
    plt.close(fig)


def thank_you(fs: int = 16000, stretch: float = 1.15) -> np.ndarray:
    """ "Thank you" (th-a-ng-k-y-u) from the same formant synthesizer, as hand-set keyframes.
    It uses sounds the agents never had (th, ng, k, y). Each entry is (time, changes); values
    are held until changed, and two entries at the same time make an abrupt change."""
    from invented_speech_project.audio import FormantSynthesizer
    K = [
        (0.00, dict(AV=0, AH=0, AF=0, FF=6500, BF=4000, F0=150, F1=500, F2=1500, F3=2500,
                    B1=80, B2=90)),
        (0.03, dict(AF=0.0035)),                                    # th: weak, flat hiss
        (0.13, dict(F1=400)),
        (0.15, dict(AF=0, F1=600, F2=1650)),
        (0.18, dict(AV=0.6, F1=720, F2=1720, F0=155)),             # a, as in "cat"
        (0.33, dict(F1=700, F2=1750, F0=145)),
        (0.38, dict(AV=0.35, F1=280, F2=2050, F3=2300, B1=160, B2=200)),   # ng
        (0.46, dict(AV=0.3, F0=135)),
        (0.48, dict(AV=0)),                                         # k: closure,
        (0.54, dict(FF=2600, BF=900, B1=80, B2=90)),
        (0.54, dict(AF=0.015)),                                     # burst,
        (0.555, dict()),
        (0.56, dict(AF=0, AH=0.9, F1=400, F2=2200, F3=2900)),      # aspiration
        (0.61, dict()),
        (0.62, dict(AH=0, AV=0.3, F1=280, F2=2300, F3=3000, F0=150)),     # y
        (0.66, dict(AV=1.0, F0=175)),
        (0.84, dict(AV=1.15, F1=300, F2=870, F3=2240, F0=150)),    # glide into u
        (1.02, dict(AV=1.1, F0=105)),
        (1.12, dict(AV=0, F0=95)),
        (1.20, dict()),
    ]
    cur, rows = {}, []
    for time, change in K:
        cur.update(change)
        rows.append((time * stretch, dict(cur)))
    keyframes = {"times": [time for time, _ in rows]}
    for name in rows[0][1]:
        keyframes[name] = [r[name] for _, r in rows]
    return FormantSynthesizer(fs=fs).synthesize(keyframes).astype(np.float32)


def thank_you_assets(fs: int = 16000):
    y = thank_you(fs) * 0.9
    write_wav(ASSETS / "audio" / "_thanks.wav", y, fs)
    f, t, S = spectrogram(y, fs=fs, nperseg=256, noverlap=224)
    db = 10 * np.log10(S + 1e-12)
    fig, ax = plt.subplots(figsize=(8, 2.2))
    ax.pcolormesh(t, f, db, cmap=BLUES, shading="auto", vmin=db.max() - 60, vmax=db.max())
    ax.set_xlim(0, len(y) / fs)
    ax.set_ylim(0, 6000)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(ASSETS / "spectrograms" / "_thanks.png", dpi=150, transparent=True)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seed", type=int, default=8, help="seed of the showcased runs")
    p.add_argument("--generation", type=int, default=10, help="hand-over shown in the slides")
    args = p.parse_args()

    for d in ["languages", "audio", "spectrograms"]:
        (ASSETS / d).mkdir(parents=True, exist_ok=True)

    langs = {}
    for cond in SHOWCASE:
        src = EXPORTS / f"{cond}_seed{args.seed}" / "language.json"
        if not src.exists():        # e.g. the ceiling has fewer seeds: use its first one
            others = sorted(EXPORTS.glob(f"{cond}_seed*/language.json"))
            if others:
                print(f"  {cond}: no seed {args.seed}, using {others[0].parent.name}")
                src = others[0]
        if not src.exists():
            print(f"  missing {src.relative_to(ROOT)}: run notebooks/export_language.py "
                  f"runs/{cond}_seed{args.seed}")
            continue
        shutil.copy(src, ASSETS / "languages" / f"{cond}.json")
        langs[cond] = load_language(src)
    print(f"languages: {sorted(langs)} (seed {args.seed})")

    (ASSETS / "results.json").write_text(json.dumps(results(), indent=1))
    print("wrote results.json")

    if "iterated_extended" in langs:
        h = handover(langs["iterated_extended"], args.generation)
        (ASSETS / "iterated.json").write_text(json.dumps(h))
        print(f"wrote iterated.json (generation {args.generation} -> {args.generation + 1})")

    keys = {k for lang in langs.values() for k in lang["snapshots"][-1]["messages"]}
    any_lang = next(iter(langs.values()))
    for k in sorted(keys):
        dest = ASSETS / "audio" / f"{k}.wav"
        if not dest.exists():
            write_wav(dest, render_message(k, any_lang["seg_dur"] * SLOW, any_lang["fs"]),
                      any_lang["fs"])
    print(f"audio: {len(keys)} messages (x{SLOW} slower than training)")

    for k in sorted(keys):          # one per final message, for the game slide
        dest = ASSETS / "spectrograms" / f"{k}.png"
        if not dest.exists():
            spectrogram_png(k, dest, any_lang["seg_dur"] * SLOW, any_lang["fs"])
    print(f"spectrograms in {(ASSETS / 'spectrograms').relative_to(ROOT)}")

    thank_you_assets(any_lang["fs"])
    print("wrote the thank-you sound and spectrogram (_thanks.wav / _thanks.png)")


if __name__ == "__main__":
    main()
