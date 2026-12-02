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
SHOWCASE = ["split", "iterated_extended", "ceiling"]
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


if __name__ == "__main__":
    main()
