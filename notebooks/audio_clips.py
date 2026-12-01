"""Listening clips: hear whether a language is compositional, and hear it develop.

    python notebooks/audio_clips.py runs/exports/split_seed1 runs/exports/iterated_extended_seed1
    python notebooks/audio_clips.py runs/split_seed1 --base "small red circle" --slow 2

Arguments are exports (notebooks/export_language.py) or run folders. For each run:

  minimal_pairs_<run>.wav     the final language, one attribute at a time: the base object,
                              then the objects that differ from it only in that attribute
                              (e.g. red / green / blue / yellow small circle). In a
                              compositional language only one part of the message changes.
  evolution_<run>.wav         the base object's message at --points evenly spaced moments of
                              training: hear random babble settle into a word.
  generations_<run>.wav       iterated-learning runs only: the base object's message at the
                              end of each generation (how the word drifts and stabilises).

With several runs, minimal_pairs_compare.wav plays every run's minimal pairs back to back.
Every .wav has a .txt cue sheet (start time, object, message, held-out or not) to present
from. --slow N renders each token N times longer than in training, which is easier for
people to hear (the agents heard the original speed, with noise; these clips are clean).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from export_language import load_language, render_message, write_wav

GAP_ITEM, GAP_GROUP, GAP_RUN = 0.45, 1.1, 2.0     # seconds of silence


class Clip:
    """Audio with a cue sheet."""

    def __init__(self, fs: int, title: str):
        self.fs, self.parts, self.cues, self.t = fs, [], [f"# {title}"], 0.0

    def silence(self, secs: float):
        self.parts.append(np.zeros(int(secs * self.fs), np.float32))
        self.t += secs

    def heading(self, text: str):
        self.cues.append(f"\n## {text}")

    def say(self, key: str, label: str, seg_dur: float):
        y = render_message(key, seg_dur, self.fs)
        self.cues.append(f"{self.t:7.2f}s  {label:<34} {key}")
        self.parts.append(y)
        self.t += len(y) / self.fs

    def extend(self, other: "Clip"):
        self.parts += other.parts
        self.cues += _shift(other.cues, self.t)
        self.t += other.t

    def write(self, path: Path):
        write_wav(path, np.concatenate(self.parts) if self.parts else np.zeros(1), self.fs)
        path.with_suffix(".txt").write_text("\n".join(self.cues) + "\n")
        print(f"wrote {path} ({self.t:.1f} s) + {path.with_suffix('.txt').name}")


def _shift(cues: list[str], dt: float) -> list[str]:
    out = []
    for c in cues:
        head, _, rest = c.partition("s  ")
        try:
            out.append(f"{float(head) + dt:7.2f}s  {rest}")
        except ValueError:
            out.append(c)
    return out


def _object_index(lang: dict, name: str) -> int:
    if name not in lang["objects"]:
        raise SystemExit(f"unknown object {name!r}; e.g. {lang['objects'][:3]}")
    return lang["objects"].index(name)


def _label(lang: dict, i: int) -> str:
    return lang["objects"][i] + ("  [held out]" if i in set(lang["test_ids"]) else "")


def minimal_pairs(lang: dict, base: int, seg_dur: float) -> Clip:
    final = lang["snapshots"][-1]["messages"]
    meanings = np.array(lang["meanings"])
    clip = Clip(lang["fs"], f"{lang['run']}: minimal pairs around '{lang['objects'][base]}' "
                            f"(final step {lang['snapshots'][-1]['step']})")
    for a, (attr, values) in enumerate(lang["attributes"].items()):
        clip.heading(f"vary {attr}")
        for v in range(len(values)):
            target = meanings[base].copy()
            target[a] = v
            i = int(np.flatnonzero((meanings == target).all(1))[0])
            clip.say(final[i], _label(lang, i), seg_dur)
            clip.silence(GAP_ITEM)
        clip.silence(GAP_GROUP - GAP_ITEM)
    return clip


def evolution(lang: dict, base: int, points: int, seg_dur: float) -> Clip:
    snaps = lang["snapshots"]
    idx = np.unique(np.linspace(0, len(snaps) - 1, points).round().astype(int))
    clip = Clip(lang["fs"], f"{lang['run']}: '{lang['objects'][base]}' over training")
    for k in idx:
        s = snaps[k]
        clip.say(s["messages"][base], f"step {s['step']} (generation {s['generation']})",
                 seg_dur)
        clip.silence(GAP_ITEM)
    return clip


def generations(lang: dict, base: int, seg_dur: float) -> Clip | None:
    snaps = lang["snapshots"]
    if not lang["generations"]:
        return None
    clip = Clip(lang["fs"], f"{lang['run']}: '{lang['objects'][base]}' at the end of each "
                            "generation")
    for g in range(max(s["generation"] for s in snaps) + 1):
        last = [s for s in snaps if s["generation"] == g][-1]
        clip.say(last["messages"][base], f"generation {g} (step {last['step']})", seg_dur)
        clip.silence(GAP_ITEM)
    return clip


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(__doc__.split("\n")[1:]))
    p.add_argument("runs", nargs="+", type=Path, help="exports or run folders")
    p.add_argument("--base", default="small red circle", help="object the clips centre on")
    p.add_argument("--points", type=int, default=12, help="moments in the evolution clip")
    p.add_argument("--slow", type=float, default=1.0, help="token duration multiplier")
    p.add_argument("--out", type=Path, default=Path("runs/media/clips"))
    args = p.parse_args()

    langs = [load_language(r) for r in args.runs]
    compare = None
    for lang in langs:
        base = _object_index(lang, args.base)
        seg = lang["seg_dur"] * args.slow
        mp = minimal_pairs(lang, base, seg)
        mp.write(args.out / f"minimal_pairs_{lang['run']}.wav")
        evolution(lang, base, args.points, seg).write(args.out / f"evolution_{lang['run']}.wav")
        if (g := generations(lang, base, seg)) is not None:
            g.write(args.out / f"generations_{lang['run']}.wav")
        if len(langs) > 1:
            if compare is None:
                compare = Clip(lang["fs"], "minimal pairs, run by run")
            else:
                compare.silence(GAP_RUN)
            compare.heading(f"=== {lang['run']}")
            compare.extend(mp)
    if compare is not None:
        compare.write(args.out / "minimal_pairs_compare.wav")


if __name__ == "__main__":
    main()
