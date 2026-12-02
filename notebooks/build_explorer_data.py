"""Build the data and audio for the interactive language explorer (explorer/index.html).

    python notebooks/export_language.py runs/split_seed* runs/iterated_extended_seed* ...
    python notebooks/build_explorer_data.py                       # conditions in CONDITIONS
    python notebooks/build_explorer_data.py --conditions split iterated_extended split_long

Reads runs/exports/<condition>_seed*/language.json and writes explorer/data/:

    data.json         every included run's lexicon over training, compacted: each message is
                      an index into one shared list; plus metrics, evaluations, generations
    speech.mp3        every message once, at the speed the agents hear (an "audio sprite":
                      message k starts at lead + k * slot seconds)
    speech_slow.mp3   the same, each token 1.6x longer, which is easier for people to hear

Add a condition to the explorer by exporting its runs and listing it here or in --conditions
(with a label and one-line description in CONDITIONS, or it gets its folder name).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from export_language import load_language, render_message, write_wav

EXPORTS = Path("runs/exports")
OUT = Path("explorer/data")
CONDITIONS = {
    "split": ("Baseline", "Speaker and listener trained together by REINFORCE; 20% of objects "
                          "held out. 5,000 steps."),
    "split_long": ("Baseline, 10k steps", "The baseline trained as long as the 19-generation "
                                          "iterated runs (10,000 steps)."),
    "logprob": ("Log-prob reward", "Same as the baseline, but the speaker is rewarded with the "
                                   "listener's log-probability of the target, not 0/1."),
    "explore": ("More exploration", "Baseline with 5x the entropy bonus, to keep the speaker "
                                    "trying new messages."),
    "resets": ("Listener resets", "The listener is re-initialised every 1,000 steps, so the "
                                  "language has to be re-taught."),
    "hard": ("Hard distractors", "Distractors usually differ from the target in one attribute "
                                 "only."),
    "bottleneck": ("4-token bottleneck", "Only 4 sounds (i, u, s, h) instead of 9."),
    "generalize": ("Blind-spot reward", "Extra listeners that never see some training objects "
                                        "also reward the speaker. 5,000 steps."),
    "iterated": ("Iterated, 4 generations", "A new speaker and listener every 1,000 steps; the "
                                            "new speaker imitates 60% of the old language."),
    "iterated_extended": ("Iterated, 19 generations", "A new speaker and listener every 500 "
                                                      "steps, for 10,000 steps."),
    "ceiling": ("Designed language", "Control: the speaker imitates a hand-made compositional "
                                     "code (position 1 shape, 2 colour, 3 size)."),
}
SLOW = 1.6
LEAD = 0.15        # seconds before the first message (room for the mp3 encoder delay)


def sprite(keys: list[str], seg_dur: float, fs: int, path: Path) -> dict:
    """All messages in one mp3, message k at lead + k * slot seconds."""
    dur = len(render_message(keys[0], seg_dur, fs)) / fs
    slot = round(dur + 0.25, 3)
    track = np.zeros(int((LEAD + slot * len(keys) + 0.5) * fs), np.float32)
    for k, key in enumerate(keys):
        y = render_message(key, seg_dur, fs) * 0.9
        i0 = int(round((LEAD + k * slot) * fs))
        track[i0:i0 + len(y)] = y
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "s.wav"
        write_wav(wav, track, fs)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i",
                        str(wav), "-c:a", "libmp3lame", "-b:a", "64k", str(path)], check=True)
    return {"file": path.name, "lead": LEAD, "slot": slot, "dur": round(dur, 3)}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--exports", type=Path, default=EXPORTS)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()

    langs = {}
    conds = {}
    for cond in args.conditions:
        found = sorted(args.exports.glob(f"{cond}_seed*/language.json"),
                       key=lambda q: int(q.parent.name.rsplit("_seed", 1)[1]))
        if not found:
            print(f"  {cond}: no exports, left out")
            continue
        label, desc = CONDITIONS.get(cond, (cond.replace("_", " "), ""))
        conds[cond] = {"label": label, "description": desc, "runs": {}}
        for f in found:
            lang = load_language(f)
            langs[lang["run"]] = lang
            conds[cond]["runs"][str(lang["seed"])] = lang["run"]
        print(f"  {cond}: seeds {list(conds[cond]['runs'])}")

    ref = next(iter(langs.values()))
    for lang in langs.values():
        for k in ("objects", "meanings", "attributes"):
            if lang[k] != ref[k]:
                raise SystemExit(f"{lang['run']} has different {k}; build it separately")

    keys = sorted({m for l in langs.values() for s in l["snapshots"] for m in s["messages"]})
    index = {k: i for i, k in enumerate(keys)}
    runs = {}
    for name, lang in langs.items():
        snaps = lang["snapshots"]
        runs[name] = {
            "condition": lang["condition"], "seed": lang["seed"],
            "test_ids": lang["test_ids"], "steps_total": lang["steps_total"],
            "steps": [s["step"] for s in snaps],
            "generation": [s["generation"] for s in snaps],
            "distinct": [s["distinct"] for s in snaps],
            "topsim": [s["topsim"] for s in snaps],
            "posdis": [s["posdis"] for s in snaps],
            "messages": [[index[m] for m in s["messages"]] for s in snaps],
            "evals": [[e["step"], e["train_acc"], e["test_acc"]] for e in lang["evals"]],
            "generations": [[g["step"], g.get("unseen_match")] for g in lang["generations"]],
            "final": {k: lang["final"][k] for k in ("test_acc_standard", "test_acc_minimal",
                                                    "acc_standard", "topsim_symbolic",
                                                    "posdis", "distinct_msgs")
                      if lang["final"] and k in lang["final"]} or None,
        }

    args.out.mkdir(parents=True, exist_ok=True)
    tokens = sorted({t for k in keys for t in k.split("-")},
                    key=lambda t: ref["tokens"].index(t) if t in ref["tokens"] else 99)
    data = {
        "tokens": ref["tokens"], "attributes": ref["attributes"], "objects": ref["objects"],
        "meanings": ref["meanings"], "messages": keys, "conditions": conds, "runs": runs,
        "audio": {"normal": sprite(keys, ref["seg_dur"], ref["fs"], args.out / "speech.mp3"),
                  "slow": sprite(keys, ref["seg_dur"] * SLOW, ref["fs"],
                                 args.out / "speech_slow.mp3")},
    }
    (args.out / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    sizes = {f.name: f"{f.stat().st_size / 1e6:.1f} MB" for f in sorted(args.out.iterdir())}
    print(f"{len(runs)} runs, {len(keys)} distinct messages, tokens used {tokens}")
    print(f"wrote {args.out}: {sizes}")


if __name__ == "__main__":
    main()
