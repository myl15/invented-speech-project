"""Export how each run's language develops, for animations, audio clips, slides and the web page.

    python notebooks/export_language.py runs/split_seed1 runs/iterated_extended_seed1
    python notebooks/export_language.py runs/iterated_extended_seed* --out runs/exports

For every run this writes <out>/<run>/language.json:

    run, condition, seed, tokens, msg_len, seg_dur, fs
    attributes        {"shape": [...], "color": [...], "size": [...]}
    objects           ["small red circle", ...]          (Game order)
    meanings          [[shape, color, size] value indices per object]
    train_ids, test_ids
    snapshots         [{step, generation, messages: ["i-u-s", ...], distinct, topsim, posdis}]
                      every lexicon_every steps (lexicon.jsonl); messages are greedy, as
                      token names joined by "-" (the key of the object's .wav file)
    evals             [{step, train_acc, test_acc}]   periodic greedy evaluations (metrics.jsonl)
    generations       [{step, generation, shown_match, unseen_match, ...}]  iterated runs only
    final             this run's entry in runs/analysis/<condition>/summary.json, if present

and renders every message that ever appears to <out>/audio/<key>.wav once (clean: no jitter,
no noise; peak-normalised), so all runs that share token names share the audio files.
Other scripts load an export with load_language(path), which also accepts a run folder.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.stats import spearmanr

from common import read_lexicon, run_config
from invented_speech_project.analyze import meaning_distances, posdis, symbolic_distances
from invented_speech_project.audio import FormantSynthesizer

DEFAULT_OUT = Path("runs/exports")
SEP = "-"


def msg_key(tokens: list[str], ids) -> str:
    return SEP.join(tokens[int(i)] for i in ids)


def condition_of(run_name: str) -> tuple[str, int | None]:
    m = re.fullmatch(r"(.*)_seed(\d+)", run_name)
    return (m.group(1), int(m.group(2))) if m else (run_name, None)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _clean(x):
    """JSON-safe floats (NaN -> None)."""
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def build_language(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    cfg = run_config(run_dir)
    lex = read_lexicon(run_dir)
    condition, seed = condition_of(run_dir.name)
    meanings = lex.meanings
    meaning_D = meaning_distances(meanings)
    iu = np.triu_indices(len(meanings), 1)

    gens = _read_jsonl(run_dir / "generations.jsonl")
    gen_starts = [g["step"] for g in gens]

    snapshots = []
    for step, msgs in zip(lex.steps, lex.messages):
        msg_D = symbolic_distances(msgs)
        ts = (spearmanr(meaning_D[iu], msg_D[iu]).statistic
              if np.ptp(msg_D[iu]) > 0 else float("nan"))
        snapshots.append({
            "step": int(step),
            "generation": int(sum(s <= step for s in gen_starts)),
            "messages": [msg_key(lex.tokens, m) for m in msgs],
            "distinct": int(len({tuple(m) for m in msgs.tolist()})),
            "topsim": _clean(round(float(ts), 4)),
            "posdis": round(posdis(meanings, msgs), 4),
        })

    evals = [{"step": r["step"], "train_acc": _clean(r.get("eval_train_acc")),
              "test_acc": _clean(r.get("eval_test_acc"))}
             for r in _read_jsonl(run_dir / "metrics.jsonl") if "eval_train_acc" in r]

    final = None
    summary = Path("runs/analysis") / condition / "summary.json"
    if summary.exists():
        for r in json.loads(summary.read_text())["runs"]:
            if r["run"] == run_dir.name:
                final = {k: v for k, v in r.items() if not isinstance(v, (list, dict))}

    ch = cfg["channel"]
    return {
        "run": run_dir.name, "condition": condition, "seed": seed,
        "steps_total": cfg["train"]["steps"],
        "tokens": lex.tokens, "msg_len": int(lex.messages.shape[-1]),
        "seg_dur": ch.get("seg_dur", 0.12), "fs": ch.get("fs", 16000),
        "attributes": lex.attributes, "objects": lex.objects,
        "meanings": meanings.tolist(),
        "train_ids": lex.train_ids.tolist(), "test_ids": lex.test_ids.tolist(),
        "generation_every": cfg["train"].get("generation_every", 0),
        "snapshots": snapshots, "evals": evals, "generations": gens, "final": final,
    }


def load_language(path: Path) -> dict:
    """An export: a language.json, a folder containing one, or a run folder (exported on
    the fly, without audio)."""
    path = Path(path)
    if path.is_file():
        return json.loads(path.read_text())
    if (path / "language.json").exists():
        return json.loads((path / "language.json").read_text())
    if (path / "lexicon.jsonl").exists() or (path / "checkpoint.pt").exists():
        return build_language(path)
    raise FileNotFoundError(f"{path}: not an export or a run folder")


def render_message(key: str, seg_dur: float = 0.12, fs: int = 16000) -> np.ndarray:
    """Clean waveform of a message key such as "i-u-s" (token names from TOKEN_TABLE)."""
    synth = FormantSynthesizer(fs=fs)
    return synth.speak(key.split(SEP), seg_dur=seg_dur, jitter=0.0, seed=0).astype(np.float32)


def write_wav(path: Path, y: np.ndarray, fs: int = 16000):
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, fs, (np.clip(y, -1, 1) * 32767).astype(np.int16))


def render_audio(languages: list[dict], audio_dir: Path) -> int:
    """Render every message used by these exports that has no .wav yet. Returns how many."""
    todo = {}
    for lang in languages:
        for snap in lang["snapshots"]:
            for key in snap["messages"]:
                todo.setdefault(key, (lang["seg_dur"], lang["fs"]))
    new = 0
    for key, (seg_dur, fs) in sorted(todo.items()):
        path = audio_dir / f"{key}.wav"
        if not path.exists():
            write_wav(path, render_message(key, seg_dur, fs), fs)
            new += 1
    return new


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", type=Path, help="run folders (with lexicon.jsonl)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--no-audio", action="store_true", help="skip rendering .wav files")
    args = p.parse_args()

    langs = []
    for rd in args.runs:
        if not (rd / "lexicon.jsonl").exists() and not (rd / "checkpoint.pt").exists():
            print(f"skipping {rd}: no lexicon.jsonl or checkpoint.pt")
            continue
        lang = build_language(rd)
        dest = args.out / rd.name / "language.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(lang, separators=(",", ":")))
        last = lang["snapshots"][-1]
        print(f"wrote {dest}  ({len(lang['snapshots'])} snapshots, final step {last['step']}: "
              f"{last['distinct']} distinct, topsim {last['topsim']})")
        langs.append(lang)
    if langs and not args.no_audio:
        n = render_audio(langs, args.out / "audio")
        total = len(list((args.out / "audio").glob("*.wav")))
        print(f"audio: {n} new message(s) rendered, {total} in {args.out / 'audio'}")


if __name__ == "__main__":
    main()
