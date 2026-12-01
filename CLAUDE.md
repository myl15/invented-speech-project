# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research project (BYU CS401R) on emergent acoustic communication: a speaker agent sees a target object (shape × color × size, 48 objects) and emits `msg_len` discrete tokens; those tokens are rendered to audio by a formant synthesizer; a listener hears only the waveform and picks the target among `n_candidates` objects. The question is whether a compositional, generalizable language emerges. `README.md` holds the training objectives (with the math) and a dated research log of experiments and findings. Keep the log up to date when new experiments are run.

## Environment and commands

Managed with `uv` (Python 3.14, see `.python-version`). `pyproject.toml` restricts `[tool.uv] environments` to linux x86_64, macOS arm64 and Windows x86_64; re-run `uv lock` after changing that list. On Windows, PowerShell does not expand globs like `runs/split_seed*` for Python scripts (use Git Bash or `(Get-ChildItem ...).FullName`). Manim deps live in the optional `slides` dependency group, so a plain `uv sync` removes them. Use `uv sync --group slides` when working on the presentation.

There is no test suite or linter configured.

```bash
# Train every seed listed in a config (resumable; see below)
uv run python -m invented_speech_project.train --config configs/split.yaml
uv run python -m invented_speech_project.train --config configs/split.yaml --fresh   # wipe and retrain

# Quick accuracy + lexicon for one run
uv run python -m invented_speech_project.evaluate --run runs/split_seed0

# Structural / acoustic / generalization analysis over runs -> summary.json + figures
uv run python -m invented_speech_project.analyze runs/split_seed* --out runs/analysis/split

# Synthesizer demo + token inventory report
uv run python -m invented_speech_project.audio

# Visualization scripts (run from project root; figures default to runs/figures/)
uv run python notebooks/run_all.py runs/split --seed 3 --out runs/figures/split
uv run python notebooks/compare_conditions.py ...          # compares analyze.py output folders

# Explorer web page and slides data pipeline
uv run python notebooks/export_language.py runs/split_seed* runs/iterated_extended_seed*
uv run python notebooks/build_explorer_data.py             # writes explorer/data/
uv run python presentation/prepare_assets.py --seed 8      # see presentation/README.md
```

## Architecture

**Core package** (`src/invented_speech_project/`):

- `game.py`: `Game` enumerates every attribute combination as an object, holds the train/test split (`holdout_fraction`), and samples batches of target + distractors (`neighbor_weight` biases toward minimal-pair distractors).
- `audio.py`: a self-contained Klatt-style cascade formant synthesizer (`FormantSynthesizer`) with a fixed 9-token inventory (`a e i o u s sh h _`). `speak()` renders a token sequence.
- `channel.py`: `AcousticChannel` sits between speaker and listener. Synthesis is slow, so it pre-renders **every possible message** in `n_variants` jittered versions in parallel and caches the bank as `.npy` under `channel.cache_dir` (`runs/cache`), keyed by a hash of every setting that affects audio. At training time it looks up a random variant and adds white noise at `snr_db`. `channel.seed` is fixed across run seeds so all seeds hear the same bank.
- `models.py`: `Speaker` (autoregressive token policy over attributes), `LogMel` front end and `Listener` (audio encoder scoring candidates). The channel is non-differentiable, so the speaker trains with REINFORCE.
- `train.py`: the training loop and every experimental condition, switched on by config keys: blind-spot listeners (`blind_listeners`), listener resets (`listener_reset_every`), the imitation-only ceiling control (`speaker_objective: imitate` + `expert_tokens`), and iterated learning (`generation_every`, `imitation_fraction`, ...). `main()` loops over the config's `seeds` and writes each to `<out_dir>_seed<N>`.
- `evaluate.py` / `analyze.py`: greedy accuracy, lexicons, and the structure metrics (topsim symbolic and acoustic, posdis, bosdis, mutual information). `analyze.py` also defines the shared matplotlib style/colors that `notebooks/common.py` imports.

**Configs** (`configs/*.yaml`): `default.yaml` documents every option. Other configs use `extends: other.yaml` (a recursive dict merge in `train.load_config`) and change only a few keys. Most experiment configs extend `split.yaml` (20% held-out objects, 10 seeds). Each config's header comment explains the hypothesis it tests.

**Resume semantics** (important when editing configs or `train.py`): re-running a config skips finished seeds and resumes interrupted ones from the newest checkpoint, bit-identically. A run's saved `config.yaml` must match the new config except for keys in `_RESUME_SAFE` (e.g. `steps`, logging intervals), otherwise training aborts and asks for `--fresh`. Raising `train.steps` extends finished runs. When adding a new config option, add its "off" value to `_DEFAULTS` in `train.py` so older runs still compare equal and keep resuming.

**Run outputs** (`runs/`, gitignored): each `runs/<name>_seed<N>/` holds `config.yaml`, `checkpoint.pt` (final), `checkpoint_<step>.pt`, `metrics.jsonl`, `lexicon.jsonl` (every object's message every `lexicon_every` steps), and `generations.jsonl` for iterated runs. The notebooks, exporter, explorer, and slides all read from these files.

**Downstream tooling**:

- `notebooks/`: standalone analysis/figure scripts (plain `.py`, not Jupyter) that share helpers in `common.py`.
- `notebooks/export_language.py` → `runs/exports/<run>/language.json` + shared clean `.wav` per message. This is the interchange format for `build_explorer_data.py` (→ `explorer/` static page with an MP3 audio sprite), `audio_clips.py`, `language_animation.py`, and `presentation/`.
- `presentation/`: Manim + manim-slides talk. The workflow is in `presentation/README.md`. Messages are keyed by token names joined with `-` (e.g. `i-u-s`), which also names the audio and spectrogram files.
