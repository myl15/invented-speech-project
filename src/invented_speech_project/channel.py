"""The acoustic channel between speaker and listener.

The speaker emits token ids; the listener only ever receives the resulting waveform. To make
the acoustics matter (rather than being a fixed, memorisable code for each message):

  * every message is rendered in `n_variants` versions, each with its own random formant/f0
    jitter (FormantSynthesizer.speak(jitter=...)) and its own aspiration/frication noise;
  * every time a message is spoken, one variant is picked at random and white noise is added
    at `snr_db`.

Synthesis is slow (pure-Python filters, ~20 ms per message), so the variant bank is rendered
once in parallel and cached to disk as .npy, keyed by every setting that affects it.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from invented_speech_project.audio import FormantSynthesizer
from invented_speech_project.models import tokens_to_index

_SYNTH: FormantSynthesizer | None = None


def _init_worker(fs, tokens):
    global _SYNTH
    _SYNTH = FormantSynthesizer(fs=fs, tokens=tokens)


def _render_one(job):
    msg, seed, jitter, seg_dur = job
    _SYNTH.seed = seed                    # aspiration/frication noise for this rendering
    return _SYNTH.speak(list(msg), seg_dur=seg_dur, jitter=jitter, seed=seed).astype(np.float32)


class AcousticChannel:
    def __init__(self, msg_len: int, tokens: list[str] | None = None, fs: int = 16000,
                 seg_dur: float = 0.12, n_variants: int = 8, jitter: float = 0.03,
                 snr_db: float | None = 20.0, seed: int = 0,
                 cache_dir: str | os.PathLike = "runs/cache", workers: int | None = None):
        synth = FormantSynthesizer(fs=fs, tokens=tokens)
        self.tokens = synth.tokens
        self.vocab_size = len(self.tokens)
        self.msg_len = msg_len
        self.fs = fs
        self.snr_db = snr_db
        settings = dict(msg_len=msg_len, tokens=self.tokens, fs=fs, seg_dur=seg_dur,
                        n_variants=n_variants, jitter=jitter, seed=seed)
        key = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
        path = Path(cache_dir) / f"channel_{key}.npy"
        if path.exists():
            bank = np.load(path)
        else:
            bank = self._render_bank(settings, workers)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, bank)
            (path.with_suffix(".json")).write_text(json.dumps(settings, indent=2))
        self.bank = torch.from_numpy(bank)   # (n_variants, vocab_size**msg_len, n_samples)
        self.n_samples = self.bank.shape[-1]

    @staticmethod
    def _render_bank(s, workers):
        n_msgs = len(s["tokens"]) ** s["msg_len"]
        msgs = list(itertools.product(range(len(s["tokens"])), repeat=s["msg_len"]))
        jobs = [(m, s["seed"] * 1_000_003 + v * n_msgs + i, s["jitter"], s["seg_dur"])
                for v in range(s["n_variants"]) for i, m in enumerate(msgs)]
        print(f"rendering {len(jobs)} utterances for the channel bank (cached afterwards)...")
        with Pool(workers, initializer=_init_worker, initargs=(s["fs"], s["tokens"])) as pool:
            out = pool.map(_render_one, jobs, chunksize=64)
        return np.stack(out).reshape(s["n_variants"], n_msgs, -1)

    def __call__(self, tokens: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """(B, msg_len) token ids -> (B, n_samples) waveforms as heard by the listener.
        Not differentiable: the speaker is trained by policy gradient."""
        idx = tokens_to_index(tokens.cpu(), self.vocab_size)
        var = torch.randint(self.bank.shape[0], idx.shape, generator=generator)
        audio = self.bank[var, idx]
        if self.snr_db is not None:
            rms = audio.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-3)
            noise = torch.randn(audio.shape, generator=generator)
            audio = audio + noise * rms * 10 ** (-self.snr_db / 20)
        return audio.to(tokens.device)
