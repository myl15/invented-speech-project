from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


class SpeakerOutput(NamedTuple):
    tokens: torch.Tensor      # (batch, msg_len) long: the sampled message
    log_probs: torch.Tensor   # (batch, msg_len): log pi(token_t | obs, tokens_<t)
    entropies: torch.Tensor   # (batch, msg_len): entropy of each step's distribution


class Speaker(nn.Module):
    """
    speaker: the speaker agent for the formant-synthesizer communication game.

    The speaker sees one object (a feature vector) and emits a message: a fixed-length
    sequence of discrete tokens. Each token is an integer in 0..vocab_size-1 that indexes
    the formant synthesizer's token inventory (FormantSynthesizer.tokens). The speaker
    never touches audio; the AcousticChannel turns tokens into (noisy) sound:

        channel = AcousticChannel(msg_len=3)               # 9 tokens: a e i o u s sh h _
        speaker = Speaker(obs_dim=..., vocab_size=channel.vocab_size, msg_len=3)
        out = speaker(obs)                                 # sample a message
        audio = channel(out.tokens)                        # (batch, n_samples) -> listener

    Action space: msg_len categorical choices, each over vocab_size tokens, made
    autoregressively (each choice is conditioned on the object and the tokens already
    emitted). The tokens are non-differentiable, so train with a policy-gradient method
    (REINFORCE, A2C, PPO...) using the listener's success as reward.
    """

    def __init__(self, obs_dim: int, vocab_size: int = 9, msg_len: int = 4,
                 hidden_dim: int = 128, embed_dim: int = 32):
        super().__init__()
        self.vocab_size = vocab_size
        self.msg_len = msg_len
        # Object -> initial hidden state.
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        # Embedding table has one extra row (index vocab_size) for the start symbol.
        self.embed = nn.Embedding(vocab_size + 1, embed_dim)
        self.cell = nn.GRUCell(embed_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, vocab_size)

    @property
    def _bos(self) -> int:
        return self.vocab_size

    def forward(self, obs: torch.Tensor, greedy: bool = False) -> SpeakerOutput:
        """Sample a message for each object in the batch (greedy=True: argmax, for evaluation).

        Sampling is always from the policy distribution, so the returned log_probs are the
        ones a policy-gradient loss needs. Gradients flow through log_probs and entropies.
        """
        h = self.encoder(obs)
        prev = torch.full((obs.shape[0],), self._bos, dtype=torch.long, device=obs.device)
        toks, lps, ents = [], [], []
        for _ in range(self.msg_len):
            h = self.cell(self.embed(prev), h)
            dist = Categorical(logits=self.out(h))
            tok = dist.probs.argmax(-1) if greedy else dist.sample()
            toks.append(tok)
            lps.append(dist.log_prob(tok))
            ents.append(dist.entropy())
            prev = tok
        return SpeakerOutput(torch.stack(toks, 1), torch.stack(lps, 1), torch.stack(ents, 1))

    def evaluate(self, obs: torch.Tensor, tokens: torch.Tensor) -> SpeakerOutput:
        """Log-probs and entropies of GIVEN messages under the current policy.

        Needed by PPO-style updates (ratio of new to old log-probs). Teacher-forced: the
        previous token at each step is taken from `tokens` instead of being sampled.
        """
        h = self.encoder(obs)
        bos = torch.full((obs.shape[0], 1), self._bos, dtype=torch.long, device=obs.device)
        prev_all = torch.cat([bos, tokens[:, :-1]], dim=1)
        lps, ents = [], []
        for t in range(self.msg_len):
            h = self.cell(self.embed(prev_all[:, t]), h)
            dist = Categorical(logits=self.out(h))
            lps.append(dist.log_prob(tokens[:, t]))
            ents.append(dist.entropy())
        return SpeakerOutput(tokens, torch.stack(lps, 1), torch.stack(ents, 1))


def tokens_to_index(tokens: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Messages -> row indices of FormantSynthesizer.render_all()'s table.

    Matches FormantSynthesizer.message_index: the first token is the most significant digit
    of a base-vocab_size number.
    """
    L = tokens.shape[1]
    weights = vocab_size ** torch.arange(L - 1, -1, -1, device=tokens.device)
    return (tokens * weights).sum(dim=1)


# ==========================================================================
# Listener: hears audio, picks one of the candidate objects
# ==========================================================================

def _mel_filterbank(n_mels: int, n_fft: int, fs: int, f_min: float, f_max: float) -> np.ndarray:
    """(n_mels, n_fft//2 + 1) triangular filters on the HTK mel scale."""
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    freqs = np.linspace(0, fs / 2, n_fft // 2 + 1)
    edges = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2))
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    up = (freqs[None] - lo) / (mid - lo)
    down = (hi - freqs[None]) / (hi - mid)
    return np.clip(np.minimum(up, down), 0, None).astype(np.float32)


class LogMel(nn.Module):
    """Waveform (B, N) -> per-utterance-normalised log-mel spectrogram (B, n_mels, frames).
    Implemented in plain torch so torchaudio is not needed."""

    def __init__(self, fs: int = 16000, n_mels: int = 40, win_ms: float = 25, hop_ms: float = 10):
        super().__init__()
        self.win = int(fs * win_ms / 1000)
        self.hop = int(fs * hop_ms / 1000)
        self.n_fft = 2 ** math.ceil(math.log2(self.win))
        self.register_buffer("window", torch.hann_window(self.win), persistent=False)
        fb = _mel_filterbank(n_mels, self.n_fft, fs, 50.0, fs / 2)
        self.register_buffer("fb", torch.from_numpy(fb), persistent=False)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(audio, self.n_fft, self.hop, self.win, self.window,
                          return_complex=True).abs().pow(2)            # (B, freq, frames)
        mel = torch.log(self.fb @ spec + 1e-6)
        mean = mel.mean(dim=(1, 2), keepdim=True)
        std = mel.std(dim=(1, 2), keepdim=True)
        return (mel - mean) / (std + 1e-5)


class Listener(nn.Module):
    """listener: the listener agent for the formant-synthesizer communication game.

    The listener hears the speaker's utterance (a raw waveform from the AcousticChannel) and
    sees n_candidates objects; it must pick the one the speaker was describing.

        audio = channel(speaker(obs).tokens)                 # (B, n_samples)
        logits = listener(audio, candidate_features)         # (B, n_candidates)

    Audio path: log-mel spectrogram -> 1-D convolutions over time -> bidirectional GRU
    (keeps the order of sounds, which a mean-pool would throw away) -> message embedding.
    Object path: MLP -> object embedding. Score = dot product. The choice is
    differentiable given the audio, so the listener is trained with cross-entropy.
    """

    def __init__(self, obs_dim: int, fs: int = 16000, n_mels: int = 40,
                 hidden_dim: int = 128, embed_dim: int = 64):
        super().__init__()
        self.logmel = LogMel(fs=fs, n_mels=n_mels)
        self.conv = nn.Sequential(
            nn.Conv1d(n_mels, hidden_dim, 5, padding=2), nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.rnn = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.audio_out = nn.Linear(2 * hidden_dim, embed_dim)
        self.object_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def encode_audio(self, audio: torch.Tensor) -> torch.Tensor:
        x = self.conv(self.logmel(audio))                 # (B, hidden, frames')
        _, h = self.rnn(x.transpose(1, 2))                # h: (2, B, hidden)
        return self.audio_out(torch.cat([h[0], h[1]], dim=-1))   # (B, embed)

    def forward(self, audio: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """audio (B, n_samples), candidates (B, K, obs_dim) -> logits over candidates (B, K)."""
        msg = self.encode_audio(audio)                    # (B, E)
        objs = self.object_encoder(candidates)            # (B, K, E)
        return torch.einsum("be,bke->bk", msg, objs)
