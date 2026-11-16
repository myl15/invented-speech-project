"""Evaluation: referential accuracy on seen / held-out objects, and the speaker's lexicon.

    python -m invented_speech_project.evaluate --run runs/default
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from invented_speech_project.game import Game


@torch.no_grad()
def accuracy(speaker, listener, env: Game, channel, split: str = "train",
             n_batches: int = 10, batch_size: int = 256, seed: int = 1234) -> float:
    """Fraction of games won with the speaker's greedy (most likely) message."""
    if split == "test" and len(env.test_ids) == 0:
        return float("nan")
    speaker.eval(); listener.eval()
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    feats = torch.from_numpy(env.features)
    correct = total = 0
    for _ in range(n_batches):
        b = env.sample_batch(batch_size, split, rng)
        tokens = speaker(feats[b.targets], greedy=True).tokens
        logits = listener(channel(tokens, gen), feats[b.candidates])
        correct += (logits.argmax(-1) == torch.from_numpy(b.target_pos)).sum().item()
        total += batch_size
    speaker.train(); listener.train()
    return correct / total


@torch.no_grad()
def lexicon(speaker, env: Game, token_names: list[str]) -> list[tuple[str, str, str]]:
    """(object, greedy message, split) for every object."""
    speaker.eval()
    tokens = speaker(torch.from_numpy(env.features), greedy=True).tokens.tolist()
    speaker.train()
    test = set(env.test_ids.tolist())
    return [(str(obj), " ".join(token_names[t] for t in msg), "test" if i in test else "train")
            for i, (obj, msg) in enumerate(zip(env.objects, tokens))]


def main():
    from invented_speech_project.train import build

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="run directory containing checkpoint.pt")
    args = parser.parse_args()
    ckpt = torch.load(Path(args.run) / "checkpoint.pt", weights_only=False)
    env, channel, speaker, listener = build(ckpt["config"])
    speaker.load_state_dict(ckpt["speaker"])
    listener.load_state_dict(ckpt["listener"])
    print(f"train acc {accuracy(speaker, listener, env, channel, 'train'):.3f}  "
          f"test acc {accuracy(speaker, listener, env, channel, 'test'):.3f}")
    for obj, msg, split in lexicon(speaker, env, channel.tokens):
        print(f"  {obj:<28} {msg:<14} {split}")


if __name__ == "__main__":
    main()
