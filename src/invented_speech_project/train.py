"""Train a speaker and listener on the referential game through the acoustic channel.

    python -m invented_speech_project.train --config configs/default.yaml

Speaker: REINFORCE (tokens are discrete and the channel is not differentiable), with a
running-mean reward baseline and an entropy bonus. Listener: cross-entropy on the target's
position among the candidates. Both are updated every step on a batch of fresh games.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from invented_speech_project import evaluate, game, models
from invented_speech_project.channel import AcousticChannel


def load_config(path: str | Path) -> dict:
    """Load YAML; `extends: other.yaml` (relative to this file) is loaded first and
    overridden key by key (nested dicts are merged)."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    base = cfg.pop("extends", None)
    if base is None:
        return cfg
    return _merge(load_config(path.parent / base), cfg)


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def build(cfg: dict):
    """Environment, channel, speaker and listener from a config dict."""
    env = game.Game(seed=cfg["seed"], **cfg["game"])
    channel = AcousticChannel(seed=cfg["seed"], **cfg["channel"])
    speaker = models.Speaker(obs_dim=env.obs_dim, vocab_size=channel.vocab_size,
                             msg_len=channel.msg_len, **cfg["model"]["speaker"])
    listener = models.Listener(obs_dim=env.obs_dim, fs=channel.fs, **cfg["model"]["listener"])
    return env, channel, speaker, listener


def train(config_path: str):
    cfg = load_config(config_path)
    t = cfg["train"]
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    out_dir = Path(t["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    env, channel, speaker, listener = build(cfg)
    print(env)
    print(f"{len(env.train_ids)} training objects, {len(env.test_ids)} held out; "
          f"{channel.vocab_size}^{channel.msg_len} possible messages")
    feats = torch.from_numpy(env.features)
    opt = torch.optim.Adam([
        {"params": speaker.parameters(), "lr": t["lr_speaker"]},
        {"params": listener.parameters(), "lr": t["lr_listener"]},
    ])
    baseline = 0.0
    log = open(out_dir / "metrics.jsonl", "w")

    for step in range(1, t["steps"] + 1):
        b = env.sample_batch(t["batch_size"], "train", rng)
        target_pos = torch.from_numpy(b.target_pos)

        out = speaker(feats[b.targets])
        audio = channel(out.tokens)
        logits = listener(audio, feats[b.candidates])

        listener_loss = F.cross_entropy(logits, target_pos)
        with torch.no_grad():
            if t["reward"] == "logprob":   # denser signal: log p(target) under the listener
                reward = F.log_softmax(logits, -1).gather(1, target_pos[:, None]).squeeze(1)
            else:                          # 1 if the listener picked the target, else 0
                reward = (logits.argmax(-1) == target_pos).float()
            advantage = reward - baseline
        speaker_loss = (-(advantage * out.log_probs.sum(1)).mean()
                        - t["entropy_coef"] * out.entropies.mean())

        opt.zero_grad()
        (speaker_loss + listener_loss).backward()
        torch.nn.utils.clip_grad_norm_(list(speaker.parameters()) + list(listener.parameters()),
                                       t["grad_clip"])
        opt.step()
        baseline = t["baseline_decay"] * baseline + (1 - t["baseline_decay"]) * reward.mean().item()

        if step % t["log_every"] == 0:
            rec = dict(step=step,
                       acc=(logits.argmax(-1) == target_pos).float().mean().item(),
                       listener_loss=listener_loss.item(),
                       entropy=out.entropies.mean().item(),
                       distinct_msgs=len({tuple(m) for m in out.tokens.tolist()}))
            if step % t["eval_every"] == 0:
                rec["eval_train_acc"] = evaluate.accuracy(
                    speaker, listener, env, channel, "train", t["eval_batches"])
                rec["eval_test_acc"] = evaluate.accuracy(
                    speaker, listener, env, channel, "test", t["eval_batches"])
            print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in rec.items()), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()

    log.close()
    torch.save({"config": cfg, "speaker": speaker.state_dict(),
                "listener": listener.state_dict()}, out_dir / "checkpoint.pt")
    print(f"saved {out_dir / 'checkpoint.pt'}")
    for obj, msg, split in evaluate.lexicon(speaker, env, channel.tokens):
        print(f"  {obj:<28} {msg:<14} {split}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
