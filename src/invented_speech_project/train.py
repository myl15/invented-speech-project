"""Train a speaker and listener on the referential game through the acoustic channel.

    python -m invented_speech_project.train --config configs/default.yaml
    python -m invented_speech_project.train --config configs/default.yaml --fresh

Re-running the same command is safe: seeds that finished are skipped and interrupted seeds
continue from their newest checkpoint, with identical results to an uninterrupted run.
Raising train.steps extends finished runs. --fresh deletes a seed's checkpoints and logs and
retrains it.

Speaker: REINFORCE (tokens are discrete and the channel is not differentiable), with a
running-mean reward baseline and an entropy bonus. Listener: cross-entropy on the target's
position among the candidates. Both are updated every step on a batch of fresh games.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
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
    # The channel has its own seed so every run seed hears the same audio bank. Checkpoints
    # from before channel.seed existed used the run seed, so fall back to it for them.
    ch = dict(cfg["channel"])
    ch.setdefault("seed", cfg["seed"])
    channel = AcousticChannel(**ch)
    speaker = models.Speaker(obs_dim=env.obs_dim, vocab_size=channel.vocab_size,
                             msg_len=channel.msg_len, **cfg["model"]["speaker"])
    listener = models.Listener(obs_dim=env.obs_dim, fs=channel.fs, **cfg["model"]["listener"])
    return env, channel, speaker, listener


# Settings that may differ between a run and its continuation without invalidating it
# (raising train.steps is how you extend a finished run).
_RESUME_SAFE = {"train": ["steps", "log_every", "eval_every", "eval_batches", "checkpoint_every",
                          "lexicon_every"],
                "channel": ["workers", "cache_dir"]}


# Options added after some runs were trained; a config without them means these values.
_DEFAULTS = {"game": {"neighbor_weight": 1.0}, "train": {"listener_reset_every": 0}}


def _comparable(cfg: dict) -> dict:
    c = copy.deepcopy(cfg)
    for section, defaults in _DEFAULTS.items():
        for k, v in defaults.items():
            c.setdefault(section, {}).setdefault(k, v)
    for section, keys in _RESUME_SAFE.items():
        for k in keys:
            c.get(section, {}).pop(k, None)
    return c


def _checkpoints_newest_first(out_dir: Path) -> list[tuple[float, Path]]:
    """(step, path) for every checkpoint in out_dir. checkpoint.pt counts at the step stored
    inside it; one saved before resuming existed has no step and counts as infinitely late."""
    found = [(int(m.group(1)), p) for p in out_dir.glob("checkpoint_*.pt")
             if (m := re.fullmatch(r"checkpoint_(\d+)\.pt", p.name))]
    final = out_dir / "checkpoint.pt"
    if final.exists():
        found.append((torch.load(final, weights_only=False).get("step", math.inf), final))
    return sorted(found, key=lambda sp: sp[0], reverse=True)


def _resume_point(cfg: dict, out_dir: Path) -> dict | None | str:
    """The newest checkpoint with full training state, None to start from scratch, or "done"."""
    ckpts = _checkpoints_newest_first(out_dir)
    if not ckpts:
        return None
    saved = out_dir / "config.yaml"
    if saved.exists() and _comparable(yaml.safe_load(saved.read_text())) != _comparable(cfg):
        raise SystemExit(f"{out_dir} holds a run with a different config. Use --fresh to "
                         f"retrain it, or set a different train.out_dir.")
    for step, path in ckpts:
        if step == math.inf:
            print(f"{out_dir} finished before resuming was supported; skipping "
                  f"(--fresh retrains it)")
            return "done"
        state = torch.load(path, weights_only=False)
        if "optimizer" in state:
            return "done" if state["step"] >= cfg["train"]["steps"] else state
    print(f"{out_dir} has only checkpoints from before resuming was supported; starting over")
    return None


def _clear_run(out_dir: Path):
    for p in [*out_dir.glob("checkpoint*.pt"), out_dir / "metrics.jsonl", out_dir / "lexicon.jsonl"]:
        if p.exists():
            p.unlink()


def _truncate_jsonl(path: Path, last_step: int, keep_header: bool = False):
    """Drop records logged after last_step (they belong to the part being redone)."""
    if not path.exists():
        return
    lines = path.read_text().splitlines()
    head = lines[:1] if keep_header else []
    body = [l for l in lines[len(head):] if l.strip() and json.loads(l)["step"] <= last_step]
    path.write_text("".join(l + "\n" for l in head + body))


def train(cfg: dict | str | Path, resume: bool = True) -> str:
    """Train one run. `cfg` is a config dict (with a single "seed") or a path to a YAML.

    With resume=True (the default), a run whose out_dir already has checkpoints continues from
    the newest one (or is skipped if it already reached train.steps); with resume=False its
    checkpoints and logs are deleted and it starts over. Returns "trained", "resumed" or
    "skipped".
    """
    if not isinstance(cfg, dict):
        cfg = load_config(cfg)
    t = cfg["train"]
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    out_dir = Path(t["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if resume:
        state = _resume_point(cfg, out_dir)
        if state == "done":
            print(f"{out_dir} already trained to step {t['steps']}; skipping")
            return "skipped"
    else:
        _clear_run(out_dir)
        state = None
    start = state["step"] if state else 0
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    env, channel, speaker, listener = build(cfg)
    print(env)
    print(f"{len(env.train_ids)} training objects, {len(env.test_ids)} held out; "
          f"{channel.vocab_size}^{channel.msg_len} possible messages")
    feats = torch.from_numpy(env.features)
    opt = torch.optim.Adam([
        {"params": speaker.parameters(), "lr": t["lr_speaker"]},
        {"params": listener.parameters(), "lr": t["lr_listener"]},
    ])
    # Running-mean reward baseline. For the log-probability reward it starts at the chance
    # level log(1/K): starting at 0 would make every early reward look ~1.4 below expected,
    # pushing the speaker towards random messages before the listener can learn anything.
    # (The accuracy reward keeps 0 so existing runs are reproduced exactly.)
    baseline = math.log(1 / env.n_candidates) if t["reward"] == "logprob" else 0.0
    if state:
        # Restore everything the next step depends on, so the continuation is identical to
        # a run that was never interrupted.
        speaker.load_state_dict(state["speaker"])
        listener.load_state_dict(state["listener"])
        opt.load_state_dict(state["optimizer"])
        baseline = state["baseline"]
        rng.bit_generator.state = state["np_rng"]
        torch.set_rng_state(state["torch_rng"])
        _truncate_jsonl(out_dir / "metrics.jsonl", start)
        _truncate_jsonl(out_dir / "lexicon.jsonl", start, keep_header=True)
        print(f"resuming {out_dir} from step {start} of {t['steps']}")
    log = open(out_dir / "metrics.jsonl", "a" if state else "w")

    # lexicon.jsonl: a header line, then every object's greedy message every lexicon_every
    # steps (cheap; lets notebooks/ plot how the language forms at fine time resolution).
    lex_every = t.get("lexicon_every", 50)
    lex = open(out_dir / "lexicon.jsonl", "a" if state else "w")

    def log_lexicon(step):
        with torch.no_grad():
            msgs = speaker(feats, greedy=True).tokens.tolist()
        lex.write(json.dumps({"step": step, "messages": msgs}) + "\n")
        lex.flush()

    def save_checkpoint(path: Path, step: int):
        torch.save({"config": cfg, "step": step, "speaker": speaker.state_dict(),
                    "listener": listener.state_dict(), "optimizer": opt.state_dict(),
                    "baseline": baseline, "np_rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state()}, path)
        print(f"saved {path}")

    if not state:
        lex.write(json.dumps({"objects": [str(o) for o in env.objects],
                              "attributes": env.attributes, "tokens": channel.tokens,
                              "train_ids": env.train_ids.tolist(),
                              "test_ids": env.test_ids.tolist()}) + "\n")
        log_lexicon(0)

    reset_every = t.get("listener_reset_every", 0)
    for step in range(start + 1, t["steps"] + 1):
        # Listener resets ("ease of teaching", Li & Bowling 2019): every reset_every steps a
        # fresh listener has to learn the speaker's language from scratch, which favours
        # languages that are easy to learn. Done at the start of the step after a multiple
        # of reset_every, so checkpoint_<N> holds the trained listener and resuming from it
        # repeats the reset exactly.
        if reset_every and step > 1 and (step - 1) % reset_every == 0:
            for m in listener.modules():
                if m is not listener and hasattr(m, "reset_parameters"):
                    m.reset_parameters()
            for p in listener.parameters():
                opt.state.pop(p, None)            # fresh Adam moments for the new listener
            print(f"step {step}: listener reset", flush=True)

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

        if lex_every and step % lex_every == 0:
            log_lexicon(step)

        if step % t["checkpoint_every"] == 0:
            save_checkpoint(out_dir / f"checkpoint_{step}.pt", step)

    log.close()
    lex.close()
    save_checkpoint(out_dir / "checkpoint.pt", t["steps"])
    for obj, msg, split in evaluate.lexicon(speaker, env, channel.tokens):
        print(f"  {obj:<28} {msg:<14} {split}")
    return "resumed" if state else "trained"


def main():
    parser = argparse.ArgumentParser(
        description="Train every seed in the config. Seeds that already finished are skipped "
                    "and interrupted ones continue from their newest checkpoint.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--fresh", action="store_true",
                        help="delete existing checkpoints and logs and retrain every seed")
    args = parser.parse_args()
    base = load_config(args.config)
    seeds = base.pop("seeds", None) or [base.get("seed", 0)]
    outcome = {}
    for seed in seeds:
        print(f"=== seed {seed} ===", flush=True)
        cfg = copy.deepcopy(base)
        cfg["seed"] = seed
        cfg["train"]["out_dir"] = f"{base['train']['out_dir']}_seed{seed}"
        outcome[seed] = train(cfg, resume=not args.fresh)
    print("\n" + ", ".join(f"seed {s}: {o}" for s, o in outcome.items()))


if __name__ == "__main__":
    main()
