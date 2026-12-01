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
_DEFAULTS = {"game": {"neighbor_weight": 1.0},
             "train": {"listener_reset_every": 0, "blind_listeners": 0, "blind_fraction": 0.2,
                       "blind_weight": 0.5, "blind_redraw_every": 1000,
                       "blind_batch_size": 64, "speaker_objective": "reinforce",
                       "expert_tokens": ["i", "u", "s", "h"], "generation_every": 0,
                       "imitation_fraction": 0.6, "imitation_steps": 300,
                       "imitation_batch_size": 64, "iterated_reset_listener": True}}


def _reward(logits: torch.Tensor, target_pos: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "logprob":   # denser signal: log p(target) under the listener
        return F.log_softmax(logits, -1).gather(1, target_pos[:, None]).squeeze(1)
    return (logits.argmax(-1) == target_pos).float()   # 1 if the listener picked the target


class BlindSpotListeners:
    """Extra listeners that reward the speaker for languages that generalise.

    Each listener has a "blind spot": a random fraction of the *training* objects that it
    never plays with (as target or distractor), chosen so every attribute value stays among
    the objects it does see. Every step, each listener
      * learns from familiar games (all objects from its seen set), and
      * plays novel games (target from its blind spot, distractors from all training
        objects) that it does NOT learn from. The speaker is rewarded for these.
    A listener can only pick out an object it never trained on if the message is built from
    parts it learned on other objects, so this reward favours reusable (compositional)
    languages without ever using the real held-out objects. Every redraw_every steps the
    listeners are re-initialised and their blind spots redrawn, so the speaker cannot fit
    one listener's guesses for particular objects. The main listener is unaffected and is
    still the one that is evaluated.
    """

    def __init__(self, cfg: dict, env: game.Game, channel: AcousticChannel):
        t = cfg["train"]
        self.n = t.get("blind_listeners", 0)
        self.fraction = t.get("blind_fraction", 0.2)
        self.weight = t.get("blind_weight", 0.5)
        self.redraw_every = t.get("blind_redraw_every", 1000)
        self.batch_size = t.get("blind_batch_size", 64)
        self.kind = t["reward"]
        self.decay = t["baseline_decay"]
        self.env, self.channel = env, channel
        self.listeners = [models.Listener(obs_dim=env.obs_dim, fs=channel.fs,
                                          **cfg["model"]["listener"]) for _ in range(self.n)]
        params = [p for lst in self.listeners for p in lst.parameters()]
        self.opt = torch.optim.Adam(params, lr=t["lr_listener"]) if params else None
        self.baseline = math.log(1 / env.n_candidates) if self.kind == "logprob" else 0.0
        self.spots: list[tuple[np.ndarray, np.ndarray]] = []   # (seen, blind) per listener

    def params(self):
        return [p for lst in self.listeners for p in lst.parameters()]

    def redraw(self, rng: np.random.Generator, reset: bool):
        if reset:
            for lst in self.listeners:
                for m in lst.modules():
                    if m is not lst and hasattr(m, "reset_parameters"):
                        m.reset_parameters()
            self.opt.state.clear()                       # fresh Adam moments
        self.spots = [self.env.hold_out(self.env.train_ids, self.fraction, rng)
                      for _ in range(self.n)]

    def losses(self, speaker, feats, rng):
        """(speaker loss term, listener loss, rewards of the novel games, stats)."""
        spk_terms, lst_losses, rewards, fam_acc, nov_acc = [], [], [], [], []
        for lst, (seen, blind) in zip(self.listeners, self.spots):
            fam = self.env.sample(self.batch_size, seen, seen, rng)
            fam_pos = torch.from_numpy(fam.target_pos)
            with torch.no_grad():
                fam_tokens = speaker(feats[fam.targets]).tokens
            fam_logits = lst(self.channel(fam_tokens), feats[fam.candidates])
            lst_losses.append(F.cross_entropy(fam_logits, fam_pos))
            fam_acc.append((fam_logits.argmax(-1) == fam_pos).float().mean().item())

            nov = self.env.sample(self.batch_size, blind, self.env.train_ids, rng)
            nov_pos = torch.from_numpy(nov.target_pos)
            out = speaker(feats[nov.targets])
            with torch.no_grad():                        # the listener never learns these
                nov_logits = lst(self.channel(out.tokens), feats[nov.candidates])
                r = _reward(nov_logits, nov_pos, self.kind)
            spk_terms.append(-((r - self.baseline) * out.log_probs.sum(1)).mean())
            rewards.append(r)
            nov_acc.append((nov_logits.argmax(-1) == nov_pos).float().mean().item())
        stats = dict(familiar_acc=float(np.mean(fam_acc)), novel_acc=float(np.mean(nov_acc)))
        return (self.weight * torch.stack(spk_terms).mean(), torch.stack(lst_losses).mean(),
                torch.cat(rewards), stats)

    def update_baseline(self, rewards: torch.Tensor):
        self.baseline = self.decay * self.baseline + (1 - self.decay) * rewards.mean().item()

    def state_dict(self) -> dict:
        return {"listeners": [lst.state_dict() for lst in self.listeners],
                "optimizer": self.opt.state_dict(), "baseline": self.baseline,
                "spots": [(s.tolist(), b.tolist()) for s, b in self.spots]}

    def load_state_dict(self, state: dict):
        for lst, sd in zip(self.listeners, state["listeners"]):
            lst.load_state_dict(sd)
        self.opt.load_state_dict(state["optimizer"])
        self.baseline = state["baseline"]
        self.spots = [(np.array(s), np.array(b)) for s, b in state["spots"]]


# --------------------------------------------------------------------------------------------
# Imitation: the ceiling control and iterated learning both teach the speaker messages
# by supervised learning instead of (or before) REINFORCE.
# --------------------------------------------------------------------------------------------

def designed_language(env: game.Game, channel: AcousticChannel,
                      token_names: list[str]) -> np.ndarray:
    """A hand-designed, perfectly compositional language: position a names attribute a, and
    value v of every attribute is token_names[v] (the position tells the attributes apart).
    Positions beyond the number of attributes repeat token_names[0]. (n_objects, msg_len)."""
    attrs = list(env.attributes.values())
    if channel.msg_len < len(attrs):
        raise ValueError(f"msg_len {channel.msg_len} < {len(attrs)} attributes")
    if max(len(v) for v in attrs) > len(token_names):
        raise ValueError(f"expert_tokens needs at least {max(len(v) for v in attrs)} tokens")
    missing = [t for t in token_names if t not in channel.tokens]
    if missing:
        raise ValueError(f"expert_tokens {missing} are not in the channel's inventory")
    ids = [channel.tokens.index(t) for t in token_names]
    msgs = np.full((len(env.objects), channel.msg_len), ids[0], dtype=np.int64)
    for i, obj in enumerate(env.objects):
        for a, (vals, v) in enumerate(zip(attrs, obj.values)):
            msgs[i, a] = ids[vals.index(v)]
    return msgs


def imitation_loss(speaker: models.Speaker, obs: torch.Tensor, tokens: torch.Tensor):
    """Cross-entropy of the given messages under the speaker (teacher forcing)."""
    return -speaker.evaluate(obs, tokens).log_probs.sum(1).mean()


@torch.no_grad()
def _greedy(speaker: models.Speaker, feats: torch.Tensor) -> np.ndarray:
    return speaker(feats, greedy=True).tokens.numpy()


def _reinit(model: torch.nn.Module, opt: torch.optim.Optimizer):
    """Fresh weights for every submodule, and fresh Adam moments for its parameters."""
    for m in model.modules():
        if m is not model and hasattr(m, "reset_parameters"):
            m.reset_parameters()
    for p in model.parameters():
        opt.state.pop(p, None)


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
    for p in [*out_dir.glob("checkpoint*.pt"), out_dir / "metrics.jsonl", out_dir / "lexicon.jsonl",
              out_dir / "generations.jsonl"]:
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
    blind = BlindSpotListeners(cfg, env, channel)   # no-op unless train.blind_listeners > 0
    # Ceiling control: speaker_objective "imitate" trains the speaker only to reproduce a
    # hand-designed compositional language on the training objects (no REINFORCE).
    objective = t.get("speaker_objective", "reinforce")
    if objective not in ("reinforce", "imitate"):
        raise ValueError(f"train.speaker_objective must be reinforce or imitate, not {objective!r}")
    expert = (torch.from_numpy(designed_language(env, channel, t.get("expert_tokens",
                                                                     ["i", "u", "s", "h"])))
              if objective == "imitate" else None)
    gen_every = t.get("generation_every", 0)        # iterated learning; 0 = off
    if state:
        # Restore everything the next step depends on, so the continuation is identical to
        # a run that was never interrupted.
        speaker.load_state_dict(state["speaker"])
        listener.load_state_dict(state["listener"])
        opt.load_state_dict(state["optimizer"])
        baseline = state["baseline"]
        if blind.n:
            blind.load_state_dict(state["blind"])
        rng.bit_generator.state = state["np_rng"]
        torch.set_rng_state(state["torch_rng"])
        _truncate_jsonl(out_dir / "metrics.jsonl", start)
        _truncate_jsonl(out_dir / "lexicon.jsonl", start, keep_header=True)
        _truncate_jsonl(out_dir / "generations.jsonl", start)
        print(f"resuming {out_dir} from step {start} of {t['steps']}")
    log = open(out_dir / "metrics.jsonl", "a" if state else "w")
    gen_log = open(out_dir / "generations.jsonl", "a" if state else "w") if gen_every else None

    def new_generation(step: int):
        """Iterated learning (Kirby; Ren et al. 2020): replace the speaker (and by default
        the listener) with fresh networks; the new speaker learns the previous speaker's
        language by imitation from a random subset of the training objects only, and must
        guess messages for the rest. Languages that survive this transmission bottleneck
        are the ones that can be inferred from part of the data, i.e. compositional ones."""
        old = _greedy(speaker, feats)
        _reinit(speaker, opt)
        if t.get("iterated_reset_listener", True):
            _reinit(listener, opt)
        perm = rng.permutation(env.train_ids)
        n_shown = int(round(t.get("imitation_fraction", 0.6) * len(perm)))
        shown, unseen = np.sort(perm[:n_shown]), np.sort(perm[n_shown:])
        old_t = torch.from_numpy(old)
        opt_i = torch.optim.Adam(speaker.parameters(), lr=t["lr_speaker"])
        for _ in range(t.get("imitation_steps", 300)):
            idx = rng.choice(shown, size=t.get("imitation_batch_size", 64))
            loss_i = imitation_loss(speaker, feats[idx], old_t[idx])
            opt_i.zero_grad()
            loss_i.backward()
            opt_i.step()
        new = _greedy(speaker, feats)
        rec = {"step": step, "generation": (step - 1) // gen_every, "shown": len(shown),
               # how much of the old language the new speaker reproduces: on the objects it
               # was taught, and on the ones it had to infer (a direct learnability measure)
               "shown_match": float((new[shown] == old[shown]).all(1).mean()),
               "unseen_match": float((new[unseen] == old[unseen]).all(1).mean()),
               "unseen_token_match": float((new[unseen] == old[unseen]).mean())}
        gen_log.write(json.dumps(rec) + "\n")
        gen_log.flush()
        print(f"step {step}: generation {rec['generation']}: new speaker reproduces "
              f"{rec['shown_match']:.2f} of taught messages, {rec['unseen_match']:.2f} of "
              f"untaught ones ({rec['unseen_token_match']:.2f} of tokens)", flush=True)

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
                    "torch_rng": torch.get_rng_state(),
                    **({"blind": blind.state_dict()} if blind.n else {})}, path)
        print(f"saved {path}")

    if not state:
        if blind.n:
            blind.redraw(rng, reset=False)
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
        # Same timing rule for the blind-spot listeners: new listeners, new blind spots.
        if blind.n and blind.redraw_every and step > 1 and (step - 1) % blind.redraw_every == 0:
            blind.redraw(rng, reset=True)
            print(f"step {step}: blind-spot listeners reset, blind spots redrawn", flush=True)
        # Iterated learning: same timing rule (start of the step after a multiple of N).
        if gen_every and step > 1 and (step - 1) % gen_every == 0:
            new_generation(step)

        b = env.sample_batch(t["batch_size"], "train", rng)
        target_pos = torch.from_numpy(b.target_pos)

        out = speaker(feats[b.targets])
        audio = channel(out.tokens)
        logits = listener(audio, feats[b.candidates])

        listener_loss = F.cross_entropy(logits, target_pos)
        with torch.no_grad():
            reward = _reward(logits, target_pos, t["reward"])
            advantage = reward - baseline
        if expert is None:
            speaker_loss = (-(advantage * out.log_probs.sum(1)).mean()
                            - t["entropy_coef"] * out.entropies.mean())
        else:   # ceiling control: imitate the designed language on this batch's targets
            speaker_loss = imitation_loss(speaker, feats[b.targets], expert[b.targets])
        loss = speaker_loss + listener_loss
        if blind.n:
            blind_speaker_loss, blind_listener_loss, blind_rewards, blind_stats = blind.losses(
                speaker, feats, rng)
            loss = loss + blind_speaker_loss + blind_listener_loss
            blind.opt.zero_grad()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(speaker.parameters()) + list(listener.parameters()),
                                       t["grad_clip"])
        opt.step()
        baseline = t["baseline_decay"] * baseline + (1 - t["baseline_decay"]) * reward.mean().item()
        if blind.n:
            torch.nn.utils.clip_grad_norm_(blind.params(), t["grad_clip"])
            blind.opt.step()
            blind.update_baseline(blind_rewards)

        if step % t["log_every"] == 0:
            rec = dict(step=step,
                       acc=(logits.argmax(-1) == target_pos).float().mean().item(),
                       listener_loss=listener_loss.item(),
                       entropy=out.entropies.mean().item(),
                       distinct_msgs=len({tuple(m) for m in out.tokens.tolist()}),
                       **(blind_stats if blind.n else {}))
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
    if gen_log:
        gen_log.close()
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
