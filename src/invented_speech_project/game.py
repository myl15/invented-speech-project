"""The referential game: a speaker sees a target object, a listener sees n_candidates objects
(the target plus distinct distractors, in random order) and must pick the target.

Objects are every combination of a set of categorical attributes (shape, colour, ...).
A fraction of combinations can be held out of training to test whether the emergent
signalling system generalises to objects never seen during training.
"""
from __future__ import annotations

import itertools
from typing import NamedTuple

import numpy as np

DEFAULT_ATTRIBUTES = {
    "shape": ["circle", "square", "triangle"],
    "color": ["red", "green", "blue", "yellow"],
}


class GameObject(NamedTuple):
    values: tuple[str, ...]          # one value per attribute, in attribute order

    def __str__(self):
        return " ".join(reversed(self.values))   # e.g. "red circle"


class Batch(NamedTuple):
    targets: np.ndarray      # (B,)   object ids the speaker sees
    candidates: np.ndarray   # (B, K) object ids the listener sees; target is among them
    target_pos: np.ndarray   # (B,)   position of the target in `candidates` (the label)


class Game:
    def __init__(self, attributes: dict[str, list[str]] | None = None, n_candidates: int = 4,
                 holdout_fraction: float = 0.0, seed: int = 0):
        self.attributes = dict(attributes or DEFAULT_ATTRIBUTES)
        self.n_candidates = n_candidates
        self.objects = [GameObject(v) for v in itertools.product(*self.attributes.values())]
        if n_candidates > len(self.objects):
            raise ValueError(f"{n_candidates} candidates but only {len(self.objects)} objects")

        # One-hot encoding per attribute, concatenated: (n_objects, obs_dim).
        sizes = [len(v) for v in self.attributes.values()]
        self.obs_dim = sum(sizes)
        self.features = np.zeros((len(self.objects), self.obs_dim), dtype=np.float32)
        offsets = np.cumsum([0] + sizes[:-1])
        for i, obj in enumerate(self.objects):
            for off, vals, v in zip(offsets, self.attributes.values(), obj.values):
                self.features[i, off + vals.index(v)] = 1.0

        self.train_ids, self.test_ids = self._split(holdout_fraction, np.random.default_rng(seed))

    def __str__(self):
        return f"Game with {len(self.objects)} objects: {', '.join(map(str, self.objects))}"

    def _split(self, fraction: float, rng: np.random.Generator):
        """Hold out a random set of combinations, making sure every attribute value still
        appears in training (otherwise a held-out object could contain a value the agents
        have never had to name)."""
        n = len(self.objects)
        n_test = int(round(fraction * n))
        if n_test == 0:
            return np.arange(n), np.arange(0)
        if n - n_test < self.n_candidates:
            raise ValueError("holdout leaves fewer training objects than candidates")
        for _ in range(1000):
            perm = rng.permutation(n)
            train, test = np.sort(perm[n_test:]), np.sort(perm[:n_test])
            if self.features[train].sum(axis=0).all():     # every one-hot column covered
                return train, test
        raise ValueError("could not find a split that keeps every attribute value in training")

    def sample_batch(self, batch_size: int, split: str = "train",
                     rng: np.random.Generator | None = None) -> Batch:
        """Targets come from `split`. Distractors are distinct from the target and from each
        other; on "train" they are training objects only, on "test" any object (so the
        held-out target is the only novel thing in the scene)."""
        rng = rng or np.random.default_rng()
        target_pool = self.train_ids if split == "train" else self.test_ids
        if len(target_pool) == 0:
            raise ValueError(f"split {split!r} has no objects")
        distractor_pool = self.train_ids if split == "train" else np.arange(len(self.objects))

        targets = rng.choice(target_pool, size=batch_size)
        # Distinct distractors per row: random keys, the target's key forced to +inf,
        # keep the K-1 smallest.
        keys = rng.random((batch_size, len(distractor_pool)))
        keys[distractor_pool[None, :] == targets[:, None]] = np.inf
        distractors = distractor_pool[np.argsort(keys, axis=1)[:, :self.n_candidates - 1]]

        candidates = np.concatenate([targets[:, None], distractors], axis=1)
        order = np.argsort(rng.random(candidates.shape), axis=1)     # shuffle each row
        candidates = np.take_along_axis(candidates, order, axis=1)
        target_pos = np.argmax(order == 0, axis=1)                   # where column 0 went
        return Batch(targets, candidates, target_pos)
