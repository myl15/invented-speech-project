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
                 holdout_fraction: float = 0.0, neighbor_weight: float = 1.0, seed: int = 0):
        """neighbor_weight: 1 = uniformly random distractors. Larger values make each scene a
        cluster of similar objects: a minimal pair (differs in exactly one attribute) of the
        cluster's centre is that many times likelier to be included than any other object,
        which forces the speaker to encode every attribute. See sample_batch."""
        self.attributes = dict(attributes or DEFAULT_ATTRIBUTES)
        self.n_candidates = n_candidates
        self.neighbor_weight = float(neighbor_weight)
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
        # (n_objects, n_objects): number of attributes on which two objects differ.
        self.hamming = len(sizes) - (self.features @ self.features.T).astype(np.int64)

        self.train_ids, self.test_ids = self._split(holdout_fraction, np.random.default_rng(seed))

    def __str__(self):
        return f"Game with {len(self.objects)} objects: {', '.join(map(str, self.objects))}"

    def _split(self, fraction: float, rng: np.random.Generator):
        """Hold out a random set of combinations, making sure every attribute value still
        appears in training (otherwise a held-out object could contain a value the agents
        have never had to name)."""
        return self.hold_out(np.arange(len(self.objects)), fraction, rng)

    def hold_out(self, pool: np.ndarray, fraction: float, rng: np.random.Generator):
        """Split `pool` into (kept, held_out) with round(fraction * len(pool)) held out, such
        that every attribute value still appears among the kept objects. Used for the
        train/test split and for the blind spots of blind-spot listeners."""
        pool = np.asarray(pool)
        n_out = int(round(fraction * len(pool)))
        if n_out == 0:
            return np.sort(pool), np.arange(0)
        if len(pool) - n_out < self.n_candidates:
            raise ValueError("holding out that many leaves fewer objects than candidates")
        for _ in range(1000):
            perm = rng.permutation(pool)
            kept, out = np.sort(perm[n_out:]), np.sort(perm[:n_out])
            if self.features[kept].sum(axis=0).all():      # every one-hot column covered
                return kept, out
        raise ValueError("could not hold objects out while keeping every attribute value")

    def sample_batch(self, batch_size: int, split: str = "train",
                     rng: np.random.Generator | None = None) -> Batch:
        """Targets come from `split`. Distractors are distinct from the target and from each
        other; on "train" they are training objects only, on "test" any object (so the
        held-out target is the only novel thing in the scene).

        With neighbor_weight != 1 the scene is a cluster of similar objects: a random centre
        plus K-1 others drawn with its minimal pairs favoured by neighbor_weight, and the
        target is then picked uniformly from the cluster (among members of `split`). Building
        the cluster around the target instead would make the target the candidate most
        similar to all the others, which a listener could find without hearing the message.
        """
        target_pool = self.train_ids if split == "train" else self.test_ids
        if len(target_pool) == 0:
            raise ValueError(f"split {split!r} has no objects")
        distractor_pool = self.train_ids if split == "train" else np.arange(len(self.objects))
        return self.sample(batch_size, target_pool, distractor_pool, rng)

    def sample(self, batch_size: int, target_pool: np.ndarray, distractor_pool: np.ndarray,
               rng: np.random.Generator | None = None) -> Batch:
        """Games with targets from `target_pool` and the other candidates from
        `distractor_pool` (the target itself is never also a distractor)."""
        rng = rng or np.random.default_rng()
        target_pool, distractor_pool = np.asarray(target_pool), np.asarray(distractor_pool)
        if self.neighbor_weight != 1.0:
            return self._sample_clusters(batch_size, target_pool, distractor_pool, rng)

        targets = rng.choice(target_pool, size=batch_size)
        # Distinct distractors per row: random keys, the target's key forced to +inf,
        # keep the K-1 smallest.
        keys = rng.random((batch_size, len(distractor_pool)))
        keys[distractor_pool[None, :] == targets[:, None]] = np.inf
        distractors = distractor_pool[np.argsort(keys, axis=1)[:, :self.n_candidates - 1]]
        return self._shuffle(targets, distractors, rng)

    def _sample_clusters(self, batch_size, target_pool, pool, rng) -> Batch:
        K = self.n_candidates
        cands = np.empty((batch_size, K), dtype=np.int64)
        todo = np.arange(batch_size)
        while len(todo):          # redraw clusters that contain no object of the split
            centres = rng.choice(pool, size=len(todo))
            # Weighted sampling without replacement (Efraimidis-Spirakis):
            # key = -log(1-u)/w, keep the smallest; the centre itself is excluded.
            keys = -np.log1p(-rng.random((len(todo), len(pool))))
            is_pair = self.hamming[centres[:, None], pool[None, :]] == 1
            keys /= np.where(is_pair, self.neighbor_weight, 1.0)
            keys[pool[None, :] == centres[:, None]] = np.inf
            cands[todo] = np.concatenate(
                [centres[:, None], pool[np.argsort(keys, axis=1)[:, :K - 1]]], axis=1)
            todo = todo[~np.isin(cands[todo], target_pool).any(axis=1)]
        # Target: uniformly among the cluster's members that belong to the split.
        pick = np.where(np.isin(cands, target_pool), rng.random(cands.shape), -1.0).argmax(1)
        targets = cands[np.arange(batch_size), pick]
        distractors = cands[np.arange(K)[None, :] != pick[:, None]].reshape(batch_size, K - 1)
        return self._shuffle(targets, distractors, rng)

    @staticmethod
    def _shuffle(targets, distractors, rng) -> Batch:
        candidates = np.concatenate([targets[:, None], distractors], axis=1)
        order = np.argsort(rng.random(candidates.shape), axis=1)     # shuffle each row
        candidates = np.take_along_axis(candidates, order, axis=1)
        target_pos = np.argmax(order == 0, axis=1)                   # where column 0 went
        return Batch(targets, candidates, target_pos)
