"""Stable independent random streams for channel and experiment variables."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RandomStreams:
    position: np.random.Generator
    shadow: np.random.Generator
    rcs: np.random.Generator
    fading: np.random.Generator
    background: np.random.Generator
    noise: np.random.Generator

    @classmethod
    def from_root_seed(cls, root_seed: int) -> "RandomStreams":
        """Derive named streams without coupling their draw counts."""

        if not isinstance(root_seed, int) or isinstance(root_seed, bool) or root_seed < 0:
            raise ValueError("root_seed must be a nonnegative integer")
        children = np.random.SeedSequence(root_seed).spawn(6)
        return cls(*(np.random.default_rng(child) for child in children))
