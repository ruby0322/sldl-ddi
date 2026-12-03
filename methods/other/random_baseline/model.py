"""Random baseline — the template to copy when adding a method.

Copy this folder to methods/<family>/<your_method>/, then change `name`, `family`, `deep_dive`,
`fit` and `score`. Run it with:

    python -m common.cli --method methods.<family>.<your_method>.model:YourClass \
        --config methods/<family>/<your_method>/config.yaml --scenario official --seeds 0-4
"""
from __future__ import annotations

import torch

from common.interface import LinkPredictor


class RandomPredictor(LinkPredictor):
    name = "random_baseline"
    family = "other"
    deep_dive = False

    def fit(self, num_nodes, split, cfg, generator):
        # A real method trains here on split["train"]["edge"] and picks hyperparameters on split["valid"].
        self.num_nodes = num_nodes
        self.salt = int(torch.randint(0, 2**31 - 1, (1,), generator=generator))
        return []

    def score(self, pairs):
        # Deterministic pseudo-random score per unordered pair: symmetric, as the interface requires.
        lo = pairs.min(dim=1).values.double()
        hi = pairs.max(dim=1).values.double()
        x = torch.sin(lo * 12.9898 + hi * 78.233 + self.salt % 1000) * 43758.5453
        return x - torch.floor(x)
