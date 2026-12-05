"""Topology-only Local Path Index predictor."""
from __future__ import annotations

import math
import torch

from common.data import Split, train_edge_index
from common.interface import LinkPredictor


class LocalPathPredictor(LinkPredictor):
    name = "local_path"
    family = "link_prediction"
    deep_dive = False

    @torch.no_grad()
    def fit(
        self, num_nodes: int, split: Split, cfg: dict,
        generator: torch.Generator,
    ) -> list[dict]:
        # Use only training edges; assigning 1 also handles duplicate edges.
        edges = train_edge_index(split)
        adjacency = torch.zeros((num_nodes, num_nodes), dtype=torch.float64)
        adjacency[edges[0], edges[1]] = 1
        adjacency.fill_diagonal_(0)
        alpha = float(cfg.get("alpha", 0.001))
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        two_hop = adjacency @ adjacency
        self._scores = two_hop + alpha * (two_hop @ adjacency)
        return []

    @torch.no_grad()
    def score(self, pairs: torch.Tensor) -> torch.Tensor:
        # Canonical order ensures identical scores for (u,v) and (v,u),
        # including floating-point round-off in weighted matrix products.
        u = torch.minimum(pairs[:, 0], pairs[:, 1])
        v = torch.maximum(pairs[:, 0], pairs[:, 1])
        return self._scores[u, v].float().cpu()
