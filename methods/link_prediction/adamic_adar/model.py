"""Topology-only Adamic–Adar predictor."""
from __future__ import annotations


import torch

from common.data import Split, train_edge_index
from common.interface import LinkPredictor


class AdamicAdarPredictor(LinkPredictor):
    name = "adamic_adar"
    family = "link_prediction"
    deep_dive = True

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
        degree = adjacency.sum(dim=1)
        weights = torch.zeros_like(degree)
        mask = degree > 1
        weights[mask] = degree[mask].log().reciprocal()
        self._scores = (adjacency * weights) @ adjacency
        return []

    @torch.no_grad()
    def score(self, pairs: torch.Tensor) -> torch.Tensor:
        # Canonical order ensures identical scores for (u,v) and (v,u),
        # including floating-point round-off in weighted matrix products.
        u = torch.minimum(pairs[:, 0], pairs[:, 1])
        v = torch.maximum(pairs[:, 0], pairs[:, 1])
        return self._scores[u, v].float().cpu()
