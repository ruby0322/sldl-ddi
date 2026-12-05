
"""Power-law Common Neighbors for ogbl-ddi.

S_beta(u, v) = sum_{z in N(u) intersection N(v)} d(z)^(-beta)

beta=0: Common Neighbors
beta=1: Resource Allocation
"""

from __future__ import annotations

import math

import torch

from common.data import Split, train_edge_index
from common.interface import LinkPredictor


class PowerLawCNPredictor(LinkPredictor):
    name = "power_law_cn"
    family = "link_prediction"
    deep_dive = False

    @staticmethod
    def _parse_beta(cfg: dict) -> float:
        value = cfg.get("beta", 0.2)

        if isinstance(value, bool):
            raise ValueError("beta must be a finite non-negative number")

        try:
            beta = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "beta must be a finite non-negative number"
            ) from exc

        if not math.isfinite(beta) or beta < 0:
            raise ValueError(
                f"beta must be finite and >= 0, got {value!r}"
            )

        return beta

    @torch.no_grad()
    def fit(
        self,
        num_nodes: int,
        split: Split,
        cfg: dict,
        generator: torch.Generator,
    ) -> list[dict]:

        if num_nodes <= 0:
            raise ValueError("num_nodes must be positive")

        if not isinstance(cfg, dict):
            raise TypeError("cfg must be a dictionary")

        self.beta = self._parse_beta(cfg)
        self.num_nodes = num_nodes

        # Only training edges are used to construct the graph.
        # train_edge_index returns both directions.
        edge_index = train_edge_index(split).to(
            device="cpu",
            dtype=torch.long,
        )

        adjacency = torch.zeros(
            (num_nodes, num_nodes),
            dtype=torch.float32,
        )

        if edge_index.numel() > 0:
            if edge_index.min() < 0 or edge_index.max() >= num_nodes:
                raise ValueError("Training edge contains invalid node index")

            adjacency[edge_index[0], edge_index[1]] = 1.0

        # The graph is undirected and self-interactions are excluded.
        adjacency.fill_diagonal_(0.0)

        # Degree of each node in the training graph.
        degree = adjacency.sum(dim=1)

        # d(z)^(-beta). Isolated nodes receive zero weight.
        weights = torch.zeros_like(degree)

        nonzero = degree > 0
        weights[nonzero] = degree[nonzero].pow(-self.beta)

        # S = A D^(-beta) A
        weighted_adjacency = adjacency * weights.unsqueeze(0)
        scores = weighted_adjacency @ adjacency

        # Remove possible floating-point asymmetry.
        scores = 0.5 * (scores + scores.T)
        scores.fill_diagonal_(0.0)

        self.score_matrix = scores.contiguous()

        # Heuristic methods do not have epoch-based training logs.
        return []

    @torch.no_grad()
    def score(self, pairs: torch.Tensor) -> torch.Tensor:

        if not hasattr(self, "score_matrix"):
            raise RuntimeError("Call fit() before score()")

        pairs = torch.as_tensor(
            pairs,
            dtype=torch.long,
            device="cpu",
        )

        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError(
                f"pairs must have shape [N, 2], got {tuple(pairs.shape)}"
            )

        if pairs.shape[0] == 0:
            return torch.empty(0, dtype=torch.float32)

        if pairs.min() < 0 or pairs.max() >= self.num_nodes:
            raise ValueError("Pair contains invalid node index")

        # Canonical ordering makes symmetry explicit.
        lo = torch.minimum(pairs[:, 0], pairs[:, 1])
        hi = torch.maximum(pairs[:, 0], pairs[:, 1])

        return self.score_matrix[lo, hi]
