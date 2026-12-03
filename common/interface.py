"""Base class every method implements. The runner only ever calls `fit` and `score`."""
from __future__ import annotations

import abc

import torch

from common.data import Split

FAMILIES = ("link_prediction", "node_embedding", "gnn", "other")


class LinkPredictor(abc.ABC):
    name: str = ""          # folder name under methods/<family>/, e.g. "graphsage"
    family: str = ""        # one of FAMILIES
    deep_dive: bool = False  # True for the one method per family the talk explains in depth

    @abc.abstractmethod
    def fit(self, num_nodes: int, split: Split, cfg: dict, generator: torch.Generator) -> list[dict]:
        """Train on split['train']; use split['valid'] for model selection. `split` holds copies of
        'train' and 'valid' only — test is never passed to fit.

        Return one log row per epoch with at least epoch, loss, valid_hits20, seconds
        (compute valid_hits20 with common.evaluate.evaluate). Heuristics return [].
        Use `generator` (or torch's global RNG, already seeded) for all randomness.
        """

    @abc.abstractmethod
    def score(self, pairs: torch.Tensor) -> torch.Tensor:
        """[N, 2] node pairs -> [N] scores; higher = more likely an interaction; symmetric in the pair."""

    def num_params(self) -> int:
        """Total trainable parameters (0 for heuristics)."""
        return 0

    def state_dict_for_checkpoint(self) -> dict | None:
        """What to save as checkpoint.pt (model weights or embeddings); None to skip."""
        return None
