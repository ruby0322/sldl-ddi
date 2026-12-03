"""Hits@K for ogbl-ddi — the only place metrics are computed.

Wraps the official OGB Evaluator so every method is scored exactly as on the OGB leaderboard:
a positive pair counts as a hit if its score is strictly greater than the K-th highest negative score.
"""
from __future__ import annotations

import torch
from ogb.linkproppred import Evaluator

_EVALUATOR = Evaluator(name="ogbl-ddi")


def _check(name: str, t: torch.Tensor) -> torch.Tensor:
    t = torch.as_tensor(t)
    if t.dim() != 1:
        raise ValueError(f"{name} scores must be 1-D, got shape {tuple(t.shape)}")
    if t.numel() == 0:
        raise ValueError(f"{name} scores are empty")
    t = t.detach().float().cpu()
    if torch.isnan(t).any():
        raise ValueError(f"{name} scores contain NaN — the model probably diverged")
    if torch.isinf(t).any():
        raise ValueError(f"{name} scores contain inf — the model probably diverged")
    return t


def evaluate(pos: torch.Tensor, neg: torch.Tensor, ks: tuple[int, ...] = (10, 20, 50)) -> dict[str, float]:
    """Return {"10": hits@10, "20": hits@20, "50": hits@50} as FRACTIONS in [0, 1].

    The OGB paper and leaderboard report percentages: 0.5390 here = 53.90 there.
    """
    pos, neg = _check("positive", pos), _check("negative", neg)
    out: dict[str, float] = {}
    for k in ks:
        _EVALUATOR.K = k
        res = _EVALUATOR.eval({"y_pred_pos": pos, "y_pred_neg": neg})
        out[str(k)] = float(res[f"hits@{k}"])
    return out
