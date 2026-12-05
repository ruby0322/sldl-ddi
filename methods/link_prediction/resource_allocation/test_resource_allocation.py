import math

import pytest
import torch

from .model import ResourceAllocationPredictor


def test_known_graph_scores():
    # Nodes 2 and 3 are common neighbors of 0,1, with degrees 2 and 3.
    # The only length-3 walk from 0 to 1 is 0-4-3-1. Node 5 is isolated.
    edges = torch.tensor([[0, 2], [1, 2], [0, 3], [1, 3],
                          [3, 4], [0, 4], [2, 0], [4, 4]])
    split = {"train": {"edge": edges}}
    model = ResourceAllocationPredictor()
    assert model.fit(6, split, {}, torch.Generator().manual_seed(0)) == []
    scores = model.score(torch.tensor([[0, 1], [1, 0], [0, 5], [5, 0]]))
    assert scores.shape == (4,)
    assert torch.isfinite(scores).all()
    assert scores[0].item() == pytest.approx(1 / 2 + 1 / 3, abs=1e-6)
    assert scores[0].item() == scores[1].item()
    assert scores[2:].tolist() == [0.0, 0.0]
    assert model.num_params() == 0


def test_empty_graph():
    model = ResourceAllocationPredictor()
    split = {"train": {"edge": torch.empty((0, 2), dtype=torch.long)}}
    model.fit(3, split, {}, torch.Generator().manual_seed(0))
    assert model.score(torch.tensor([[0, 1], [1, 2]])).tolist() == [0.0, 0.0]
