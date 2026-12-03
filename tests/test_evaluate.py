import pytest
import torch

from common.evaluate import evaluate


def test_hits_hand_computed():
    neg = torch.tensor([0.9, 0.8, 0.7, 0.1])
    pos = torch.tensor([0.95, 0.85, 0.5])
    out = evaluate(pos, neg, ks=(1, 2, 3))
    assert out == pytest.approx({"1": 1 / 3, "2": 2 / 3, "3": 2 / 3})


def test_default_keys_are_10_20_50():
    out = evaluate(torch.rand(30), torch.rand(60))
    assert set(out) == {"10", "20", "50"}
    assert all(0.0 <= v <= 1.0 for v in out.values())


def test_fewer_negatives_than_k_counts_all_as_hits():
    assert evaluate(torch.tensor([0.1, 0.2]), torch.tensor([0.5, 0.6]), ks=(20,)) == {"20": 1.0}


def test_rejects_nan_and_empty():
    with pytest.raises(ValueError, match="NaN"):
        evaluate(torch.tensor([0.1, float("nan")]), torch.tensor([0.2]))
    with pytest.raises(ValueError, match="inf"):
        evaluate(torch.tensor([0.1]), torch.tensor([float("inf")]))
    with pytest.raises(ValueError, match="empty"):
        evaluate(torch.tensor([0.1]), torch.tensor([]))
    with pytest.raises(ValueError, match="1-D"):
        evaluate(torch.rand(2, 2), torch.rand(3))
