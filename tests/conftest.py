import pytest
import torch


def _t(pairs):
    return torch.tensor(pairs, dtype=torch.long)


@pytest.fixture
def toy_split():
    """8 nodes; 10 train / 3 valid / 3 test positives; 4 negatives each for valid and test; no pair repeated."""
    split = {
        "train": {"edge": _t([[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [4, 6]])},
        "valid": {"edge": _t([[0, 3], [2, 4], [5, 7]]), "edge_neg": _t([[0, 7], [1, 6], [2, 7], [3, 7]])},
        "test": {"edge": _t([[1, 4], [3, 5], [0, 6]]), "edge_neg": _t([[0, 5], [1, 7], [2, 6], [1, 5]])},
    }
    return 8, split
