
import pytest
import torch

from scratch_link_prediction.methods.link_prediction.power_law_cn.model import (
    PowerLawCNPredictor,
)
from scratch_link_prediction.methods.link_prediction.common_neighbors.model import (
    CommonNeighborsPredictor,
)
from scratch_link_prediction.methods.link_prediction.resource_allocation.model import (
    ResourceAllocationPredictor,
)


def make_split(edges):
    if len(edges) == 0:
        edge_tensor = torch.empty((0, 2), dtype=torch.long)
    else:
        edge_tensor = torch.tensor(edges, dtype=torch.long)

    return {
        "train": {"edge": edge_tensor},
        "valid": {
            "edge": torch.tensor([[0, 1]], dtype=torch.long),
            "edge_neg": torch.tensor([[0, 4]], dtype=torch.long),
        },
    }


TOY_EDGES = [
    [0, 2],
    [1, 2],
    [0, 3],
    [1, 3],
    [2, 4],
]

PAIRS = torch.tensor(
    [[0, 1], [0, 4], [1, 4], [2, 3]],
    dtype=torch.long,
)


def fit_model(model, split, cfg=None):
    model.fit(
        num_nodes=5,
        split=split,
        cfg=cfg or {},
        generator=torch.Generator().manual_seed(0),
    )
    return model


def test_beta_zero_matches_common_neighbors():
    split = make_split(TOY_EDGES)

    model = fit_model(
        PowerLawCNPredictor(),
        split,
        {"beta": 0},
    )

    reference = fit_model(
        CommonNeighborsPredictor(),
        split,
    )

    torch.testing.assert_close(
        model.score(PAIRS),
        reference.score(PAIRS),
    )


def test_beta_one_matches_resource_allocation():
    split = make_split(TOY_EDGES)

    model = fit_model(
        PowerLawCNPredictor(),
        split,
        {"beta": 1},
    )

    reference = fit_model(
        ResourceAllocationPredictor(),
        split,
    )

    torch.testing.assert_close(
        model.score(PAIRS),
        reference.score(PAIRS),
    )


def test_known_graph_score():
    model = fit_model(
        PowerLawCNPredictor(),
        make_split(TOY_EDGES),
        {"beta": 0.2},
    )

    actual = model.score(
        torch.tensor([[0, 1]], dtype=torch.long)
    ).item()

    # Nodes 2 and 3 are the common neighbors of 0 and 1.
    # Their degrees are 3 and 2, respectively.
    expected = 3 ** (-0.2) + 2 ** (-0.2)

    assert abs(actual - expected) < 1e-6


def test_score_symmetry_shape_and_finite_values():
    model = fit_model(
        PowerLawCNPredictor(),
        make_split(TOY_EDGES),
        {"beta": 0.2},
    )

    forward = model.score(
        torch.tensor([[0, 1], [0, 4]], dtype=torch.long)
    )

    backward = model.score(
        torch.tensor([[1, 0], [4, 0]], dtype=torch.long)
    )

    assert forward.shape == (2,)
    assert torch.isfinite(forward).all()

    torch.testing.assert_close(forward, backward)


def test_empty_graph():
    model = fit_model(
        PowerLawCNPredictor(),
        make_split([]),
        {"beta": 0.2},
    )

    scores = model.score(PAIRS)

    assert torch.equal(scores, torch.zeros_like(scores))


def test_isolated_node():
    model = fit_model(
        PowerLawCNPredictor(),
        make_split([[0, 1]]),
        {"beta": 0.2},
    )

    score = model.score(
        torch.tensor([[0, 2]], dtype=torch.long)
    )

    assert score.item() == 0.0


def test_duplicate_edges_and_self_loops():
    normal = fit_model(
        PowerLawCNPredictor(),
        make_split(TOY_EDGES),
        {"beta": 0.2},
    )

    duplicated_edges = TOY_EDGES + [
        [0, 2],
        [1, 2],
        [2, 2],
    ]

    duplicated = fit_model(
        PowerLawCNPredictor(),
        make_split(duplicated_edges),
        {"beta": 0.2},
    )

    torch.testing.assert_close(
        normal.score(PAIRS),
        duplicated.score(PAIRS),
    )


@pytest.mark.parametrize(
    "beta",
    [-0.1, float("nan"), float("inf"), "invalid", True],
)
def test_invalid_beta(beta):
    model = PowerLawCNPredictor()

    with pytest.raises(ValueError):
        model.fit(
            5,
            make_split(TOY_EDGES),
            {"beta": beta},
            torch.Generator().manual_seed(0),
        )


def test_invalid_pair_shape():
    model = fit_model(
        PowerLawCNPredictor(),
        make_split(TOY_EDGES),
    )

    with pytest.raises(ValueError):
        model.score(torch.tensor([0, 1]))
