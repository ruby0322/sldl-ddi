"""Tests shared by every GNN: the training loop, scoring contract and negative sampling in base.py."""
import copy

import pytest
import torch
from torch_geometric.utils import to_torch_csr_tensor

from common.data import train_edge_index
from common.io import results_dir
from common.runner import run
from methods.gnn.base import sample_negatives
from methods.gnn.gcn.model import GCNPredictor
from methods.gnn.graphsage.model import GraphSAGEPredictor

PREDICTORS = [GraphSAGEPredictor, GCNPredictor]
CFG = {"hidden_channels": 16, "num_layers": 2, "predictor_layers": 2, "dropout": 0.5, "lr": 0.01,
       "batch_size": 8, "epochs": 3, "patience": 0, "grad_clip": 1.0, "sparse_adjacency": True,
       "device": "cpu"}


def _pairs(rows):
    return torch.tensor(rows, dtype=torch.long)


def two_cliques():
    """Nodes 0-4 and 5-9 form two cliques joined by the edge (4, 5); some clique edges are held out."""
    held_out = {(0, 1), (5, 6), (2, 3), (7, 8)}
    clique = [(u, v) for g in (range(5), range(5, 10)) for u in g for v in g if u < v]
    train = [e for e in clique if e not in held_out] + [(4, 5)]
    split = {
        "train": {"edge": _pairs(train)},
        "valid": {"edge": _pairs([[0, 1], [5, 6]]), "edge_neg": _pairs([[0, 5], [1, 6], [2, 7], [3, 8]])},
        "test": {"edge": _pairs([[2, 3], [7, 8]]), "edge_neg": _pairs([[0, 9], [1, 8], [2, 6], [3, 5]])},
    }
    return 10, split


@pytest.mark.parametrize("cls", PREDICTORS)
@pytest.mark.parametrize("sparse", [True, False])
def test_fit_returns_log_rows_and_symmetric_scores(cls, sparse):
    torch.manual_seed(0)
    num_nodes, split = two_cliques()
    model = cls()
    rows = model.fit(num_nodes, split, {**CFG, "sparse_adjacency": sparse}, torch.Generator().manual_seed(0))

    assert [r["epoch"] for r in rows] == [1, 2, 3]
    for r in rows:
        assert {"epoch", "loss", "valid_hits20", "seconds"} <= set(r)
        assert torch.isfinite(torch.tensor(r["loss"]))
        assert 0.0 <= r["valid_hits20"] <= 1.0
    assert sum(r["selected"] for r in rows) == 1

    pairs = _pairs([[0, 1], [3, 8], [9, 2], [4, 4]])
    s = model.score(pairs)
    assert s.shape == (4,) and s.dtype == torch.float32 and s.device.type == "cpu"
    assert torch.isfinite(s).all()
    assert torch.equal(s, model.score(pairs.flip(1)))  # symmetric
    assert torch.equal(s, model.score(pairs))  # eval mode: no dropout noise
    assert model.num_params() > 0


@pytest.mark.parametrize("cls", PREDICTORS)
def test_sparse_and_edge_index_adjacency_agree(cls):
    num_nodes, split = two_cliques()
    ei = train_edge_index(split)
    torch.manual_seed(0)
    conv = cls().make_conv(16, 16)
    twin = copy.deepcopy(conv)  # same weights; GCN's cache is still empty here
    x = torch.randn(num_nodes, 16)
    csr = to_torch_csr_tensor(ei, size=(num_nodes, num_nodes))
    assert torch.allclose(conv(x, ei), twin(x, csr), atol=1e-6)


@pytest.mark.parametrize("cls", PREDICTORS)
def test_training_reduces_loss(cls):
    torch.manual_seed(0)
    num_nodes, split = two_cliques()
    rows = cls().fit(num_nodes, split, {**CFG, "dropout": 0.0, "epochs": 60, "lr": 0.05},
                     torch.Generator().manual_seed(0))
    # Per-epoch loss is noisy on 10 nodes (random negatives), so compare averages.
    first = sum(r["loss"] for r in rows[:5]) / 5
    last = sum(r["loss"] for r in rows[-10:]) / 10
    assert last < 0.5 * first


@pytest.mark.parametrize("cls", PREDICTORS)
def test_early_stopping_restores_best_epoch(cls):
    # With fewer than 20 valid negatives the OGB evaluator returns Hits@20 = 1.0 every epoch,
    # so epoch 1 stays the best and patience=2 stops training after epoch 3.
    torch.manual_seed(0)
    num_nodes, split = two_cliques()
    model = cls()
    rows = model.fit(num_nodes, split, {**CFG, "epochs": 50, "patience": 2}, torch.Generator().manual_seed(0))
    assert [r["epoch"] for r in rows] == [1, 2, 3]
    assert [r["selected"] for r in rows] == [1, 0, 0]
    ckpt = model.state_dict_for_checkpoint()
    assert torch.equal(ckpt["node_repr"], model._embed().cpu())  # cached representation matches the weights


@pytest.mark.parametrize("cls", PREDICTORS)
def test_runs_through_shared_runner(tmp_path, cls):
    metrics = run(cls(), CFG, "official", 0, results_root=str(tmp_path),
                  loader=lambda scenario, seed, root: two_cliques())
    assert metrics["family"] == "gnn" and metrics["method"] == cls.name
    assert metrics["deep_dive"] is cls.deep_dive and metrics["num_params"] > 0
    out = results_dir(str(tmp_path), "gnn", cls.name, "official", 0)
    for f in ["metrics.json", "train_log.csv", "scores_valid.pt", "scores_test.pt", "checkpoint.pt"]:
        assert (out / f).exists(), f
    assert (out / "train_log.csv").read_text().splitlines()[0] == "epoch,loss,valid_hits20,seconds,selected"


def test_missing_config_key_is_reported():
    num_nodes, split = two_cliques()
    cfg = {k: v for k, v in CFG.items() if k != "lr"}
    with pytest.raises(ValueError, match="lr"):
        GraphSAGEPredictor().fit(num_nodes, split, cfg, torch.Generator().manual_seed(0))


def test_sample_negatives_avoids_edges_and_self_loops():
    num_nodes, split = two_cliques()
    e = split["train"]["edge"]
    is_edge = torch.zeros(num_nodes, num_nodes, dtype=torch.bool)
    is_edge[e[:, 0], e[:, 1]] = True
    is_edge[e[:, 1], e[:, 0]] = True
    neg = sample_negatives(num_nodes, 500, is_edge, torch.Generator().manual_seed(0))
    assert neg.shape == (500, 2)
    assert (neg[:, 0] != neg[:, 1]).all()
    assert not is_edge[neg[:, 0], neg[:, 1]].any()
    again = sample_negatives(num_nodes, 500, is_edge, torch.Generator().manual_seed(0))
    assert torch.equal(neg, again)  # reproducible from the generator


def test_sample_negatives_fails_on_complete_graph():
    is_edge = torch.ones(3, 3, dtype=torch.bool)
    with pytest.raises(ValueError, match="no negative pairs"):
        sample_negatives(3, 4, is_edge, torch.Generator().manual_seed(0))
