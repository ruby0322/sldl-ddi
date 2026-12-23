"""Smoke tests for the node2vec method on the 8-node toy split — no download, seconds to run.

These check the LinkPredictor contract (shapes, symmetry, log rows, no test leakage), not quality:
eight nodes cannot teach an embedding anything. Real quality lives in results/ and the README.
"""
from __future__ import annotations

import pytest
import torch

from methods.node_embedding.deepwalk.model import DeepWalkPredictor
from methods.node_embedding.node2vec.model import LinkMLP, Node2VecPredictor

# Tiny but structurally valid: walk_length >= context_size, a couple of epochs of each stage.
TINY_CFG = {
    "embedding_dim": 8,
    "walk_length": 4,
    "context_size": 3,
    "walks_per_node": 2,
    "p": 1.0,
    "q": 2.0,
    "embedding_epochs": 2,
    "embedding_batch_size": 4,
    "num_workers": 0,
    "hidden_channels": 8,
    "num_layers": 2,
    "scorer_epochs": 3,
    "scorer_batch_size": 8,
    "patience": 10,
    "device": "cpu",
}


def _fit(cls, toy_split, **overrides):
    num_nodes, split = toy_split
    fit_split = {p: {k: v.clone() for k, v in split[p].items()} for p in ("train", "valid")}
    model = cls()
    log = model.fit(num_nodes, fit_split, {**TINY_CFG, **overrides}, torch.Generator().manual_seed(0))
    return model, log, num_nodes, split


def test_fit_returns_log_rows_for_both_stages(toy_split):
    _, log, _, _ = _fit(Node2VecPredictor, toy_split)
    assert len(log) == TINY_CFG["embedding_epochs"] + TINY_CFG["scorer_epochs"]
    for row in log:
        assert {"epoch", "loss", "valid_hits20", "seconds"} <= row.keys()
        assert isinstance(row["loss"], float) and row["seconds"] >= 0
    assert [r["epoch"] for r in log] == list(range(1, len(log) + 1))
    stages = [r["stage"] for r in log]
    assert stages == ["embedding"] * 2 + ["scorer"] * 3
    # Stage 1 is unsupervised, so it reports no valid score; stage 2 reports one every epoch.
    assert all(r["valid_hits20"] is None for r in log if r["stage"] == "embedding")
    assert all(isinstance(r["valid_hits20"], float) for r in log if r["stage"] == "scorer")


def test_score_shape_and_range(toy_split):
    model, _, _, split = _fit(Node2VecPredictor, toy_split)
    pairs = split["test"]["edge"]
    scores = model.score(pairs)
    assert scores.shape == (pairs.shape[0],)
    assert scores.dtype == torch.float32 and scores.device.type == "cpu"
    assert torch.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()


def test_score_is_symmetric_in_the_pair(toy_split):
    """The interface requires it; the Hadamard product z_u * z_v gives it for free."""
    model, _, _, split = _fit(Node2VecPredictor, toy_split)
    pairs = torch.cat([split["valid"]["edge"], split["test"]["edge"]])
    forward = model.score(pairs)
    backward = model.score(pairs.flip(1))
    assert torch.equal(forward, backward)


def test_score_accepts_cpu_tensors_while_model_is_on_its_own_device(toy_split):
    model, _, _, split = _fit(Node2VecPredictor, toy_split)
    pairs = split["test"]["edge"].cpu()
    assert model.score(pairs).shape == (pairs.shape[0],)


def test_num_params_counts_embeddings_and_mlp(toy_split):
    model, _, num_nodes, _ = _fit(Node2VecPredictor, toy_split)
    mlp = sum(p.numel() for p in model.mlp.parameters())
    assert model.num_params() == num_nodes * TINY_CFG["embedding_dim"] + mlp
    assert model.num_params() > 0


def test_checkpoint_holds_embeddings_and_scorer(toy_split):
    model, _, num_nodes, _ = _fit(Node2VecPredictor, toy_split)
    ckpt = model.state_dict_for_checkpoint()
    assert set(ckpt) == {"embedding", "mlp"}
    assert ckpt["embedding"].shape == (num_nodes, TINY_CFG["embedding_dim"])
    assert ckpt["embedding"].device.type == "cpu"
    assert ckpt["mlp"]


def test_early_stopping_keeps_the_best_valid_weights(toy_split):
    model, log, _, _ = _fit(Node2VecPredictor, toy_split, scorer_epochs=6)
    scored = [r["valid_hits20"] for r in log if r["stage"] == "scorer"]
    assert model.best_valid_hits20 == pytest.approx(max(scored))
    assert 1 <= model.best_epoch <= len(scored)


def test_patience_stops_training_early(toy_split):
    """With patience 0 every non-improving epoch ends the run, so the log must be short."""
    _, log, _, _ = _fit(Node2VecPredictor, toy_split, scorer_epochs=50, patience=1)
    assert len(log) < 2 + 50


def test_uniform_negatives_also_run(toy_split):
    model, _, _, split = _fit(Node2VecPredictor, toy_split, negatives="uniform")
    assert torch.isfinite(model.score(split["test"]["edge"])).all()


def test_deepwalk_is_node2vec_with_unbiased_walks(toy_split):
    """p = q = 1 goes through PyG's own (pyg_lib) kernel and must train just the same."""
    model, log, _, split = _fit(DeepWalkPredictor, toy_split, p=1.0, q=1.0)
    assert model.name == "deepwalk" and model.family == "node_embedding"
    assert not model.deep_dive
    assert isinstance(model, Node2VecPredictor)
    assert len(log) == 5
    assert torch.isfinite(model.score(split["test"]["edge"])).all()


def test_fit_never_touches_test_edges(toy_split):
    """fit is handed train and valid only; make sure nothing reaches for a 'test' key."""
    num_nodes, split = toy_split
    fit_split = {p: {k: v.clone() for k, v in split[p].items()} for p in ("train", "valid")}
    model = Node2VecPredictor()
    model.fit(num_nodes, fit_split, TINY_CFG, torch.Generator().manual_seed(0))
    assert "test" not in fit_split


def test_non_edge_negatives_avoid_training_edges(toy_split):
    """On the toy graph, 10 of 28 possible pairs are train edges — collisions must be resampled."""
    model, _, num_nodes, split = _fit(Node2VecPredictor, toy_split)
    neg = model._sample_negatives(500, model.cfg, torch.Generator().manual_seed(1))
    assert neg.shape == (500, 2)
    assert (neg[:, 0] != neg[:, 1]).all()
    train_keys = set((split["train"]["edge"].min(1).values * num_nodes
                      + split["train"]["edge"].max(1).values).tolist())
    drawn = (neg.min(1).values * num_nodes + neg.max(1).values).cpu().tolist()
    assert not (set(drawn) & train_keys)


def test_walk_bias_is_actually_applied():
    """q > 1 must really bend the walk, and match node2vec's transition probabilities.

    Guards against the silent failure mode described in `_walk_backend`: torch_cluster's biased
    kernel returns *uniform* walks outside p = 1, q >= 1 instead of raising, which would publish
    DeepWalk numbers under the node2vec name.

    Graph: triangle 0-1-2, bridge 2-3, triangle 3-4-5. A walk sitting on node 2 having arrived
    from node 1 may go back to 1 (d=0, weight 1/p), stay next to it at 0 (d=1, weight 1), or step
    away over the bridge to 3 (d=2, weight 1/q).
    """
    import torch_cluster  # noqa: F401
    from torch_geometric.index import index2ptr
    from torch_geometric.utils import sort_edge_index

    edges = torch.tensor([[0, 1, 0, 2, 1, 2, 2, 3, 3, 4, 3, 5, 4, 5],
                          [1, 0, 2, 0, 2, 1, 3, 2, 4, 3, 5, 3, 5, 4]])
    row, col = sort_edge_index(edges, num_nodes=6)
    rowptr = index2ptr(row, 6)

    def away_probability(p: float, q: float) -> float:
        torch.manual_seed(0)
        start = torch.full((200_000,), 1, dtype=torch.long)
        out = torch.ops.torch_cluster.random_walk(rowptr, col, start, 2, p, q)
        walks = out[0] if isinstance(out, (tuple, list)) else out
        walks = walks[walks[:, 1] == 2]  # keep those whose first step was 1 -> 2
        return (walks[:, 2] == 3).float().mean().item()

    for q in (1.0, 2.0, 4.0):
        expected = (1 / q) / (1 / 1.0 + 1 + 1 / q)  # p = 1
        assert away_probability(1.0, q) == pytest.approx(expected, abs=0.01), f"q={q}"

    # q = 4 must visibly suppress the bridge step relative to unbiased walking.
    assert away_probability(1.0, 4.0) < away_probability(1.0, 1.0) - 0.1


@pytest.mark.parametrize("p,q", [(1.0, 0.5), (1.0, 0.25), (2.0, 1.0), (0.5, 0.5)])
def test_untrustworthy_pq_is_refused(toy_split, p, q):
    """Settings where the kernel silently goes uniform must fail loudly instead."""
    with pytest.raises(ValueError, match="biased walks"):
        _fit(Node2VecPredictor, toy_split, p=p, q=q)


def test_link_mlp_is_symmetric_and_shaped(toy_split):
    mlp = LinkMLP(4, 6, 3, 0.0).eval()
    a, b = torch.randn(7, 4), torch.randn(7, 4)
    assert mlp(a, b).shape == (7,)
    assert torch.allclose(mlp(a, b), mlp(b, a), atol=1e-6)


def test_link_mlp_rejects_a_single_layer():
    with pytest.raises(ValueError, match="num_layers"):
        LinkMLP(4, 6, 1, 0.0)
