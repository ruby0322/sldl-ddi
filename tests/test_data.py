import pytest
import torch

from common.data import load_ddi, parse_scenario, random_resplit, subsample_train, train_edge_index


def _pairs(t):
    return {tuple(sorted(p)) for p in t.tolist()}


def test_parse_scenario():
    assert parse_scenario("official") == ("official", None)
    assert parse_scenario("edges0.5") == ("edges", 0.5)
    assert parse_scenario("edges1") == ("edges", 1.0)
    assert parse_scenario("random") == ("random", None)
    for bad in ["edges0", "edges1.5", "edges-0.2", "edgesabc", "foo", ""]:
        with pytest.raises(ValueError):
            parse_scenario(bad)


def test_subsample_train_keeps_fraction_and_eval_sets(toy_split):
    _, split = toy_split
    out = subsample_train(split, 0.5, seed=0)
    assert out["train"]["edge"].shape == (5, 2)
    assert _pairs(out["train"]["edge"]) <= _pairs(split["train"]["edge"])
    for part in ["valid", "test"]:
        for key in ["edge", "edge_neg"]:
            assert torch.equal(out[part][key], split[part][key])
    full = subsample_train(split, 1.0, seed=0)
    assert _pairs(full["train"]["edge"]) == _pairs(split["train"]["edge"])


def test_subsample_is_deterministic(toy_split):
    _, split = toy_split
    assert torch.equal(subsample_train(split, 0.5, 1)["train"]["edge"], subsample_train(split, 0.5, 1)["train"]["edge"])
    assert not torch.equal(subsample_train(split, 0.5, 1)["train"]["edge"], subsample_train(split, 0.5, 2)["train"]["edge"])


def test_random_resplit_sizes_and_disjoint(toy_split):
    n, split = toy_split
    out = random_resplit(split, n, seed=0)
    for part in split:
        for key in split[part]:
            assert out[part][key].shape == split[part][key].shape
    before = _pairs(split["train"]["edge"]) | _pairs(split["valid"]["edge"]) | _pairs(split["test"]["edge"])
    tr, va, te = (_pairs(out[p]["edge"]) for p in ["train", "valid", "test"])
    assert tr | va | te == before
    assert not (tr & va) and not (tr & te) and not (va & te)


def test_random_resplit_negatives_are_true_negatives(toy_split):
    n, split = toy_split
    out = random_resplit(split, n, seed=0)
    positives = _pairs(split["train"]["edge"]) | _pairs(split["valid"]["edge"]) | _pairs(split["test"]["edge"])
    negs = out["valid"]["edge_neg"].tolist() + out["test"]["edge_neg"].tolist()
    assert all(u != v for u, v in negs)
    neg_pairs = [tuple(sorted(p)) for p in negs]
    assert not set(neg_pairs) & positives
    assert len(neg_pairs) == len(set(neg_pairs))


def test_random_resplit_is_deterministic(toy_split):
    n, split = toy_split
    a, b = random_resplit(split, n, seed=3), random_resplit(split, n, seed=3)
    for part in a:
        for key in a[part]:
            assert torch.equal(a[part][key], b[part][key])


def test_train_edge_index_is_bidirectional(toy_split):
    _, split = toy_split
    ei = train_edge_index(split)
    assert ei.shape == (2, 20)
    cols = set(map(tuple, ei.t().tolist()))
    assert all((v, u) in cols for u, v in cols)


@pytest.mark.data
def test_load_official_counts():
    n, split = load_ddi("official", seed=0)
    assert n == 4267
    assert sum(split[p]["edge"].shape[0] for p in ["train", "valid", "test"]) == 1_334_889
    assert "edge_neg" in split["valid"] and "edge_neg" in split["test"]
    assert split["train"]["edge"].dtype == torch.long
