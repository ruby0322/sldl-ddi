import json

import pytest
import torch

from common.data import train_edge_index
from common.interface import LinkPredictor
from common.io import results_dir
from common.runner import run

METRIC_KEYS = {"method", "family", "deep_dive", "scenario", "seed", "hits", "train_seconds",
               "inference_seconds", "num_params", "hardware", "config", "git_commit"}


class DegreePredictor(LinkPredictor):
    """Test double: score = deg(u) + deg(v) on the training graph."""
    name = "degree"
    family = "other"

    def fit(self, num_nodes, split, cfg, generator):
        ei = train_edge_index(split)
        self.deg = torch.bincount(ei[0], minlength=num_nodes).float()
        return [{"epoch": 0, "loss": 0.0, "valid_hits20": 0.0, "seconds": 0.0}]

    def score(self, pairs):
        return self.deg[pairs[:, 0]] + self.deg[pairs[:, 1]]


@pytest.fixture
def toy_loader(toy_split):
    return lambda scenario, seed, root: toy_split


def test_run_writes_contract_files(tmp_path, toy_loader):
    metrics = run(DegreePredictor(), {"lr": 0.1}, "official", 0, results_root=str(tmp_path), loader=toy_loader)
    out = results_dir(str(tmp_path), "other", "degree", "official", 0)
    for f in ["metrics.json", "train_log.csv", "scores_valid.pt", "scores_test.pt"]:
        assert (out / f).exists(), f
    saved = json.loads((out / "metrics.json").read_text())
    assert set(saved) == METRIC_KEYS
    assert saved == json.loads(json.dumps(metrics))
    assert saved["config"] == {"lr": 0.1} and saved["family"] == "other" and saved["deep_dive"] is False
    for part in ["train", "valid", "test"]:
        assert set(saved["hits"][part]) == {"10", "20", "50"}
        assert all(0.0 <= v <= 1.0 for v in saved["hits"][part].values())
    assert "valid_hits20" in (out / "train_log.csv").read_text().splitlines()[0]


def test_scores_shapes_match_split(tmp_path, toy_loader):
    run(DegreePredictor(), {}, "official", 0, results_root=str(tmp_path), loader=toy_loader)
    scores = torch.load(results_dir(str(tmp_path), "other", "degree", "official", 0) / "scores_test.pt")
    assert scores["pos"].shape == (3,) and scores["neg"].shape == (4,)


def test_refuses_overwrite(tmp_path, toy_loader):
    run(DegreePredictor(), {}, "official", 0, results_root=str(tmp_path), loader=toy_loader)
    with pytest.raises(FileExistsError):
        run(DegreePredictor(), {}, "official", 0, results_root=str(tmp_path), loader=toy_loader)
    run(DegreePredictor(), {}, "official", 0, results_root=str(tmp_path), loader=toy_loader, overwrite=True)


def test_invalid_family_rejected(tmp_path, toy_loader):
    class Bad(DegreePredictor):
        family = "gnns"

    with pytest.raises(ValueError, match="family"):
        run(Bad(), {}, "official", 0, results_root=str(tmp_path), loader=toy_loader)


class FixedScorePredictor(LinkPredictor):
    """Score = node id of the pair's larger endpoint / 100, so Hits are hand-computable."""
    name = "fixed"
    family = "other"

    def fit(self, num_nodes, split, cfg, generator):
        return []

    def score(self, pairs):
        return pairs.max(dim=1).values.float() / 100


def _big_split():
    # 120 nodes. Negatives are pairs (0, k) for k = 1..60 -> scores 0.01..0.60.
    # Valid positives (k, 100 + k) for k = 0..9 -> scores 1.00..1.09, all above every negative.
    # Test positives (k + 1, k + 30) for k = 0..9 -> scores 0.30..0.39: 10 hits only when K >= 31.
    t = lambda rows: torch.tensor(rows, dtype=torch.long)
    neg = t([[0, k] for k in range(1, 61)])
    return 120, {
        "train": {"edge": t([[k, 110 + k] for k in range(10)])},       # scores 1.10..1.19 -> always hits
        "valid": {"edge": t([[k, 100 + k] for k in range(10)]), "edge_neg": neg},
        "test": {"edge": t([[k + 1, k + 30] for k in range(10)]), "edge_neg": neg.clone()},
    }


def test_run_hits_are_exact(tmp_path):
    split = _big_split()
    m = run(FixedScorePredictor(), {}, "official", 0, results_root=str(tmp_path), loader=lambda s, d, r: split)
    assert m["hits"]["train"] == {"10": 1.0, "20": 1.0, "50": 1.0}
    assert m["hits"]["valid"] == {"10": 1.0, "20": 1.0, "50": 1.0}
    # k-th highest negative: K=10 -> 0.51, K=20 -> 0.41, K=50 -> 0.11; test scores are 0.30..0.39
    assert m["hits"]["test"] == {"10": 0.0, "20": 0.0, "50": 1.0}


def test_fit_never_sees_test_and_cannot_corrupt_eval(tmp_path):
    seen = {}

    class Snooper(FixedScorePredictor):
        def fit(self, num_nodes, split, cfg, generator):
            seen["parts"] = set(split)
            split["valid"]["edge"].zero_()          # in-place damage must not reach the evaluation
            return []

    m = run(Snooper(), {}, "official", 0, results_root=str(tmp_path), loader=lambda s, d, r: _big_split())
    assert seen["parts"] == {"train", "valid"}
    assert m["hits"]["valid"] == {"10": 1.0, "20": 1.0, "50": 1.0}


def test_bad_fit_return_leaves_no_results(tmp_path, toy_loader):
    class Forgetful(DegreePredictor):
        def fit(self, num_nodes, split, cfg, generator):
            super().fit(num_nodes, split, cfg, generator)   # forgot to return the log rows

    with pytest.raises(TypeError, match="list of dicts"):
        run(Forgetful(), {}, "official", 0, results_root=str(tmp_path), loader=toy_loader)
    assert not results_dir(str(tmp_path), "other", "degree", "official", 0).exists()


def test_non_json_config_fails_before_training(tmp_path, toy_loader):
    calls = []

    class Counting(DegreePredictor):
        def fit(self, *a):
            calls.append(1)
            return super().fit(*a)

    with pytest.raises(TypeError, match="JSON"):
        run(Counting(), {"device": torch.device("cpu")}, "official", 0, results_root=str(tmp_path), loader=toy_loader)
    assert calls == []
