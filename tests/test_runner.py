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
