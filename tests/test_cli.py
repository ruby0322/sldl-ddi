import json

import pytest

from common.cli import main, parse_seeds
from common.io import results_dir


def test_parse_seeds():
    assert parse_seeds("0-4") == [0, 1, 2, 3, 4]
    assert parse_seeds("0,2,5") == [0, 2, 5]
    assert parse_seeds("3") == [3]
    with pytest.raises(ValueError):
        parse_seeds("4-1")


def test_cli_runs_random_baseline_on_toy(tmp_path, toy_split, capsys):
    main(["--method", "methods.other.random_baseline.model:RandomPredictor",
          "--config", "methods/other/random_baseline/config.yaml",
          "--scenario", "official", "--seeds", "0-1", "--results-root", str(tmp_path)],
         loader=lambda scenario, seed, root: toy_split)
    for seed in (0, 1):
        m = json.loads((results_dir(str(tmp_path), "other", "random_baseline", "official", seed) / "metrics.json").read_text())
        assert m["method"] == "random_baseline" and m["seed"] == seed
    out = capsys.readouterr().out
    assert "seed=0" in out and "seed=1" in out and "test@20 mean" in out


def test_random_predictor_is_symmetric():
    import torch
    from methods.other.random_baseline.model import RandomPredictor

    p = RandomPredictor()
    p.fit(8, {}, {}, torch.Generator().manual_seed(0))
    pairs = torch.tensor([[1, 5], [2, 7]])
    assert torch.equal(p.score(pairs), p.score(pairs.flip(1)))
