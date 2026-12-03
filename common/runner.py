"""load -> fit -> score -> evaluate -> save, for one method, scenario and seed."""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import torch

from common.data import load_ddi
from common.evaluate import evaluate
from common.interface import FAMILIES, LinkPredictor
from common.io import results_dir, save_results
from common.seed import set_seed

BATCH = 65_536
_REPO = Path(__file__).resolve().parents[1]


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=_REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _hardware() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return f"cpu ({platform.machine()})"


@torch.no_grad()
def score_in_batches(predictor: LinkPredictor, pairs: torch.Tensor, batch: int = BATCH) -> torch.Tensor:
    out = []
    for i in range(0, pairs.shape[0], batch):
        chunk = pairs[i:i + batch]
        s = torch.as_tensor(predictor.score(chunk)).reshape(-1).float().cpu()
        if s.shape[0] != chunk.shape[0]:
            raise ValueError(f"{predictor.name}.score returned {s.shape[0]} scores for {chunk.shape[0]} pairs")
        out.append(s)
    return torch.cat(out)


def run(predictor: LinkPredictor, cfg: dict, scenario: str, seed: int, results_root: str = "results",
        data_root: str = "data", loader=load_ddi, overwrite: bool = False) -> dict:
    if predictor.family not in FAMILIES:
        raise ValueError(f"{type(predictor).__name__}.family={predictor.family!r}; must be one of {FAMILIES}")
    if not predictor.name:
        raise ValueError(f"{type(predictor).__name__}.name must be set")
    out_dir = results_dir(results_root, predictor.family, predictor.name, scenario, seed)
    if (out_dir / "metrics.json").exists() and not overwrite:  # fail before spending time on training
        raise FileExistsError(f"{out_dir} already has results; pass overwrite=True (CLI: --overwrite)")

    try:
        json.dumps(cfg)
    except TypeError as e:  # fail now, not after a long training run
        raise TypeError(f"config must be JSON-serializable (it is saved in metrics.json): {e}") from None

    generator = set_seed(seed)
    num_nodes, split = loader(scenario, seed, data_root)
    # fit sees train and valid only, as copies: it can neither read test nor alter what gets evaluated.
    fit_split = {p: {k: v.clone() for k, v in split[p].items()} for p in ("train", "valid")}

    t0 = time.perf_counter()
    log_rows = predictor.fit(num_nodes, fit_split, cfg, generator)
    train_seconds = time.perf_counter() - t0
    if not isinstance(log_rows, list) or not all(isinstance(r, dict) for r in log_rows):
        raise TypeError(f"{predictor.name}.fit must return a list of dicts (log rows), got {type(log_rows).__name__}")

    t0 = time.perf_counter()
    scores = {p: {"pos": score_in_batches(predictor, split[p]["edge"]),
                  "neg": score_in_batches(predictor, split[p]["edge_neg"])} for p in ("valid", "test")}
    inference_seconds = time.perf_counter() - t0

    # Train Hits as in the OGB examples: a seeded sample of training edges, the size of valid, vs valid negatives.
    train_edges = split["train"]["edge"]
    n = min(train_edges.shape[0], split["valid"]["edge"].shape[0])
    sample = train_edges[torch.randperm(train_edges.shape[0], generator=generator)[:n]]
    hits = {"train": evaluate(score_in_batches(predictor, sample), scores["valid"]["neg"]),
            "valid": evaluate(scores["valid"]["pos"], scores["valid"]["neg"]),
            "test": evaluate(scores["test"]["pos"], scores["test"]["neg"])}

    metrics = {
        "method": predictor.name, "family": predictor.family, "deep_dive": bool(predictor.deep_dive),
        "scenario": scenario, "seed": seed, "hits": hits,
        "train_seconds": round(train_seconds, 3), "inference_seconds": round(inference_seconds, 3),
        "num_params": int(predictor.num_params()), "hardware": _hardware(), "config": cfg,
        "git_commit": _git_commit(),
    }
    save_results(out_dir, metrics, scores, log_rows, predictor.state_dict_for_checkpoint(), overwrite=overwrite)
    return metrics
