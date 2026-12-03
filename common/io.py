"""The only writer of result files, so every method's output has the same layout and keys."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import torch

LOG_FIELDS = ["epoch", "loss", "valid_hits20", "seconds"]


def results_dir(root: str, family: str, method: str, scenario: str, seed: int) -> Path:
    return Path(root) / family / method / scenario / f"seed{seed}"


def save_results(out_dir: Path, metrics: dict, scores: dict[str, dict[str, torch.Tensor]],
                 log_rows: list[dict], checkpoint: dict | None = None, overwrite: bool = False) -> None:
    """Write metrics.json, train_log.csv, scores_valid.pt, scores_test.pt and optionally checkpoint.pt."""
    out_dir = Path(out_dir)
    if (out_dir / "metrics.json").exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already has results; pass overwrite=True (CLI: --overwrite) to replace them")
    out_dir.mkdir(parents=True, exist_ok=True)
    # metrics.json is the "results exist" marker, so it is written last and atomically:
    # a crash part-way never leaves a run that looks finished.
    text = json.dumps(metrics, indent=2, ensure_ascii=False) + "\n"
    fields = LOG_FIELDS + sorted({k for row in log_rows for k in row} - set(LOG_FIELDS))
    with open(out_dir / "train_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(log_rows)
    for part in ("valid", "test"):
        torch.save({k: v.detach().cpu() for k, v in scores[part].items()}, out_dir / f"scores_{part}.pt")
    if checkpoint is not None:
        torch.save(checkpoint, out_dir / "checkpoint.pt")
    tmp = out_dir / "metrics.json.tmp"
    tmp.write_text(text)
    os.replace(tmp, out_dir / "metrics.json")
