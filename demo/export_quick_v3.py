"""Export fixed-case scores and provenance from the completed supplemental Quick runs."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

from common.data import load_ddi, split_fingerprint
from common.evaluate import evaluate
from demo.case_export import PAIRS, find_row
from demo.complete_quick_runs import METHODS
from demo.contract import FINGERPRINT, ROOT, RUN


def export():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    _, split = load_ddi("official", 0, str(ROOT / "data"))
    fingerprint = split_fingerprint(split)
    if fingerprint != FINGERPRINT:
        raise ValueError("Unexpected Official split")

    valid = split["valid"]
    indices = {}
    for key, (ids, pool, expected) in PAIRS.items():
        row = find_row(valid[pool], ids, pool)
        if row != expected:
            raise ValueError(f"Unexpected validation row for {key}: {row}")
        indices[key] = ("pos" if pool == "edge" else "neg", row)

    runs = []
    for method, (family, _) in METHODS.items():
        folder = ROOT / "demo/quick_runs" / RUN / family / method / "official/seed0"
        metrics_path = folder / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if tuple(metrics[key] for key in ("family", "method", "scenario", "seed")) != (family, method, "official", 0):
            raise ValueError(f"Unexpected Quick run metadata: {metrics_path}")
        scores_path = folder / "scores_valid.pt"
        scores = torch.load(scores_path, weights_only=True, map_location="cpu")
        for pool, key in (("pos", "edge"), ("neg", "edge_neg")):
            if scores[pool].shape != (len(valid[key]),) or not torch.isfinite(scores[pool]).all():
                raise ValueError(f"Invalid {pool} shape or score: {scores_path}")
        for k, hits in evaluate(**scores).items():
            if not math.isclose(hits, metrics["hits"]["valid"][k], rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"Saved validation Hits@{k} differs: {metrics_path}")
        log_path = folder / "train_log.csv"
        with log_path.open(encoding="utf-8", newline="") as handle:
            epochs = {}
            for row in csv.DictReader(handle):
                stage = row.get("stage") or "train"
                epochs[stage] = epochs.get(stage, 0) + 1
        score_kind = {"link_prediction": "topology", "gnn": "logit",
                      "node_embedding": "sigmoid", "other": "baseline"}[family]
        runs.append({
            "method": method, "family": family, "scoreKind": score_kind,
            "scores": {key: float(scores[pool][row]) for key, (pool, row) in indices.items()},
            "threshold20": float(scores["neg"].topk(20).values[-1]),
            "hits20": {part: metrics["hits"][part]["20"] for part in ("valid", "test")},
            "config": metrics["config"], "completedEpochs": epochs,
            "source": {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
                       for path in (metrics_path, scores_path, log_path)},
        })
    return {"quickRunId": RUN, "scenario": "official", "seed": 0,
            "splitFingerprint": fingerprint, "runs": runs}


if __name__ == "__main__":
    output = ROOT / "demo/quick_v3.json"
    payload = json.dumps(export(), indent=2, allow_nan=False) + "\n"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(output)
