"""Run any method on any scenario for several seeds, with the shared loader, evaluator and result format.

    python -m common.cli --method methods.other.random_baseline.model:RandomPredictor \
        --config methods/other/random_baseline/config.yaml --scenario official --seeds 0-4
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import torch
import yaml

from common.data import load_ddi
from common.runner import run


def parse_seeds(text: str) -> list[int]:
    """'0-4' -> [0, 1, 2, 3, 4]; '0,2,5' -> [0, 2, 5]; '3' -> [3]."""
    if "-" in text:
        lo, hi = (int(x) for x in text.split("-", 1))
        if hi < lo:
            raise ValueError(f"seed range {text!r} is empty")
        return list(range(lo, hi + 1))
    return [int(x) for x in text.split(",") if x.strip()]


def _load_class(spec: str):
    module, _, cls = spec.partition(":")
    if not cls:
        raise ValueError(f"--method must look like package.module:ClassName, got {spec!r}")
    return getattr(importlib.import_module(module), cls)


def main(argv: list[str] | None = None, loader=load_ddi) -> list[dict]:
    ap = argparse.ArgumentParser(description="Train and evaluate one method on ogbl-ddi.")
    ap.add_argument("--method", required=True, help="package.module:ClassName of a LinkPredictor subclass")
    ap.add_argument("--config", help="YAML file with the method's hyperparameters")
    ap.add_argument("--scenario", default="official", help="official | edges<r> (e.g. edges0.5) | random")
    ap.add_argument("--seeds", default="0-4", help="e.g. 0-4 or 0,2,5 (default 0-4)")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--overwrite", action="store_true", help="replace existing results for these seeds")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text()) if args.config else {}
    cls = _load_class(args.method)
    all_metrics = []
    for seed in parse_seeds(args.seeds):
        m = run(cls(), cfg or {}, args.scenario, seed, results_root=args.results_root,
                data_root=args.data_root, loader=loader, overwrite=args.overwrite)
        all_metrics.append(m)
        print(f"{m['method']} {args.scenario} seed={seed} valid@20={m['hits']['valid']['20']:.4f} "
              f"test@20={m['hits']['test']['20']:.4f} ({m['train_seconds']:.1f}s train)", flush=True)
    test20 = torch.tensor([m["hits"]["test"]["20"] for m in all_metrics])
    std = test20.std().item() if len(test20) > 1 else 0.0
    print(f"{cls.name} {args.scenario} test@20 mean {test20.mean().item():.4f} ± {std:.4f} over {len(test20)} seeds")
    return all_metrics


if __name__ == "__main__":
    main()
