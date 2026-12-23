"""Run the methods missing from the fixed Official seed-0 Quick Demo."""
import argparse
from importlib import import_module

import torch
import yaml

from common.data import load_ddi, split_fingerprint
from common.io import results_dir
from common.runner import run
from demo.contract import FINGERPRINT, ROOT, RUN

METHODS = {
    "common_neighbors": ("link_prediction", "CommonNeighborsPredictor"),
    "resource_allocation": ("link_prediction", "ResourceAllocationPredictor"),
    "power_law_cn": ("link_prediction", "PowerLawCNPredictor"),
    "local_path": ("link_prediction", "LocalPathPredictor"),
    "random_baseline": ("other", "RandomPredictor"),
    "deepwalk": ("node_embedding", "DeepWalkPredictor"),
    "gcn": ("gnn", "GCNPredictor"),
    "node2vec_ep300": ("node_embedding", "Node2VecEp300Predictor"),
}


def quick_config(family, method, device):
    folder = ROOT / "methods" / family / method
    config = folder / "config.yaml"
    if family == "node_embedding":
        variant = "deepwalk" if method == "deepwalk" else "ep300"
        config = folder.parent / "node2vec" / f"config_{variant}.yaml"
    cfg = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    if family == "node_embedding":
        cfg.update(scorer_epochs=30, eval_every=5, num_workers=0, device=device)
        if method == "deepwalk":
            cfg["embedding_epochs"] = 10
    elif family == "gnn":
        cfg.update(epochs=5, device=device)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", action="append", choices=METHODS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    root = ROOT / "demo/quick_runs" / RUN
    if not root.is_dir():
        raise FileNotFoundError(f"Expected existing Quick Demo directory: {root}")
    dataset = load_ddi("official", 0, str(ROOT / "data"))
    if split_fingerprint(dataset[1]) != FINGERPRINT:
        raise ValueError("Unexpected Official split for the Quick Demo")
    failures = []
    for method in args.method or METHODS:
        family, cls = METHODS[method]
        out = results_dir(str(root), family, method, "official", 0)
        if (out / "metrics.json").is_file():
            print(f"SKIP {method}: already complete", flush=True)
            continue
        try:
            cfg = quick_config(family, method, args.device)
            print(f"START {method}: {cfg}", flush=True)
            predictor = getattr(import_module(f"methods.{family}.{method}.model"), cls)()
            result = run(predictor, cfg, "official", 0, str(root), loader=lambda *_: dataset)
            print(f"DONE {method}: valid Hits@20={result['hits']['valid']['20']:.4%}, "
                  f"test Hits@20={result['hits']['test']['20']:.4%}, {result['train_seconds']:.1f}s", flush=True)
        except Exception as error:
            failures.append(method)
            print(f"FAILED {method}: {type(error).__name__}: {error}", flush=True)
    if failures:
        raise SystemExit("Incomplete methods: " + ", ".join(failures))


if __name__ == "__main__":
    main()
