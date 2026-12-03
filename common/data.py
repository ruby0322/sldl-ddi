"""ogbl-ddi loader and evaluation scenarios.

The only place in the project that downloads, reads or splits data. Every method receives the same
`(num_nodes, split)` for a given (scenario, seed), so results are comparable across methods.

Scenarios
    official   OGB split as shipped (protein-target split).
    edges<r>   official split, but only a fraction r (0 < r <= 1) of the training edges, e.g. edges0.5.
    random     all positive edges re-split at random with the official sizes; fresh valid/test negatives.

Pre-download (e.g. on a new machine):  python -m common.data --download
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import re
import shutil
from pathlib import Path

import numpy as np
import torch

Split = dict[str, dict[str, torch.Tensor]]

DDI_URL = "http://snap.stanford.edu/ogb/data/linkproppred/ddi.zip"
DDI_DIR = "ogbl_ddi"
NUM_NODES = 4267
NUM_EDGES = 1_334_889

# OGB stores its split files as pickled numpy arrays. PyTorch >= 2.6 loads with weights_only=True and
# refuses them; instead of turning that safety off we allow exactly the numpy types these files need.
_NUMPY_SAFE_GLOBALS = [
    (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
    np.ndarray,
    np.dtype,
    type(np.dtype(np.int64)),
]

# Split randomness uses seed + SPLIT_SEED_OFFSET so it never shares a stream with the generator
# set_seed(seed) hands to methods (or with torch's global RNG, which set_seed also seeds with `seed`).
SPLIT_SEED_OFFSET = 1_000_003

_SCENARIO = re.compile(r"^edges(\d+(?:\.\d+)?)$")


def parse_scenario(name: str) -> tuple[str, float | None]:
    """'official' -> ('official', None); 'edges0.5' -> ('edges', 0.5); 'random' -> ('random', None)."""
    if name in ("official", "random"):
        return name, None
    m = _SCENARIO.match(name)
    if m:
        ratio = float(m.group(1))
        if 0 < ratio <= 1:
            return "edges", ratio
        raise ValueError(f"scenario {name!r}: training-edge ratio must be in (0, 1], got {ratio}")
    raise ValueError(f"unknown scenario {name!r}; use 'official', 'edges<r>' (e.g. edges0.5) or 'random'")


def download(root: str = "data") -> Path:
    """Download and unpack the official ogbl-ddi zip into <root>/ogbl_ddi (no-op if already there)."""
    target = Path(root) / DDI_DIR
    if (target / "split" / "target" / "train.pt").exists():
        return target
    from ogb.utils.url import download_url, extract_zip

    Path(root).mkdir(parents=True, exist_ok=True)
    zip_path = download_url(DDI_URL, root)
    extract_zip(zip_path, root)
    os.unlink(zip_path)
    extracted = Path(root) / "ddi"
    if target.exists():
        shutil.rmtree(target)
    extracted.rename(target)
    return target


def _load_official(root: str) -> tuple[int, Split]:
    base = download(root)
    with gzip.open(base / "raw" / "num-node-list.csv.gz", "rt") as f:
        num_nodes = int(f.read().split()[0])
    split: Split = {}
    for part in ("train", "valid", "test"):
        with torch.serialization.safe_globals(_NUMPY_SAFE_GLOBALS):
            raw = torch.load(base / "split" / "target" / f"{part}.pt", weights_only=True)
        split[part] = {k: torch.as_tensor(np.asarray(v), dtype=torch.long) for k, v in raw.items()}
    return num_nodes, split


def _copy_eval(split: Split) -> Split:
    return {p: dict(split[p]) for p in ("valid", "test")}


def subsample_train(split: Split, ratio: float, seed: int) -> Split:
    """Keep round(ratio * E_train) training edges chosen with a seeded generator; valid/test unchanged."""
    if not 0 < ratio <= 1:
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")
    edges = split["train"]["edge"]
    g = torch.Generator().manual_seed(seed + SPLIT_SEED_OFFSET)
    keep = torch.randperm(edges.shape[0], generator=g)[: round(ratio * edges.shape[0])]
    return {"train": {"edge": edges[keep.sort().values]}, **_copy_eval(split)}


def _pair_keys(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Orientation-free id of each pair: min * n + max."""
    lo, hi = edges.min(dim=1).values, edges.max(dim=1).values
    return lo * num_nodes + hi


def random_resplit(split: Split, num_nodes: int, seed: int) -> Split:
    """Pool all positives, reshuffle into the official sizes, and draw fresh valid/test negatives."""
    g = torch.Generator().manual_seed(seed + SPLIT_SEED_OFFSET)
    parts = ("train", "valid", "test")
    sizes = [split[p]["edge"].shape[0] for p in parts]
    pos = torch.cat([split[p]["edge"] for p in parts])
    pos = pos[torch.randperm(pos.shape[0], generator=g)]
    chunks = torch.split(pos, sizes)
    out: Split = {p: {"edge": c} for p, c in zip(parts, chunks)}

    taken = set(_pair_keys(pos, num_nodes).tolist())
    for p in ("valid", "test"):
        need = split[p]["edge_neg"].shape[0]
        found: list[torch.Tensor] = []
        count = 0
        while count < need:
            cand = torch.randint(0, num_nodes, (2 * (need - count) + 16, 2), generator=g)
            cand = cand[cand[:, 0] != cand[:, 1]]
            keep = []
            for key, row in zip(_pair_keys(cand, num_nodes).tolist(), cand):
                if key not in taken:
                    taken.add(key)
                    keep.append(row)
                    if count + len(keep) == need:
                        break
            if keep:
                found.append(torch.stack(keep))
                count += len(keep)
        out[p]["edge_neg"] = torch.cat(found)
    return out


def train_edge_index(split: Split) -> torch.Tensor:
    """Training edges in both directions, shape [2, 2 * E_train], for message passing / neighbour counts."""
    e = split["train"]["edge"].t()
    return torch.cat([e, e.flip(0)], dim=1)


def split_fingerprint(split: Split) -> str:
    """16-hex sha256 of every split tensor (parts in train/valid/test order, keys sorted).

    Teammates compare this to check they are evaluating on byte-identical data.
    """
    h = hashlib.sha256()
    for part in ("train", "valid", "test"):
        for key in sorted(split.get(part, {})):
            h.update(f"{part}/{key}".encode())
            h.update(split[part][key].to(torch.int64).contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def load_ddi(scenario: str = "official", seed: int = 0, root: str = "data") -> tuple[int, Split]:
    """Return (num_nodes, split) for a scenario. Same (scenario, seed) -> identical split on every machine."""
    kind, ratio = parse_scenario(scenario)
    num_nodes, split = _load_official(root)
    if kind == "edges":
        split = subsample_train(split, ratio, seed)
    elif kind == "random":
        split = random_resplit(split, num_nodes, seed)
    return num_nodes, split


def _main() -> None:
    ap = argparse.ArgumentParser(description="Download and check ogbl-ddi.")
    ap.add_argument("--download", action="store_true", help="download (if needed) and verify the dataset")
    ap.add_argument("--root", default="data")
    args = ap.parse_args()
    if not args.download:
        ap.print_help()
        return
    num_nodes, split = load_ddi("official", root=args.root)
    total = sum(split[p]["edge"].shape[0] for p in ("train", "valid", "test"))
    ok = num_nodes == NUM_NODES and total == NUM_EDGES
    print(f"ogbl-ddi at {Path(args.root) / DDI_DIR}: {num_nodes} nodes, {total} edges -> {'OK' if ok else 'MISMATCH'}")
    for p in ("train", "valid", "test"):
        print(f"  {p}: " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in split[p].items()))
    if not ok:
        raise SystemExit(f"expected {NUM_NODES} nodes and {NUM_EDGES} edges")


if __name__ == "__main__":
    _main()
