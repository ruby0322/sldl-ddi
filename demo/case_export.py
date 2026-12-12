"""Derive the graph and fixed validation cases from the shared data and saved scores."""
import json
import math

import torch

from common.data import load_ddi, split_fingerprint, train_edge_index
from common.evaluate import evaluate
from demo.contract import FINGERPRINT

NODES = {"A": 1145, "B": 3313, "C": 219, "X": 82, "Y": 1360, "D": 15}
PAIRS = {"AB": ((1145, 3313), "edge", 2130), "AC": ((1145, 219), "edge_neg", 16085),
         "AE": ((1145, 24), "edge_neg", 1997)}
METHODS = (
    ("link_prediction", "adamic_adar", "topology", {}, [.315133, .315133, 0], 93.192024,
     [52.550430, 59.060043, 11.924833, 11.275123]),
    ("node_embedding", "node2vec", "sigmoid", {"embedding_epochs": 10, "scorer_epochs": 30, "p": 1, "q": 4},
     [.166239, .118377, .217733], .975204, [.357448, .896823, .316317, .294074]),
    ("gnn", "graphsage", "logit", {"epochs": 5, "num_layers": 2},
     [.708179, -6.692142, -8.072626], 4.333312, [1.426431, 2.247967, .921717, 1.614172]),
)


def find_row(pairs, ids, pool):
    u, v = ids
    rows = torch.where(((pairs[:, 0] == u) & (pairs[:, 1] == v)) |
                       ((pairs[:, 0] == v) & (pairs[:, 1] == u)))[0]
    if rows.numel() != (1 if pool else 0):
        raise ValueError(f"Pair {ids}: expected {'one' if pool else 'no'} match, found {rows.numel()}")
    return int(rows.item()) if pool else None


def near(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"{label}: expected {expected}, found {actual}")


def export_cases(data_root, run_path, sources):
    base = data_root / "ogbl_ddi"
    for path in [base / "raw/num-node-list.csv.gz", *
                 (base / f"split/target/{part}.pt" for part in ("train", "valid", "test"))]:
        if not path.is_file():
            raise FileNotFoundError(path)
        sources.add(path)
    n, split = load_ddi("official", seed=0, root=str(data_root))
    fingerprint = split_fingerprint(split)
    if fingerprint != FINGERPRINT:
        raise ValueError(f"Official split: expected {FINGERPRINT}, found {fingerprint}")
    counts = {p: dict(pos=len(d["edge"]), neg=len(d["edge_neg"]) if "edge_neg" in d else None)
              for p, d in split.items()}
    i, j = train_edge_index(split)
    adj = torch.zeros((n, n), dtype=torch.bool)
    adj[i, j] = True
    adj.fill_diagonal_(False)
    degree = adj.sum(dim=1)
    if degree.sum().item() != 2 * counts["train"]["pos"]:
        raise ValueError("Train edge count disagrees with undirected degree sum")
    dataset = dict(numNodes=n, totalPositive=sum(d["pos"] for d in counts.values()),
                   splitCounts=counts, trainMeanDegree=degree.sum().item() / n,
                   degreeBins=[dict(lo=lo, hiExclusive=lo + 100,
                                    count=int(((lo <= degree) & (degree < lo + 100)).sum()))
                               for lo in range(0, int(degree.max()) + 1, 100)])
    graph = dict(nodes=[dict(key=key, id=i, trainDegree=int(degree[i])) for key, i in NODES.items()],
                 trainEdges=[[a, b] for x, (a, i) in enumerate(NODES.items())
                             for b, j in list(NODES.items())[x + 1:] if adj[i, j]])
    valid = split["valid"]
    pairs = {}
    for key, (ids, pool, expected_row) in PAIRS.items():
        u, v = ids
        row = find_row(valid[pool], ids, pool)
        find_row(valid["edge_neg" if pool == "edge" else "edge"], ids, None)
        if row != expected_row or adj[u, v]:
            raise ValueError(f"{key}: unexpected position or training edge")
        shared = torch.where(adj[u] & adj[v])[0].tolist()
        if shared != ([82, 1360] if key != "AE" else []):
            raise ValueError(f"{key}: unexpected common neighbors {shared}")
        pairs[key] = dict(ids=list(ids), pool=pool, row=row, sharedIds=shared, scores={},
                          aaTerms=[dict(id=z, degree=int(degree[z]), weight=1 / math.log(int(degree[z])))
                                   for z in shared])
    quick = []
    for family, method, kind, config, expected, threshold, prefix in METHODS:
        folder = run_path / family / method / "official/seed0"
        metrics_path = folder / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if tuple(metrics[k] for k in ("family", "method", "scenario", "seed")) != (family, method, "official", 0):
            raise ValueError(f"{metrics_path}: run metadata mismatch")
        if any(metrics["config"].get(k) != v for k, v in config.items()):
            raise ValueError(f"{metrics_path}: Quick configuration mismatch")
        path = folder / "scores_valid.pt"
        scores = torch.load(path, weights_only=True, map_location="cpu")
        for score_key, edge_key in (("pos", "edge"), ("neg", "edge_neg")):
            tensor = scores[score_key]
            if tensor.shape != (len(valid[edge_key]),) or not torch.isfinite(tensor).all():
                raise ValueError(f"{path}: invalid {score_key} scores")
        for k, value in evaluate(**scores).items():
            near(value, metrics["hits"]["valid"][k], f"{path}: Hits@{k}")
        for actual, target in zip(torch.cat((scores["pos"][:2], scores["neg"][:2])).tolist(), prefix):
            near(actual, target, f"{path}: sample prefix")
        for (pair_key, pair), target in zip(pairs.items(), expected):
            score = float(scores["pos" if pair["pool"] == "edge" else "neg"][pair["row"]])
            near(score, target, f"{path}: {pair_key}")
            pair["scores"][method] = score
            if kind == "topology":
                near(score, sum(term["weight"] for term in pair["aaTerms"]), f"{pair_key}: AA decomposition")
        actual = float(scores["neg"].topk(20).values[-1])
        near(actual, threshold, f"{path}: valid threshold")
        quick.append(dict(method=method, scoreKind=kind, config=metrics["config"], threshold20=actual,
                          metricsSourceId=sources.add(metrics_path, metrics.get("git_commit")),
                          scoresSourceId=sources.add(path)))
    return fingerprint, dataset, graph, pairs, dict(scenario="official", seed=0, methods=quick)
