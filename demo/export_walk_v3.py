"""Export exact next-hop counts for the Notebook walk, using the full train graph."""
import json

from common.data import load_ddi, split_fingerprint
from demo.case_export import NODES
from demo.contract import FINGERPRINT, ROOT

METHODS = ("node2vec", "deepwalk", "node2vec_ep300")


def export():
    _, split = load_ddi("official", seed=0, root=str(ROOT / "data"))
    fingerprint = split_fingerprint(split)
    if fingerprint != FINGERPRINT:
        raise ValueError(f"Expected official split {FINGERPRINT}, found {fingerprint}")

    left, right = split["train"]["edge"].T
    neighbors = {key: set(right[left == node].tolist()) | set(left[right == node].tolist())
                 for key, node in NODES.items()}
    states = {}
    for previous, current in ((None, "A"), ("A", "X"), ("X", "B"), ("X", "C")):
        options = neighbors[current]
        if previous is None:
            groups = {"first": options}
        else:
            back = {NODES[previous]}
            if not back <= options:
                raise ValueError(f"{previous} to {current} is not a train edge")
            near = (options & neighbors[previous]) - back
            groups = {"back": back, "near": near, "out": options - near - back}
        visible = {label: next((group for group, nodes in groups.items() if node in nodes), None)
                   for label, node in NODES.items() if label != current}
        states[f"{previous or '-'}:{current}"] = {
            "degree": len(options),
            "counts": {group: len(nodes) for group, nodes in groups.items()},
            "visible": visible,
        }
    configs = {}
    for method in METHODS:
        path = ROOT / "results/node_embedding" / method / "official/seed0/metrics.json"
        config = json.loads(path.read_text(encoding="utf-8"))["config"]
        configs[method] = {key: config[key] for key in ("p", "q")}
    return {"splitFingerprint": fingerprint, "configs": configs, "states": states}


if __name__ == "__main__":
    output = ROOT / "demo/walk_v3.json"
    output.write_text(json.dumps(export(), indent=2) + "\n", encoding="utf-8")
