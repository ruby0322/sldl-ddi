"""Shared export conventions and checks for the portable demo."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = "20261211T153000Z-e7257254"
FINGERPRINT = "2fd5f8c0449c19e7"
KS = (10, 20, 50)


class Sources:
    def __init__(self):
        self.records = {}

    def add(self, path, git_commit=None):
        relative = path.relative_to(ROOT).as_posix()
        if relative not in self.records:
            record = {"id": relative, "path": relative, "sha256": sha256(path.read_bytes()).hexdigest()}
            if git_commit:
                record["gitCommit"] = git_commit
            self.records[relative] = record
        return relative


def encode(bundle):
    if bundle["schemaVersion"] != 1:
        raise ValueError("Expected demo schema version 1")
    if sum(bin_["count"] for bin_ in bundle["dataset"]["degreeBins"]) != bundle["dataset"]["numNodes"]:
        raise ValueError("Degree histogram does not cover all nodes")
    sources = {row["id"] for row in bundle["provenance"]["sources"]}
    if len(sources) != len(bundle["provenance"]["sources"]):
        raise ValueError("Duplicate source")
    for row in bundle["benchmark"]:
        n = row["n"]
        values = (row["meanPct"], row["sdPct"])
        if n not in (0, 5) or len(set(row["sourceIds"])) != n or not sources.issuperset(row["sourceIds"]):
            raise ValueError(f"Invalid benchmark sources: {row}")
        if (n == 0 and values != (None, None)) or (n == 5 and not all(0 <= v <= 100 for v in values)):
            raise ValueError(f"Invalid benchmark values: {row}")
    for method in bundle["quick"]["methods"]:
        for key in ("metricsSourceId", "scoresSourceId"):
            if method[key] not in sources:
                raise ValueError(f"Unknown Quick source: {method[key]}")
    return json.dumps(bundle, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
