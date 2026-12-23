import json
from statistics import mean, stdev

import pytest

from demo.benchmark_export import export_benchmark
from demo.contract import ROOT, Sources


def test_all_benchmark_metrics_match_source_fractions():
    sources = Sources()
    rows = export_benchmark(ROOT / "results", sources)
    assert len(sources.records) == 135
    for k in (10, 20, 50):
        subset = [row for row in rows if row["k"] == k]
        assert len(subset) == 33
        assert sum(row["n"] == 0 for row in subset) == 6
        for row in subset:
            if row["n"]:
                raw = [json.loads((ROOT / ref).read_text())["hits"]["test"][str(k)] for ref in row["sourceIds"]]
                assert row["meanPct"] == pytest.approx(100 * mean(raw))
                assert row["sdPct"] == pytest.approx(100 * stdev(raw))
            else:
                assert row["meanPct"] is row["sdPct"] is None
