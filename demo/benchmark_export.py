"""Convert formal result files into scenario and metric views."""
from demo.contract import KS, ROOT
from demo.utils import METHODS, SCENARIOS, load_benchmark, summarize_benchmark

OFFICIAL_ONLY = {"deepwalk", "node2vec_ep300", "random_baseline"}
METHOD_FAMILY = dict(zip(METHODS, ["link_prediction"] * 5 + ["node_embedding"] * 3 + ["gnn"] * 2 + ["other"], strict=True))


def export_benchmark(results, sources):
    runs = load_benchmark(results)
    groups = runs.groupby(["family", "method", "scenario"])
    expected = {(family, method, scenario) for method, family in METHOD_FAMILY.items()
                for scenario in SCENARIOS if scenario == "official" or method not in OFFICIAL_ONLY}
    actual = set(groups.groups)
    if expected != actual:
        raise ValueError(f"Missing formal groups: {expected - actual}. Unexpected groups: {actual - expected}")
    refs = {}
    for key, group in groups:
        refs[key] = [sources.add(results / row.source, row.git_commit)
                     for row in group.sort_values("seed").itertuples()]
    entries = []
    for k in KS:
        summary = summarize_benchmark(runs.assign(test_hits20=runs[f"test_hits{k}"]))
        for method, family in METHOD_FAMILY.items():
            for scenario in SCENARIOS:
                key = (family, method, scenario)
                mean, sd, n = summary.loc[key, ["mean", "sd", "n"]]
                entries.append(dict(family=family, method=method, scenario=scenario, k=k,
                                    n=int(n), meanPct=float(mean) if n else None,
                                    sdPct=float(sd) if n else None, sourceIds=refs.get(key, [])))
    return entries
