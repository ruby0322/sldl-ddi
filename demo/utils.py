"""Read committed results, draw demo figures, and run the shortened examples."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


SCENARIOS = ("official", "edges0.5", "random")
SEEDS = tuple(range(5))
METHODS = {
    "common_neighbors": "Common Neighbors",
    "adamic_adar": "Adamic–Adar",
    "resource_allocation": "Resource Allocation",
    "local_path": "Local Path",
    "power_law_cn": "Power-law CN",
    "deepwalk": "DeepWalk",
    "node2vec": "node2vec",
    "node2vec_ep300": "node2vec (300 ep.)",
    "gcn": "GCN",
    "graphsage": "GraphSAGE",
    "random_baseline": "Random baseline",
}
FAMILIES = {"link_prediction": ("Heuristics", "#007F79"),
            "node_embedding": ("Node embedding", "#A35B00"),
            "gnn": ("GNN", "#4C55B4"), "other": ("Other", "#667484")}


def load_benchmark(results_root: Path) -> pd.DataFrame:
    """Return one row per recorded seed, with Hits stored as fractions."""
    rows = []
    for path in sorted(results_root.glob("*/*/*/seed*/metrics.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        family, method, scenario, seed = (record[key] for key in ("family", "method", "scenario", "seed"))
        if tuple(path.relative_to(results_root).parts[:-1]) != (family, method, scenario, f"seed{seed}"):
            raise ValueError(f"Result metadata does not match its path: {path}")
        hits = {"valid_hits20": record["hits"]["valid"]["20"],
                **{f"test_hits{k}": record["hits"]["test"][str(k)] for k in (10, 20, 50)}}
        if not all(0 <= score <= 1 for score in hits.values()):
            raise ValueError(f"Expected Hits@K fractions in {path}")
        rows.append({"family": family, "method": method, "scenario": scenario, "seed": seed,
                     **hits, **{key: record.get(key) for key in ("train_seconds", "inference_seconds",
                                                                 "num_params", "hardware", "git_commit")},
                     "source": path.relative_to(results_root).as_posix()})
    if not rows:
        raise FileNotFoundError(f"No metrics.json records in {results_root}")
    return pd.DataFrame(rows)


def summarize_benchmark(runs: pd.DataFrame) -> pd.DataFrame:
    """Use sample SD. Represent missing scenarios explicitly with count zero and NaN scores."""
    groups = runs.groupby(["family", "method", "scenario"])
    for key, group in groups:
        if tuple(sorted(group["seed"])) != SEEDS:
            raise ValueError(f"{key} must have exactly seeds {SEEDS}. Found {sorted(group['seed'])}.")
    summary = groups["test_hits20"].agg(mean="mean", sd="std", n="size")
    methods = runs[["family", "method"]].drop_duplicates().itertuples(index=False, name=None)
    index = pd.MultiIndex.from_tuples([(family, method, scenario) for family, method in methods
                                      for scenario in SCENARIOS], names=summary.index.names)
    summary = summary.reindex(index)
    summary[["mean", "sd"]] *= 100
    summary["n"] = summary["n"].fillna(0).astype(int)
    return summary


def benchmark_table(summary: pd.DataFrame) -> pd.DataFrame:
    def format_result(row):
        if row.n == 0:
            return "N/A"
        precision = 4 if row.name[1] == "random_baseline" else 2
        return f"{row['mean']:.{precision}f} ± {row.sd:.{precision}f}  (n={int(row.n)})"

    table = summary.apply(format_result, axis=1).unstack("scenario")
    table = table.droplevel("family").reindex([method for method in METHODS if method in table.index.get_level_values("method")])
    return table.loc[:, list(SCENARIOS)].rename(index=METHODS, columns=dict(zip(SCENARIOS, ("Official", "Edges 0.5", "Random"))))


def _scenario_rows(summary, scenario):
    rows = summary.xs(scenario, level="scenario").reset_index().set_index("method")
    return rows.loc[[method for method in METHODS if method in rows.index]]


def _family_legend():
    return [Patch(facecolor=color, label=label) for label, color in FAMILIES.values()]


def plot_official(summary: pd.DataFrame):
    rows = _scenario_rows(summary, "official")
    fig, ax = plt.subplots(figsize=(13, 5.4), layout="constrained")
    for position, (method, row) in enumerate(rows.iterrows()):
        if not row.n:
            ax.text(position, 1.3, "N/A", ha="center")
            continue
        ax.bar(position, row["mean"], yerr=row.sd, capsize=4, color=FAMILIES[row.family][1], width=0.66)
        label = f"{row['mean']:.4f}" if method == "random_baseline" else f"{row['mean']:.2f}"
        ax.text(position, row["mean"] + row.sd + 1.3, label, ha="center", fontsize=10)
    ax.set_xticks(range(len(rows)), [METHODS[method] for method in rows.index], rotation=27, ha="right")
    ax.set(title="Official Benchmark  |  Mean ± Sample SD", ylabel="Test Hits@20 (%)", ylim=(0, 75))
    ax.legend(handles=_family_legend(), ncols=4, loc="upper left")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    return fig


def plot_scenario(summary: pd.DataFrame, scenario: str):
    official = _scenario_rows(summary, "official")
    comparison = _scenario_rows(summary, scenario).loc[official.index]
    scenario_label = {"edges0.5": "Edges 0.5", "random": "Random split"}[scenario]
    titles = {"edges0.5": "Effect of Reducing Training Edges", "random": "Effect of Data Splitting"}
    fig, (ax, change) = plt.subplots(1, 2, figsize=(12, 6.1), sharey=True,
                                     width_ratios=(5.2, 2.1), layout="constrained")
    for position, (method, first) in enumerate(official.iterrows()):
        second = comparison.loc[method]
        color = FAMILIES[first.family][1]
        if first.n:
            ax.errorbar(first["mean"], position - 0.12, xerr=first.sd, fmt="o", capsize=3,
                        color=color, markerfacecolor="white")
        if first.n and second.n:
            ax.plot([first["mean"], second["mean"]], [position - 0.12, position + 0.12], color=color, alpha=0.45)
        if second.n:
            ax.errorbar(second["mean"], position + 0.12, xerr=second.sd, fmt="o", capsize=3, color=color)
        label = "N/A"
        if first.n and second.n:
            delta = second["mean"] - first["mean"]
            label = f"{delta:+.2f} pp"
            if scenario == "edges0.5":
                relative = f"{delta / first['mean']:+.1%}" if first["mean"] else "N/A"
                label = f"{label}  ({relative})"
        change.text(0.04, position, label, color=color, va="center", fontsize=10)
    ax.set_yticks(range(len(official)), [METHODS[method] for method in official.index])
    ax.set(ylim=(len(official) - 0.35, -0.65), xlim=(0, 100 if scenario == "random" else 70),
           xlabel="Test Hits@20 (%)  |  Mean ± Sample SD")
    ax.grid(axis="x", alpha=0.22)
    ax.legend(handles=[Line2D([], [], marker="o", color="#424A58", markerfacecolor="white",
                               linestyle="none", label="Official"),
                       Line2D([], [], marker="o", color="#424A58", linestyle="none", label=scenario_label)],
              loc="lower right")
    change.set_title("Change vs Official", loc="left", fontsize=11)
    change.set_axis_off()
    fig.suptitle(titles[scenario], fontsize=15, fontweight="bold")
    return fig


def run_quick_case(predictor, config: dict, split, quick_root: Path):
    """Use the shared runner with one already-loaded official split and an isolated output path."""
    import torch

    from common.runner import run, score_in_batches

    metrics = run(predictor, config, "official", 0, results_root=str(quick_root), loader=lambda *_: split)
    _, edges = split
    valid = edges["valid"]
    positive_samples = valid["edge"][:2]
    negative_samples = valid["edge_neg"][:2]
    pairs = torch.cat((positive_samples, negative_samples))
    scores = score_in_batches(predictor, pairs)
    np.testing.assert_allclose(scores.numpy(), score_in_batches(predictor, pairs.flip(1)).numpy())
    labels = ["Positive"] * len(positive_samples) + ["Negative"] * len(negative_samples)
    examples = pd.DataFrame(pairs.tolist(), columns=["Drug ID A", "Drug ID B"])
    examples["Validation label"] = labels
    examples["Score"] = scores.numpy()
    log = pd.read_csv(quick_root / predictor.family / predictor.name / "official" / "seed0" / "train_log.csv")
    performance = pd.DataFrame(metrics["hits"]).T.mul(100).rename(columns=lambda k: f"Hits@{k} (%)")
    return examples, log, performance, metrics["train_seconds"]
