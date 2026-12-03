# sldl-ddi shared contract (spec)

SLDL (IM5056) Fall 2026 final project, team 10, topic "Graph and relational data mining".
Presentation 2026-12-17 (23 min talk + 7 min pre-recorded demo); everything uploaded by 23:59 that day.

## Task and dataset
- Task: link prediction on OGB `ogbl-ddi` (drug–drug interaction graph, 4,267 nodes, 1,334,889 edges, no node features, CC-0).
- Official split: protein-target split; metric Hits@20 (official), Hits@10 and Hits@50 reported as well.
- Score convention: higher score = more likely interaction.

## Methods
- At least one method per family; more methods per family are allowed.
  - `link_prediction` (e.g. Adamic-Adar, common neighbors)
  - `node_embedding` (e.g. node2vec, DeepWalk)
  - `gnn` (e.g. GraphSAGE, GCN)
  - `other` (comparison baselines, e.g. matrix factorization)
- One `deep_dive: true` method per family is the one the talk explains in depth.

## Shared code (owned by the data/eval owner; others request changes, do not edit)
- `common/data.py`: loads ddi and builds scenarios; methods never split data themselves.
- `common/evaluate.py`: the only place metrics are computed (wraps the OGB Evaluator).
- `common/interface.py`: `LinkPredictor` base class with `fit` and `score`.
- `common/io.py`: the only writer of result files, so the format is uniform.
- `common/runner.py`: load → fit → score → evaluate → save, for one method, scenario and seed.
- `common/seed.py`: reproducibility.

## Scenarios (demo compares methods across these)
- `official`: OGB split as shipped.
- `edges<r>`: official split, but only a fraction r of training edges (e.g. `edges0.5`).
- `random`: all positive edges re-split at random with the official split sizes; fresh random negatives for valid/test.

## Rules every method follows
- Train only on training edges; choose hyperparameters / early stopping on valid Hits@20; touch test once.
- At least 5 seeds; report mean ± std.
- Reference test Hits@20 from the OGB paper (Table 11, percentages; our code reports fractions, 0.5390 = 53.90%): node2vec 23.26 ± 2.09, GCN 37.07 ± 5.07, GraphSAGE 53.90 ± 4.74, matrix factorization 13.68 ± 4.75; GraphSAGE on a random split 80.88 ± 2.42.
- One-command rerun; a single training run finishes within 30 minutes on the course workstation.

## Output layout
```
results/<family>/<method>/<scenario>/seed<k>/
  metrics.json  train_log.csv  scores_valid.pt  scores_test.pt  checkpoint.pt (optional)
```
`metrics.json` keys: method, family, deep_dive, scenario, seed, hits{train,valid,test}{10,20,50}, train_seconds, inference_seconds, num_params, hardware, config, git_commit.
