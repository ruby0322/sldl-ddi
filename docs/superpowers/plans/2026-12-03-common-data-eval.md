# Shared data loader, evaluation and agent guide — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give every method owner one loader, one evaluator, one base class and one runner, so all ogbl-ddi results land in the same format and can be compared directly; plus an AGENTS.md / CLAUDE.md that keeps humans and coding agents inside that contract.

**Architecture:** `common/` holds pure, tested building blocks (scenario transforms on edge tensors, Hits@K wrapper, result writer) and a thin runner that wires them together. Methods subclass `LinkPredictor` and are executed through one CLI, so a method author never touches splitting, metrics or file formats. Scenario transforms are pure functions over tensors, so they are unit-tested on a toy graph without downloading data; a small set of tests marked `data` exercise the real dataset.

**Tech Stack:** Python 3.11, PyTorch (course workstation: 2.14.1+cu130, aarch64), `ogb` 1.3.6, `torch_geometric` 2.8.1 (optional for methods; not needed by `common/`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-03-common-contract.md`

## Global Constraints

- Dataset: `ogbl-ddi`, 4,267 nodes, 1,334,889 edges total across train/valid/test.
- Official metric Hits@20; also report Hits@10 and Hits@50. Higher score = more likely edge.
- Scenario names: `official`, `edges<r>` with 0 < r ≤ 1 (e.g. `edges0.5`), `random`.
- Families (exact strings): `link_prediction`, `node_embedding`, `gnn`, `other`.
- Results path: `results/<family>/<method>/<scenario>/seed<k>/` containing `metrics.json`, `train_log.csv`, `scores_valid.pt`, `scores_test.pt`, optional `checkpoint.pt`.
- `metrics.json` keys exactly: `method, family, deep_dive, scenario, seed, hits, train_seconds, inference_seconds, num_params, hardware, config, git_commit`; `hits` is `{"train"|"valid"|"test": {"10": float, "20": float, "50": float}}`.
- All randomness in `common/` uses an explicit `torch.Generator` seeded from the call's `seed`; never the global RNG.
- `common/` must not import `torch_geometric`.
- Data downloads to `data/` (git-ignored); `results/**/*.pt` git-ignored, `metrics.json` and `train_log.csv` committed.

## Review Focus

1. Undirected edges: OGB lists each pair once. Methods must see both directions in message passing → `train_edge_index` returns both directions (test in Task 2).
2. Random-split negatives that are actually positives (in either direction) or self-loops would inflate scores → test in Task 2.
3. A diverged model returning NaN/inf scores must fail loudly, not produce a plausible Hits number → test in Task 3.
4. Re-running a seed must not silently overwrite a teammate's results → `save_results` refuses unless `overwrite=True` (test in Task 4).
5. Same scenario + seed must give the identical split on every machine, otherwise teammates compare different data → determinism test in Task 2.

---

### Task 1: Project scaffolding and reproducibility helper

**Files:**
- Create: `requirements.txt`, `pytest.ini`, `.gitignore`, `common/__init__.py`, `common/seed.py`
- Test: `tests/test_seed.py`

**Interfaces:**
- Produces: `common.seed.set_seed(seed: int) -> torch.Generator` — seeds `random`, `numpy`, `torch` (CPU and CUDA) and returns a fresh `torch.Generator` seeded with `seed`.

- [ ] **Step 1: Write the files.** `requirements.txt`: `ogb==1.3.6`, `torch_geometric==2.8.1`, `pytest`, `pandas`, `matplotlib` (torch is installed per machine, not pinned here; note this in a comment). `pytest.ini` registers marker `data: needs the real ogbl-ddi download` and sets `addopts = -m "not data"`. `.gitignore`: `data/`, `results/**/*.pt`, `__pycache__/`, `.ipynb_checkpoints/`.
- [ ] **Step 2: Write the failing test** `test_set_seed_is_deterministic`: two calls `set_seed(7)` then `torch.rand(3)` and `torch.rand(3, generator=g)` give identical tensors across the two calls; `set_seed(8)` gives a different `torch.rand(3)`.
- [ ] **Step 3: Run** `pytest tests/test_seed.py -v` → FAIL (`ModuleNotFoundError: common.seed`).
- [ ] **Step 4: Implement** `set_seed` in `common/seed.py`.
- [ ] **Step 5: Run** `pytest tests/test_seed.py -v` → PASS.
- [ ] **Step 6: Commit** `git add -A && git commit -m "chore: scaffolding and set_seed"`

### Task 2: Data loader and scenarios

**Files:**
- Create: `common/data.py`
- Test: `tests/test_data.py`, `tests/conftest.py` (toy split fixture)

**Interfaces:**
- Consumes: nothing from `common/` beyond `torch`.
- Produces:
  - `Split = dict[str, dict[str, torch.LongTensor]]` with keys `train: {edge}`, `valid: {edge, edge_neg}`, `test: {edge, edge_neg}`; every tensor is `[E, 2]`, `int64`, each undirected pair listed once.
  - `load_ddi(scenario: str = "official", seed: int = 0, root: str = "data") -> tuple[int, Split]` returns `(num_nodes, split)`.
  - `parse_scenario(name: str) -> tuple[str, float | None]`: `"official" → ("official", None)`, `"edges0.5" → ("edges", 0.5)`, `"random" → ("random", None)`; anything else, or ratio outside (0, 1], raises `ValueError`.
  - `subsample_train(split: Split, ratio: float, seed: int) -> Split` — keeps `round(ratio * E_train)` training edges chosen with a seeded generator; valid/test unchanged.
  - `random_resplit(split: Split, num_nodes: int, seed: int) -> Split` — pools all positive edges, shuffles, re-splits with the official sizes, draws fresh valid/test negatives of the official sizes.
  - `train_edge_index(split: Split) -> torch.LongTensor` shape `[2, 2·E_train]`, both directions, for message passing and neighbour counting.

- [ ] **Step 1: Write the toy fixture** in `tests/conftest.py`: `toy_split()` returning `(num_nodes=8, split)` with 10 train edges, 3 valid and 3 test positive edges, 4 negatives each for valid and test; no pair repeated across sets.
- [ ] **Step 2: Write failing tests** in `tests/test_data.py`:
  - `test_parse_scenario`: the three mappings above; `"edges0"`, `"edges1.5"`, `"foo"` raise `ValueError`.
  - `test_subsample_train_keeps_fraction_and_eval_sets`: ratio 0.5 on toy → 5 train edges, all a subset of the originals; valid/test tensors `torch.equal` to input; ratio 1.0 returns the original train edges.
  - `test_subsample_is_deterministic`: same seed → `torch.equal`; different seed → not equal.
  - `test_random_resplit_sizes_and_disjoint`: sizes of every tensor equal the input's; the union of positive pairs (as sorted tuples) equals the input's union; train/valid/test positive sets pairwise disjoint.
  - `test_random_resplit_negatives_are_true_negatives`: no negative pair (in either orientation) is a positive pair; no self-loops; negatives unique.
  - `test_random_resplit_is_deterministic`: same seed → identical split.
  - `test_train_edge_index_is_bidirectional`: shape `[2, 20]` on toy; for every column `(u, v)` the column `(v, u)` exists.
  - `test_load_official_counts` (marker `data`): `num_nodes == 4267`; train + valid + test positive edges == 1,334,889; valid/test have `edge_neg`.
- [ ] **Step 3: Run** `pytest tests/test_data.py -v` → FAIL (`ModuleNotFoundError`).
- [ ] **Step 4: Implement** `common/data.py`. `load_ddi` reads the official data with the library-agnostic `ogb.linkproppred.LinkPropPredDataset(name="ogbl-ddi", root=root)` and `get_edge_split()`, converts arrays to `int64` tensors, then applies the scenario transform. Torch ≥ 2.6 defaults `torch.load(weights_only=True)`, which breaks OGB's cached files: if loading raises an `UnpicklingError`, wrap the OGB call in a context that temporarily patches `torch.load` to pass `weights_only=False` (files come from the official OGB server), and add a comment saying why.
- [ ] **Step 5: Run** `pytest tests/test_data.py -v` → PASS; then on the workstation `pytest -m data tests/test_data.py -v` → PASS.
- [ ] **Step 6: Commit** `git commit -am "feat(common): ddi loader with official/edges<r>/random scenarios"`

### Task 3: Evaluation

**Files:**
- Create: `common/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Produces: `evaluate(pos: torch.Tensor, neg: torch.Tensor, ks: tuple[int, ...] = (10, 20, 50)) -> dict[str, float]` returning `{"10": h10, "20": h20, "50": h50}` as fractions in [0, 1], computed by `ogb.linkproppred.Evaluator("ogbl-ddi")` with `evaluator.K` set per k. Raises `ValueError` if either tensor is empty, not 1-D, or contains NaN/inf.

- [ ] **Step 1: Write failing tests:**
  - `test_hits_hand_computed`: `neg = tensor([0.9, 0.8, 0.7, 0.1])`, `pos = tensor([0.95, 0.85, 0.5])`, `ks=(1, 2, 3)` → `{"1": 1/3, "2": 2/3, "3": 2/3}` (a positive counts only if strictly greater than the k-th highest negative).
  - `test_fewer_negatives_than_k_counts_all_as_hits`: 2 negatives, k=20 → `1.0` (OGB behaviour).
  - `test_rejects_nan_and_empty`: NaN in `pos` → `ValueError` whose message contains `"NaN"`; empty `neg` → `ValueError`.
- [ ] **Step 2: Run** `pytest tests/test_evaluate.py -v` → FAIL.
- [ ] **Step 3: Implement** `evaluate` in `common/evaluate.py` (validation first, then the OGB Evaluator; keys are strings of k).
- [ ] **Step 4: Run** `pytest tests/test_evaluate.py -v` → PASS.
- [ ] **Step 5: Commit** `git commit -am "feat(common): Hits@K evaluation via OGB evaluator"`

### Task 4: Base class, result writer and runner

**Files:**
- Create: `common/interface.py`, `common/io.py`, `common/runner.py`
- Test: `tests/test_runner.py`

**Interfaces:**
- Consumes: `load_ddi`, `train_edge_index` (Task 2), `evaluate` (Task 3), `set_seed` (Task 1).
- Produces:
  - `class LinkPredictor(abc.ABC)` with class attributes `name: str`, `family: str` (one of the four families), `deep_dive: bool = False`; abstract `fit(self, num_nodes: int, split: Split, cfg: dict, generator: torch.Generator) -> list[dict]` returning log rows (each row must have `epoch`, `loss`, `valid_hits20`, `seconds`; heuristics return `[]`); abstract `score(self, pairs: torch.LongTensor) -> torch.Tensor` (`[N, 2]` → `[N]`, higher = edge, symmetric in the pair); `num_params(self) -> int` default `0`; `state_dict_for_checkpoint(self) -> dict | None` default `None`.
  - `results_dir(root: str, family: str, method: str, scenario: str, seed: int) -> pathlib.Path`.
  - `save_results(out_dir: Path, metrics: dict, scores: dict[str, dict[str, torch.Tensor]], log_rows: list[dict], checkpoint: dict | None = None, overwrite: bool = False) -> None` — writes the files listed in Global Constraints; `scores` is `{"valid": {"pos", "neg"}, "test": {"pos", "neg"}}`; raises `FileExistsError` if `out_dir/metrics.json` exists and `overwrite` is False.
  - `run(predictor: LinkPredictor, cfg: dict, scenario: str, seed: int, results_root: str = "results", data_root: str = "data", loader=load_ddi, overwrite: bool = False) -> dict` — sets the seed, loads, fits, scores valid/test in batches of 65,536 pairs, computes train Hits on a seeded sample of training edges equal in size to the valid positives (scored against valid negatives, as in the OGB examples), times fit and inference, fills every `metrics.json` key (hardware from `torch.cuda.get_device_name()` or `"cpu"`; `git_commit` from `git rev-parse --short HEAD`, `"unknown"` if unavailable), saves, and returns the metrics dict.

- [ ] **Step 1: Write failing tests** using a `DegreePredictor` test double (family `other`, score = deg(u)+deg(v) from `train_edge_index`) and a loader stub returning the toy split:
  - `test_run_writes_contract_files`: after `run(..., results_root=tmp_path)`, `results_dir(...)` contains `metrics.json`, `train_log.csv`, `scores_valid.pt`, `scores_test.pt`; `metrics.json` has exactly the Global Constraints keys; each `hits[*]` has keys `"10","20","50"` with values in [0, 1].
  - `test_scores_shapes_match_split`: loaded `scores_test.pt["pos"].shape[0] == 3` and `["neg"].shape[0] == 4` on toy.
  - `test_refuses_overwrite`: second `run` with the same seed raises `FileExistsError`; with `overwrite=True` succeeds.
  - `test_invalid_family_rejected`: a subclass with `family = "gnns"` raises `ValueError` when `run` is called.
- [ ] **Step 2: Run** `pytest tests/test_runner.py -v` → FAIL.
- [ ] **Step 3: Implement** the three modules.
- [ ] **Step 4: Run** `pytest -v` (all tests) → PASS.
- [ ] **Step 5: Commit** `git commit -am "feat(common): LinkPredictor base, result writer, runner"`

### Task 5: CLI and reference method

**Files:**
- Create: `common/cli.py`, `methods/other/random_baseline/model.py`, `methods/other/random_baseline/config.yaml`, `methods/other/random_baseline/README.md`, `methods/__init__.py` and package `__init__.py` files along the path
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `run` (Task 4).
- Produces:
  - Command `python -m common.cli --method <module:Class> --config <yaml> --scenario <name> --seeds <list|range> [--overwrite]`, e.g. `--method methods.other.random_baseline.model:RandomPredictor --seeds 0-4`. Prints one line per seed `seed=0 valid@20=0.0123 test@20=0.0101` and finally `mean±std test@20` over seeds.
  - `parse_seeds(text: str) -> list[int]`: `"0-4" → [0,1,2,3,4]`, `"0,2,5" → [0,2,5]`.
  - `RandomPredictor` (family `other`, name `random`): scores from a seeded generator, symmetric (score of a pair = hash of the sorted pair mixed with the seed). This is the template method owners copy.

- [ ] **Step 1: Write failing tests:** `test_parse_seeds` for the two forms and `"3"` → `[3]`; `test_cli_runs_toy` invoking `main([...])` with a loader override (`--toy`, hidden flag used only by tests) and asserting a `metrics.json` per seed.
- [ ] **Step 2: Run** `pytest tests/test_cli.py -v` → FAIL.
- [ ] **Step 3: Implement** `common/cli.py` (PyYAML for config) and `RandomPredictor`.
- [ ] **Step 4: Run** `pytest -v` → PASS; on the workstation run the real command for seeds `0-1` on `official` and check test Hits@20 is below 0.05 (a random scorer should be near zero).
- [ ] **Step 5: Commit** `git commit -am "feat: CLI and random baseline reference method"`

### Task 6: AGENTS.md, CLAUDE.md, README

**Files:**
- Create: `AGENTS.md`, `CLAUDE.md`
- Modify: `README.md`

- [ ] **Step 1: Write `AGENTS.md`** (English, so every coding agent reads it the same way), sections in this order:
  1. *Project*: one paragraph from the spec (course, topic, task, dataset, dates).
  2. *Golden rules*: use `common.data.load_ddi` and `common.evaluate.evaluate` only; never split data or compute metrics elsewhere; train on training edges only; select on valid Hits@20; touch test once; ≥ 5 seeds; do not edit `common/` (open an issue or ask the data/eval owner); never commit data or `.pt` files.
  3. *Adding a method*: copy `methods/other/random_baseline/` to `methods/<family>/<method>/`, subclass `LinkPredictor`, set `name`, `family`, `deep_dive`; run with the CLI command from Task 5.
  4. *Definition of done* for a method: the checklist from the team discussion (one-command rerun, 5 seeds saved, test Hits@20 within reason of the OGB references in the spec or explained in the method README, scenario flags run, `walkthrough.ipynb` runs top to bottom, method card handed to the slides owner).
  5. *Commands*: install, `pytest`, `pytest -m data`, CLI examples for `official`, `edges0.5`, `random`.
  6. *Conventions*: Python 3.11, type hints on public functions, small focused files, commit messages `feat:` / `fix:` / `docs:` / `exp:`, one branch per method (`method/<name>`), PR into `main`.
- [ ] **Step 2: Write `CLAUDE.md`** containing only the line `@AGENTS.md` (Claude Code imports it), so both agents share one source of truth.
- [ ] **Step 3: Update `README.md`**: title, one-line description, setup (`pip install -r requirements.txt` after installing the machine's torch build), quick start (the random-baseline CLI command), links to `AGENTS.md` and the spec, data source and citation (OGB paper, Hu et al., NeurIPS 2020; ogbl-ddi CC-0).
- [ ] **Step 4: Verify** a fresh clone can follow README quick start on the workstation: install, `pytest`, run random baseline seeds `0-1`.
- [ ] **Step 5: Commit** `git commit -am "docs: AGENTS.md, CLAUDE.md, README"` and push.
