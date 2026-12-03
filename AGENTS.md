# AGENTS.md — sldl-ddi

Instructions for everyone working in this repo, human or coding agent (Claude Code reads this through `CLAUDE.md`).

## Project

NTU SLDL (IM5056, Fall 2026) final project, team 10, topic "Graph and relational data mining".
We teach link prediction to the class by comparing methods from different families on OGB `ogbl-ddi`
(drug–drug interactions: 4,267 drugs, 1,334,889 interactions, no node features, CC-0).
Presentation 2026-12-17 (23 min talk + 7 min pre-recorded demo); slides, demo video and code are due 23:59 that day.
Full contract: `docs/superpowers/specs/2026-12-03-common-contract.md`.

## Golden rules

1. Get data only through `common.data.load_ddi(scenario, seed)` (or `python -m common.data --download`).
   Never download with curl/wget, never split edges yourself, never commit `data/`.
2. Compute metrics only with `common.evaluate.evaluate`. Official metric: test Hits@20 (also Hits@10/50).
   `evaluate` and `metrics.json` use **fractions** (0.5390); the OGB paper uses **percentages** (53.90).
   Convert before comparing, and say which one you use on every slide.
3. Train on `split["train"]` only. Choose hyperparameters and early stopping on valid Hits@20.
   Never read `split["test"]` inside a method; the runner scores test once, at the end.
4. Run at least 5 seeds (`--seeds 0-4`) and report mean ± std.
5. Do not edit `common/`. It is owned by the data/eval owner; open an issue or ask them for changes,
   so every method keeps comparing against identical data and metrics.
6. Never commit `.pt` files or anything under `data/`. `metrics.json` and `train_log.csv` are committed.
7. Results are never overwritten silently; pass `--overwrite` only when you mean to replace your own run.

## Adding a method

1. Copy `methods/other/random_baseline/` to `methods/<family>/<method>/`.
   Families: `link_prediction`, `node_embedding`, `gnn`, `other` (comparison baselines).
2. In `model.py`, subclass `common.interface.LinkPredictor`; set `name` (= folder name), `family`,
   and `deep_dive = True` only for the one method per family the talk explains in depth.
3. Implement `fit(num_nodes, split, cfg, generator)` (return per-epoch log rows with
   `epoch, loss, valid_hits20, seconds`) and `score(pairs)` (`[N, 2]` → `[N]`, higher = interaction,
   symmetric in the pair). Use `common.data.train_edge_index(split)` for a bidirectional training graph.
   `fit` receives copies of `train` and `valid` only. `score` receives CPU tensors: move them to your device,
   and call `model.eval()` yourself before scoring (dropout stays on otherwise).
4. Put hyperparameters in `config.yaml`; they reach `fit` as `cfg` and are saved in `metrics.json`.
5. Run it with the CLI below. Results land in `results/<family>/<method>/<scenario>/seed<k>/`.

## Definition of done for a method

- [ ] One command reruns it from scratch; 5 seeds of `metrics.json` and `scores_*.pt` saved.
- [ ] Test Hits@20 is within reason of the OGB paper (Table 11, in **percent**; divide by 100 to compare with
      `metrics.json`): node2vec 23.26 ± 2.09, GCN 37.07 ± 5.07, GraphSAGE 53.90 ± 4.74,
      matrix factorization 13.68 ± 4.75 — or the method README explains the gap.
      The CLI's ± is the sample standard deviation over seeds (n − 1), as in OGB.
- [ ] Runs on the agreed scenarios: `official`, `edges0.5`, `random`.
- [ ] A single training run finishes within 30 minutes on the course workstation.
- [ ] Deep-dive methods only: `walkthrough.ipynb` runs top to bottom with the key code on one screen,
      and a one-page method card (intuition, formula, toy example, figure, pros/cons, citation) is handed to the slides owner.
- [ ] The demo owner has rerun it successfully.

## Commands

```bash
pip install -r requirements.txt            # after installing the torch build for your machine
python -m common.data --download           # fetch + verify ogbl-ddi into data/ (about 44 MB)
pytest                                     # fast tests on a toy graph
pytest -m data                             # real-data tests — run once on every new machine (see below)
python -m common.cli --method methods.other.random_baseline.model:RandomPredictor \
    --config methods/other/random_baseline/config.yaml --scenario official --seeds 0-4
# scenarios: --scenario official | edges0.5 (half the training edges) | random (random re-split)
```

**First thing on a new machine:** run `pytest -m data`. It checks that your machine builds byte-identical
splits (pinned fingerprints). If `test_split_fingerprint_matches_team_reference` fails, stop and tell the
data/eval owner your torch and numpy versions — your `edges0.5` / `random` results would not be comparable.

Offline machine: run `python -m common.data --download` elsewhere and copy the whole `data/ogbl_ddi/` folder over.

## Conventions

- Python 3.11+, type hints on public functions, small focused files.
- Tests for anything added under `common/` (pytest; mark real-data tests with `@pytest.mark.data`).
- One branch per method (`method/<name>`), pull request into `main`; keep `main` passing `pytest`.
- Commit messages: `feat:`, `fix:`, `docs:`, `exp:` (experiment results), `chore:`.
- Cite sources for anything reused on slides; the dataset citation is in `README.md`.
