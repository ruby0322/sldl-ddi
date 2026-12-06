# node2vec — `node_embedding` family (deep dive)

Two stages, following the OGB `ogbl-ddi` baseline:

1. **Embeddings (unsupervised).** Biased random walks over the *training* graph, then skip-gram with
   negative sampling (`torch_geometric.nn.Node2Vec`). No labels, no valid or test edges.
2. **Link scorer (supervised).** Freeze the embeddings; train a 3-layer MLP on the Hadamard product
   `z_u * z_v` with BCE against sampled non-edges. Early-stopped on valid Hits@20, and the best-valid
   weights are what score test.

`score` is symmetric in the pair because the MLP only ever sees `z_u * z_v`.

All Hits@20 numbers here are **fractions** (`metrics.json` convention); the OGB paper's are percentages,
so 0.2326 here = 23.26 there.

## Rerun it

```bash
python -m common.cli --method methods.node_embedding.node2vec.model:Node2VecPredictor \
    --config methods/node_embedding/node2vec/config.yaml --scenario official --seeds 0-4
```

Then `--scenario edges0.5` and `--scenario random` with the same seeds. DeepWalk (the `p = q = 1`
related method) runs through its own subclass so results land in a separate folder:

```bash
python -m common.cli --method methods.node_embedding.deepwalk.model:DeepWalkPredictor \
    --config methods/node_embedding/node2vec/config_deepwalk.yaml --scenario official --seeds 0-4
```

`node2vec_ep300` is the same arrangement for the 300-epoch stage-1 run kept as a counter-example
(see "Why we could not reproduce 23.26"); it is not a tuned configuration:

```bash
python -m common.cli --method methods.node_embedding.node2vec_ep300.model:Node2VecEp300Predictor \
    --config methods/node_embedding/node2vec/config_ep300.yaml --scenario official --seeds 0-4
```

## Environment — read this before installing

`requirements.txt` is not enough for this method. PyG 2.8's `Node2Vec` routes random walks through
compiled kernels that are built per torch/CUDA version and are **not on PyPI**:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130   # the build for your machine
pip install -r requirements.txt
pip install pyg-lib -f https://data.pyg.org/whl/torch-2.14.0+cu130.html
pip install torch_cluster --no-build-isolation
```

- **`pyg-lib` is mandatory**, not optional: `Node2Vec.__init__` raises
  `ImportError: 'Node2Vec' requires 'pyg-lib>=0.6.0'` without it. Match the URL to your torch build
  (`torch-<version>+<cuda>`); there are aarch64, x86_64 and Windows wheels.
- **`torch_cluster` is needed for any biased walk** (`q != 1`), because `pyg-lib`'s walk kernel is
  uniform-only and raises `RuntimeError: Uniform sampling required for now` as soon as `p != 1` or
  `q != 1`. It has no wheel for every platform and may build from source (~4 min here). A CPU-only
  build is fine: PyG keeps the graph in CPU memory and samples walks inside the DataLoader either way.
- DeepWalk (`p = q = 1`) needs only `pyg-lib`.

## Hardware and runtime

| | |
|---|---|
| machine | `ds05`, NVIDIA GB10 (Grace Blackwell, `sm_121`), aarch64, 20 cores, CUDA 13.0 |
| software | python 3.12, torch 2.14.1+cu130, torch-geometric 2.8.1, pyg-lib 0.9.0+pt214cu130, torch-cluster 1.6.3 |
| per seed | 300–540 s train (`official`), 0.06 s to score every valid and test pair |
| all 20 runs | about 2.5 h wall clock (node2vec x 3 scenarios + DeepWalk x 1, 5 seeds each) |
| parameters | 875,393 = 4,267 x 128 embeddings (546,176) + 329,217 in the MLP |

**A flaky failure on this machine, not a bug in the method.** Stage-1 training occasionally dies in
the first `loss.backward()` with `RuntimeError: merge_sort: failed to synchronize:
cudaErrorInvalidAddressSpace`, inside the sparse-gradient path of `SparseAdam`. It hit one seed
twice in a row and then ran normally on the next attempt; a dense `torch.sort` and a minimal
`nn.Embedding(sparse=True)` backward both passed in between, so the GPU was not in a bad state.
If you see it, rerun that seed — the results are seed-reproducible to six decimals here, so a
rerun gives the same numbers rather than a different sample.

Comfortably inside the project's 30-minute budget for a single run. The GB10 has unified memory, so
`nvidia-smi` reports no VRAM figure; nothing here comes close to being memory-bound anyway.

Note the shape of the cost: stage 1 dominates, and it is **CPU-bound, not GPU-bound**. PyG keeps the
CSR graph in host memory and samples walks inside the DataLoader, so `num_workers` matters more than
the GPU does.

## Hyperparameters and where they came from

Starting point: the OGB `ogbl-ddi` baseline scripts, `examples/linkproppred/ddi/node2vec.py` (stage 1)
and `mlp.py` (stage 2) in <https://github.com/snap-stanford/ogb>. Every stage-1 value is theirs.
The stage-2 values and `q` were then chosen on **valid** Hits@20 (seed 0, `official`), per AGENTS.md
rule 3 — test was never consulted.

| group | parameter | value | where it came from |
|---|---|---|---|
| walks | `embedding_dim` | 128 | OGB. 256 was worse on valid (0.2493 vs 0.2712) |
| | `walk_length` | 40 | OGB |
| | `context_size` | 20 | OGB. 10 was worse at `q = 2` |
| | `walks_per_node` | 10 | OGB |
| | `p` | 1.0 | forced — see the walk-kernel trap below |
| | **`q`** | **4.0** | **ours**, chosen on valid: 0.2610 (`q=1`) → 0.2712 (`q=2`) → **0.3366** (`q=4`) |
| | `num_negative_samples` | 1 | OGB |
| skip-gram | `embedding_epochs` | 100 | OGB (loss plateaus around epoch 20 — see the figure) |
| | `embedding_lr` | 0.01 | OGB (`SparseAdam`) |
| | `embedding_batch_size` | 256 | OGB |
| scorer | `hidden_channels` | 512 | ours (OGB 256) |
| | `num_layers` | 3 | OGB. 2 layers collapsed to 0.1247 on valid |
| | `dropout` | 0.3 | ours (OGB 0.5) |
| | `scorer_epochs` | 500 | ours (OGB 200); best valid epoch lands around 350–450 |
| | `scorer_lr` | 0.005 | ours (OGB 0.01) |
| | `scorer_batch_size` | 65,536 | OGB |
| | `negatives` | `non_edge` | ours — see below |
| | `eval_every` / `patience` | 5 / 25 | ours (25 evals = 125 epochs without improvement) |

Together the stage-2 changes took valid Hits@20 from 0.2172 (OGB's defaults) to 0.2671 on identical
embeddings; `q = 4` then took it to 0.3366. Both were measured on seed 0 of `official`, on valid.

Two notes on provenance:

- **OGB's own "node2vec" row is really DeepWalk.** Its script never passes `p` or `q`, so it runs PyG's
  defaults `p = q = 1`. That is why `config_deepwalk.yaml` is the configuration to compare against the
  paper's 23.26 ± 2.09, and why `q > 1` in `config.yaml` is our addition rather than a reproduction.
- **Negative sampling for stage 2 excludes training edges.** `ogbl-ddi` is dense for its size
  (1,067,911 train edges over 4,267 drugs — about 12% of all possible pairs), so drawing negatives
  uniformly would label a real interaction as a negative roughly one time in eight. OGB's `mlp.py`
  avoids this with `negative_sampling(edge_index, ...)`; we do the same with a sorted-key lookup that
  stays on the GPU (`negatives: non_edge`). `negatives: uniform` is kept in the config for comparison.

## Results

All figures are **fractions**, mean ± sample sd (n − 1) over seeds 0–4, scored by `common.evaluate`.

| method | scenario | seeds | train Hits@20 | valid Hits@20 | **test Hits@20** | test, as % |
|---|---|---|---|---|---|---|
| `node2vec` (`q=4`) | `official` | 5 | 0.3578 ± 0.0596 | 0.2898 ± 0.0469 | **0.1889 ± 0.0400** | 18.89 ± 4.00 |
| `node2vec` (`q=4`) | `edges0.5` | 5 | 0.1658 ± 0.0208 | 0.1109 ± 0.0126 | **0.0881 ± 0.0228** | 8.81 ± 2.28 |
| `node2vec` (`q=4`) | `random` | 5 | 0.4505 ± 0.0537 | 0.4051 ± 0.0442 | **0.3612 ± 0.0392** | 36.12 ± 3.92 |
| `deepwalk` (`q=1`) | `official` | 5 | 0.3076 ± 0.0218 | 0.2533 ± 0.0141 | **0.1539 ± 0.0104** | 15.39 ± 1.04 |
| `node2vec_ep300` † | `official` | 5 | 0.3894 ± 0.0449 | 0.3206 ± 0.0357 | **0.1575 ± 0.0141** | 15.75 ± 1.41 |

† `node2vec_ep300` is a **counter-example, not a competing configuration**: the same method with
stage 1 trained to 300 epochs instead of 100. It scores *higher on valid* and *lower on test* than
`node2vec`, which is the evidence for the split's distribution shift discussed below. Do not read
its row as a worse variant — read the valid and test columns together.

Per-seed test Hits@20 on `official` — the spread is the point, not a footnote:

| | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---|---|---|---|
| `node2vec` | 0.1853 | 0.1989 | 0.1689 | 0.2497 | 0.1419 |
| `deepwalk` | 0.1497 | 0.1411 | 0.1647 | 0.1494 | 0.1645 |
| `node2vec_ep300` | 0.1669 | 0.1526 | 0.1567 | 0.1372 | 0.1742 |

**Three things worth reading off this table.**

1. **The walk bias is real and it survives to test.** `q = 4` beats `q = 1` by 0.035 test Hits@20
   (0.1889 vs 0.1539), a 23% relative gain, for no extra compute. `q` was chosen on valid alone, so
   this is an honest held-out improvement rather than a tuning artefact. It is also the only
   difference between the two configs.
2. **node2vec memorises the training graph.** On `official`, train 0.3578 → test 0.1889, a ratio of
   1.9. On `random` it is 0.4505 → 0.3612, a ratio of 1.25. The method is the same in both; what
   changes is the split. The official split groups drugs by protein target, so test drugs are
   genuinely unlike anything the walks saw — and a transductive embedding has nothing to fall back
   on. This is the comparison to make against GraphSAGE in the talk.
3. **Halving the training edges costs more than half the score.** `edges0.5` lands at 0.0881, 47% of
   the `official` figure, from 50% of the edges. Random walks need a dense graph to produce useful
   co-occurrence statistics; `ogbl-ddi` at full density already has an average degree around 500,
   and the method leans on that hard.

### Why we could not reproduce 23.26

**Short version: we could not, and we think the published figure is not reachable as a 5-seed mean
with this code path. Below is the whole evidence chain, including the parts where we were wrong.**

The reference is OGB Table 11: node2vec test Hits@20 **23.26 ± 2.09 percent** = 0.2326 ± 0.0209.

| | test Hits@20 | vs reference |
|---|---|---|
| OGB paper, "node2vec" row | 0.2326 ± 0.0209 | — |
| ours, `config.yaml` (`q = 4`) | 0.1889 ± 0.0400 | 0.044 low; intervals overlap |
| ours, `config_deepwalk.yaml` (`q = 1`) | 0.1539 ± 0.0104 | 0.079 low; intervals do **not** overlap |

The bottom row is the honest comparison: we read OGB's `examples/linkproppred/ddi/node2vec.py` and
it never passes `p` or `q`, so their published "node2vec" runs PyG's defaults `p = q = 1` — it is
DeepWalk. Our `q = 4` row is an improvement on their baseline, not a reproduction of it.

#### Ruled out, with evidence

- **Not the data.** Our `official` split is byte-identical to OGB's own split files — train
  1,067,911 / valid 133,489 (+101,882 neg) / test 133,489 (+95,599 neg), `torch.equal` true on
  every tensor. Dataset `version = 1`, the same one the paper used.
- **Not the metric.** `common.evaluate` wraps OGB's own `Evaluator(name="ogbl-ddi")`.
- **Not leakage in their baseline.** `raw/edge.csv.gz` has exactly 1,067,911 rows against
  1,334,889 total interactions, so their `data.edge_index` is the training graph only. Their walks
  do not see valid or test edges, and neither do ours.
- **Not early stopping.** Running their protocol verbatim (no early stop, last model) gives 0.1264,
  *worse* than our early-stopped 0.1539.
- **Not scoring saturation or ties.** The largest logit is about 8.5, where float32 still resolves
  logit differences to ~3e-4; strictly-greater and greater-or-equal agree exactly.

#### Confirmed cause 1 — their ± is scorer variance only

In their `mlp.py`, `for run in range(args.runs)` resets only the predictor; `x = torch.load(
'embedding.pt')` is loaded **once, outside the loop**. Their 10 "runs" therefore resample the MLP
on a single fixed embedding. Our 5 seeds retrain stage 1 as well.

Replicating their protocol (one fixed embedding, 3 scorer restarts, epoch chosen on valid):

| embedding | test, mean over restarts | scorer-only sd |
|---|---|---|
| seed 0 | 0.1505 | ± 0.0045 |
| seed 1 | 0.1876 | ± 0.0085 |
| seed 2 | 0.1697 | ± 0.0205 |
| seed 3 | 0.1982 | ± 0.0123 |
| seed 4 | 0.1703 | ± 0.0121 |

Scorer-only sd averages ± 0.012, the same order as their ± 0.0209 — so their error bar really does
measure scorer restarts, not the method. But note that **no embedding of ours reaches 0.2326 even
under their protocol**, so "they drew a lucky embedding" does not finish the job either.

#### Confirmed cause 2 — on this split, valid does not predict test

This is the important one, and it is why the remaining gap is not closable by tuning.

| seed | valid | test |
|---|---|---|
| 0 | 0.3366 | 0.1853 |
| 1 | 0.3209 | 0.1989 |
| 2 | 0.3128 | 0.1689 |
| 3 | **0.2387** (lowest) | **0.2497** (highest) |
| 4 | 0.2399 | 0.1419 |

The seed with the worst valid has the best test. The protein-target split makes valid and test
*different distributions*, so model selection on valid — which both we and OGB do — is close to a
lottery with respect to test.

The sharpest demonstration: raw-embedding cosine valid Hits@20 shows OGB's 100 stage-1 epochs is
undertrained at `q = 4` (0.1140 at 100, peaking at 0.1831 at 300). Retraining all 5 seeds with 300
epochs **raised valid from 0.2898 to 0.3206 and lowered test from 0.1889 to 0.1575 ± 0.0141.** A
genuine 61% improvement in embedding quality made the headline metric worse. Those 5 seeds are
committed under `results/node_embedding/node2vec_ep300/official/` and rerun with the command in
"Rerun it", so the claim can be checked rather than believed.

We therefore do **not** tune `embedding_epochs` on valid and keep OGB's 100. Full disclosure: we
ran both before deciding, so that choice is not blind to the test numbers; we report both so the
reader can judge.

#### A wrong turn worth recording

We first ruled stage 1 out because its skip-gram loss is flat from about epoch 20. That reasoning
was wrong. The loss is flat at *every* setting (1.1477 → 1.1474 over 600 epochs) because on a graph
with average degree ~500 a uniformly drawn negative is a real edge about one time in eight, which
puts a high floor under the loss and makes it insensitive to embedding quality. Embedding quality
kept improving for 200 more epochs with no visible movement in the loss. **Do not use the stage-1
loss to decide that stage 1 is done.**

#### Things we tried that did not help

Measured on valid, seed 0, `official`:

| change | valid Hits@20 |
|---|---|
| baseline (uniform negatives, 1:1) | 0.3220 |
| stage-2 negative ratio 1:3 | 0.3124 |
| stage-1 `num_negative_samples` 5 (word2vec convention) | 0.0589 cosine vs 0.1831 |
| degree-proportional ("hard") negatives | **0.0718** |

The degree result is instructive: the official valid/test negatives are uniform random pairs
(mean √(d_u·d_v) ≈ 350) while positives are high-degree (≈ 800), so Hits@20 actively *rewards*
using degree. Training it away with degree-matched negatives destroys the score.

#### What we think is left

Our per-seed test spans 0.1419–0.2497, which brackets 0.2326, and our 5-seed mean has a standard
error of 0.0179 — so the published value sits about 2.4 standard errors above our mean. Combined
with the single-embedding protocol, the most plausible residual explanation is **library drift**:
the leaderboard entry dates from 2020–21 against PyG 1.5/1.6, whose `Node2Vec` walk sampler and
skip-gram have since been rewritten (`pyg-lib` did not exist then, and today PyG 2.8 refuses to run
`Node2Vec` without it). We could not test that directly, because installing a 2020-era PyG against
torch 2.14 on aarch64/CUDA 13 is not feasible on this machine.

We report the gap rather than tune it away. `q` and the scorer were fitted on valid; the runner
reads test once at the end.

## A trap this method hit, worth knowing about

`torch_cluster`'s biased-walk kernel is only correct for **`p = 1`, `q >= 1`**. Outside that region its
rejection sampler **silently returns uniform walks** rather than raising. Measured on a 6-node graph
(200,000 walks, walk sitting on a node having arrived from a neighbour, probability of stepping *away*):

| setting | measured | node2vec theory | |
|---|---|---|---|
| `p=1, q=1` | 0.335 | 0.333 | correct |
| `p=1, q=2` | 0.199 | 0.200 | correct |
| `p=1, q=4` | 0.111 | 0.111 | correct |
| `p=1, q=10` | 0.049 | 0.048 | correct |
| `p=1, q=0.9` | 0.333 | 0.357 | **silently uniform** |
| `p=1, q=0.5` | 0.333 | 0.500 | **silently uniform** |
| `p=1, q=0.25` | 0.332 | 0.667 | **silently uniform** |
| `p=2, q=1` | 0.333 | 0.400 | **silently uniform** |
| `p=0.5, q=0.5` | 0.333 | 0.400 | **silently uniform** |

A config with `q = 0.5` would therefore have trained plain DeepWalk and reported it as node2vec — the
kind of bug that does not show up as an error or an obviously wrong number. `Node2VecPredictor` now
**refuses** `p != 1` or `q < 1` with an explanatory error, and
`tests/test_node2vec.py::test_walk_bias_is_actually_applied` pins the probabilities above.

The practical cost: we can explore the **BFS-like** direction (`q >= 1`, walks stay local) but not the
**DFS-like** direction (`q < 1`, walks push outward). If the team wants `q < 1`, that needs a different
walk implementation — writing the second-order sampler by hand is the straightforward option.

## Files

| file | what it is |
|---|---|
| `model.py` | `Node2VecPredictor`, the `LinkMLP` scorer, and the walk-backend guard |
| `config.yaml` | node2vec hyperparameters (the committed results use this) |
| `config_deepwalk.yaml` | `p = q = 1`, the DeepWalk / OGB-baseline comparison |
| `config_ep300.yaml` | 300 stage-1 epochs; differs from `config.yaml` in that one value |
| `walkthrough.ipynb` | load data → walks on a 6-node graph → train → score → Hits@20 (runs in ~1 min) |
| `method_card.md` | one page for the slides owner: intuition, objective, worked `p`/`q` example, figure |
| `../deepwalk/` | the `p = q = 1` subclass, so DeepWalk results get their own directory |
| `../node2vec_ep300/` | the 300-epoch subclass, so the counter-example gets its own directory |

`tests/test_node2vec.py` covers the interface contract (shapes, symmetry, log rows, no test leakage,
early stopping, negative sampling) on the 8-node toy split — run it with plain `pytest`, no download.
