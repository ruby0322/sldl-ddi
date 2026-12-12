# Method card — node2vec (`node_embedding` family, deep dive)

*For the slides owner. All Hits@20 figures here are **fractions** (0.23 = 23.26% on the OGB leaderboard).*

## One-sentence intuition

node2vec treats random walks on the drug–drug interaction graph as sentences and learns one vector
per drug the way word2vec learns one per word — drugs that keep turning up near each other on walks
end up with similar vectors — and then a small classifier decides whether two vectors look like an
interacting pair.

## The objective

Stage 1 is unsupervised. Every walk is cut into windows of `context_size`; for a centre node $u$ and a
node $v$ in its window, node2vec maximises

$$\mathcal{L} \;=\; \sum_{u \in V} \sum_{v \in N_S(u)} \Big[ \log \sigma\big(\mathbf{z}_u^\top \mathbf{z}_v\big) \;+\; \sum_{k=1}^{K} \log \sigma\big(-\mathbf{z}_u^\top \mathbf{z}_{n_k}\big) \Big]$$

| symbol | meaning | our value |
|---|---|---|
| $V$ | the 4,267 drugs (nodes) | — |
| $\mathbf{z}_u \in \mathbb{R}^{d}$ | the embedding being learned for drug $u$ — the only parameters in stage 1 | $d = 128$ |
| $N_S(u)$ | the nodes that co-occur with $u$ inside a walk window ("network neighbourhood" under walk strategy $S$) | window `context_size = 20` over walks of length 40 |
| $\sigma(x) = 1/(1+e^{-x})$ | logistic sigmoid | — |
| $n_k$ | the $k$-th *negative* node, drawn at random, pushed away from $u$ | $K = 1$ |
| $K$ | negative samples per positive pair | 1 |

The first term pulls co-occurring drugs together; the second keeps everything from collapsing to one
point. **No edge labels, and no valid or test edges, enter stage 1.**

Stage 2 freezes $\mathbf{z}$ and trains a 3-layer MLP $f$ on the elementwise (Hadamard) product, with
binary cross-entropy against sampled non-edges:

$$\hat{y}_{uv} \;=\; \sigma\big(f(\mathbf{z}_u \odot \mathbf{z}_v)\big)$$

The Hadamard product is what makes the score symmetric in $(u,v)$, as the project's interface requires.

## How $p$ and $q$ bias the walk — worked example

node2vec's walk is *second-order*: the next step depends on where the walk just came from. Standing at
$v$ having arrived from $t$, each neighbour $x$ of $v$ gets an unnormalised weight set by its distance
$d_{tx}$ from $t$:

$$\alpha(t,x) = \begin{cases} 1/p & d_{tx} = 0 \quad \text{(step back to } t) \\ 1 & d_{tx} = 1 \quad \text{(stay beside } t) \\ 1/q & d_{tx} = 2 \quad \text{(step away from } t) \end{cases}$$

- **$p$ (return parameter)** — large $p$ discourages immediately backtracking.
- **$q$ (in-out parameter)** — $q > 1$ keeps the walk in the neighbourhood it started in (**BFS-like**,
  emphasises local/structural roles); $q < 1$ lets it push outward (**DFS-like**, emphasises communities).
- $p = q = 1$ removes both biases, which is exactly **DeepWalk**.

**Six-node example.** A triangle `0–1–2`, a bridge `2–3`, and a triangle `3–4–5`:

```
    0            4
   / \          / \
  1---2 ------ 3---5
         bridge
```

The walk is at **2**, having arrived from **1**. Neighbours of 2 are `{0, 1, 3}`:

| next | distance from $t=1$ | weight | $q=1$ (DeepWalk) | $q=2$ | $q=4$ |
|---|---|---|---|---|---|
| **1** — back where it came from | $d=0$ | $1/p = 1$ | 0.333 | 0.400 | 0.444 |
| **0** — the third triangle corner | $d=1$ | $1$ | 0.333 | 0.400 | 0.444 |
| **3** — *across the bridge* | $d=2$ | $1/q$ | 0.333 | 0.200 | 0.111 |

Raising $q$ from 1 to 4 drops the chance of crossing the bridge from one-in-three to one-in-nine: the
walk stays inside its own triangle and the embedding learns local structure instead of long-range
community membership. Measured on this exact graph over 200,000 walks, the sampler reproduces those
probabilities to three decimals (0.335 / 0.199 / 0.111) — pinned by
`tests/test_node2vec.py::test_walk_bias_is_actually_applied`.

> **Implementation caveat worth one slide.** The only biased-walk kernel available to us
> (`torch_cluster`) is correct for $p = 1, q \ge 1$ but silently returns **uniform** walks when
> $q < 1$ or $p \ne 1$ — it does not raise. A `q = 0.5` config would therefore have been plain
> DeepWalk reported under the node2vec name. Measured: $q = 0.5$ gives 0.333 for the bridge step where
> theory says 0.500. `Node2VecPredictor` now refuses that region outright. This is why every number
> below uses $q \ge 1$.

## Figure

![node2vec results](method_card_figure.png)

*Left:* train / valid / test Hits@20, mean ± sd over 5 seeds, for each scenario, with the OGB paper's
node2vec test figure as a dashed line. *Right:* stage 1's skip-gram loss converges smoothly while
stage 2's valid Hits@20 stays noisy from epoch to epoch — which is why model selection on a single
valid peak is fragile on this dataset.

## Results

Mean ± sample sd over seeds 0–4, fractions, scored by `common.evaluate`:

| method | scenario | train | valid | **test Hits@20** |
|---|---|---|---|---|
| node2vec (`q=4`) | `official` | 0.3578 | 0.2898 | **0.1889 ± 0.0400** |
| node2vec (`q=4`) | `edges0.5` | 0.1658 | 0.1109 | **0.0881 ± 0.0228** |
| node2vec (`q=4`) | `random` | 0.4505 | 0.4051 | **0.3612 ± 0.0392** |
| DeepWalk (`q=1`) | `official` | 0.3076 | 0.2533 | **0.1539 ± 0.0104** |
| *OGB paper, Table 11* | `official` | *0.3782* | *0.3292* | ***0.2326 ± 0.0209*** |

The paper's row is DeepWalk in disguise (its script never sets $p$ or $q$), so the honest comparison
to it is our 0.1539. See `README.md` for what was checked in chasing that gap.

## The slide worth stealing: valid does not predict test here

Across our 5 seeds, the seed with the **worst** validation score has the **best** test score:

| seed | valid | test |
|---|---|---|
| 0 | 0.3366 | 0.1853 |
| 3 | **0.2387** (lowest) | **0.2497** (highest) |

Because `ogbl-ddi`'s official split groups drugs by protein target, validation and test are not
samples from the same distribution. Early stopping and hyperparameter search on validation — the
standard recipe, and what OGB's own script does — is therefore close to a lottery with respect to
test.

We have a clean demonstration. Stage 1 at OGB's 100 epochs is measurably undertrained at $q = 4$
(raw-embedding cosine valid Hits@20 peaks at 0.1831 at 300 epochs, versus 0.1140 at 100). Retraining
all 5 seeds at 300 epochs improved the embedding by 61% on that measure, **raised validation Hits@20
from 0.2898 to 0.3206, and lowered test Hits@20 from 0.1889 to 0.1575.** Doing the "right" thing by
the validation set made the reported metric worse.

The methodological point for the audience: *a validation split inherits the bias of how it was cut.*
When the split is deliberately adversarial, a better validation score is not evidence of a better
model, and a benchmark number selected on validation carries that lottery inside it.

## Pros and cons — all backed by the table above

**Pros**

1. **It needs no node features at all.** `ogbl-ddi` ships none, and node2vec still reaches 0.1889 on
   `official` and 0.3612 on `random` from pure topology. Where features are missing or unreliable,
   this is the floor a method has to beat.
2. **The walk bias is a cheap, genuine lever.** Moving $q$ from 1 to 4 lifts test Hits@20 from 0.1539
   to 0.1889 — 23% relative — at identical cost, and it was chosen on valid only. Intuition worth a
   slide: on a graph of average degree ~500, forcing walks to stay local makes the skip-gram learn
   something close to *shared-neighbour* structure, which is exactly what Adamic-Adar computes
   directly in the `link_prediction` family.
3. **Two independent stages, so the embeddings are reusable.** Stage 1 never sees a label; its 4,267
   vectors can feed any downstream task. Training is small and quick — 875k parameters, 5–9 min per
   seed on one GPU.

**Cons**

1. **It memorises rather than generalises.** On `official`, train 0.3578 → test 0.1889 (ratio 1.9);
   on `random` the same method gives 0.4505 → 0.3612 (ratio 1.25). A transductive lookup table has
   nothing to say about drugs whose protein targets it never walked over, which is precisely what the
   official split holds out. GraphSAGE's published 53.90% is the counter-example: message passing
   computes an embedding *from a neighbourhood*, so it survives the shift.
2. **It needs the graph to stay dense.** Halving the training edges (`edges0.5`) drops test to 0.0881
   — 47% of the score from 50% of the edges. Walk co-occurrence statistics degrade fast.
3. **High variance and fragile model selection.** Per-seed test on `official` ranges 0.1419–0.2497
   (± 0.0400), and valid Hits@20 swings by points between neighbouring epochs (figure, right panel).
   Any single-peak early-stopping rule is partly sampling noise, which is why 5 seeds is a floor
   here, not a formality.

## Citations

- Grover, A. & Leskovec, J. **node2vec: Scalable Feature Learning for Networks.** KDD 2016.
  <https://doi.org/10.1145/2939672.2939754> — the method, and the $p$/$q$ biased walk.
- Perozzi, B., Al-Rfou, R. & Skiena, S. **DeepWalk: Online Learning of Social Representations.**
  KDD 2014. <https://doi.org/10.1145/2623330.2623732> — the unbiased special case ($p = q = 1$).
- Mikolov, T. et al. **Distributed Representations of Words and Phrases and their Compositionality.**
  NeurIPS 2013. — skip-gram with negative sampling, the objective above.
- Hu, W. et al. **Open Graph Benchmark: Datasets for Machine Learning on Graphs.** NeurIPS 2020.
  <https://arxiv.org/abs/2005.00687> — `ogbl-ddi`, the Hits@20 protocol, and the baseline numbers
  (Table 11, in percent). Reference hyperparameters come from `examples/linkproppred/ddi/node2vec.py`
  and `mlp.py` in <https://github.com/snap-stanford/ogb>.
