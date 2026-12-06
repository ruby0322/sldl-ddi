# GraphSAGE (family: gnn, deep dive)

GraphSAGE (Hamilton et al., 2017) with mean aggregation, set up as in the OGB `ogbl-ddi` example
(Hu et al., 2020):

- **Input:** a learnable 256-d embedding per drug, since ddi has no node features.
- **Encoder:** 2 × `SAGEConv` on the training graph (both directions):
  `h_v' = W_1 h_v + W_2 · mean_{u ∈ N(v)} h_u`, with ReLU and dropout between the layers.
- **Decoder:** a 2-layer MLP on `h_u ⊙ h_v`, which outputs one logit per pair. The element-wise
  product makes the score symmetric in (u, v).
- **Training:** binary cross-entropy on training edges against the same number of uniformly sampled
  negatives. Negatives exclude training edges and self-loops; about 12% of all ddi pairs are training
  edges, so unfiltered random pairs would often be positives. Optimizer: Adam (lr 0.005). Each
  part's gradient is clipped to norm 1.
- **Model selection:** valid Hits@20 is computed after every epoch, and the epoch with the best
  value is kept. Training stops early after `patience` epochs without improvement. `train_log.csv`
  marks the kept epoch with `selected = 1`.

The training loop is shared with the other GNNs in [`../base.py`](../base.py); this folder only picks
the convolution. Hyperparameters are in [`config.yaml`](config.yaml); every key is required.

```bash
python -m common.cli --method methods.gnn.graphsage.model:GraphSAGEPredictor \
    --config methods/gnn/graphsage/config.yaml --scenario official --seeds 0-4
```

Repeat with `--scenario edges0.5` and `--scenario random`.

## Walkthrough

[`walkthrough.ipynb`](walkthrough.ipynb) explains the method for the talk and the demo. It covers:
- Hits@20 on a toy example.
- One GraphSAGE layer computed by hand and checked against `SAGEConv`, next to a GCN layer.
- The whole model on one screen, with the same parameter count as `base.py`.
- Why negatives must be filtered, with five epochs of live training.
- The results of the 30 formal runs, read from `results/gnn/`.

It runs top to bottom in under a minute on a laptop CPU and does not retrain the full model. It needs
the dataset and Jupyter. Its last section also reads the git-ignored score files of official seed 0,
and skips its figure when they are missing.

```bash
jupyter notebook methods/gnn/graphsage/walkthrough.ipynb
```

[`method_card.md`](method_card.md) is the method card for the slides owner, written in Traditional Chinese.
It covers the intuition, formula, toy example, figure, results, pros and cons, and citations. Each
section opens with a short takeaway for the slides, followed by an explanation for the speaker. Its figure,
[`method_card.png`](method_card.png), is drawn by `python methods/gnn/graphsage/method_card_figure.py`.

## Runtime

Measured on the formal runs (5 seeds per scenario, one run at a time, peak memory about 2 GB):

| Machine | Device | Scenario | Per epoch (median) | Training time per run |
| --- | --- | --- | --- | --- |
| Apple M4, 16 GB | CPU | official | 8.4–9.2 s | 26.0–30.5 min |
| Apple M4, 16 GB | CPU | random | 8.3–9.1 s | 27.5–29.7 min |
| Apple M4, 16 GB | CPU | edges0.5 | 3.3 s | 6.9–11.0 min |

Two of the 15 full-graph runs (official seeds 1 and 4) took just over 30 minutes on this Mac. The
30-minute budget is defined on the course workstation and still needs checking there. Use
`device: auto` on the workstation, which picks CUDA. MPS is slower than the CPU for this model, so
`auto` never picks it.
The sparse CSR adjacency (`sparse_adjacency: true`) is about 2× faster than a plain `edge_index` on
CPU and gives the same outputs (max difference 2e-7). If it fails on a GPU, set it to `false`.

1,421,057 trainable parameters: embedding 1,092,352, SAGEConv layers 262,656, predictor 66,049.

## Results

Seeds 0–4, `config.yaml` as committed, code at commit `c7f00ca`, Apple M4 CPU. Values are
**fractions**, given as mean ± sample standard deviation (n − 1). Per-seed files are in
`results/gnn/graphsage/<scenario>/seed<k>/`.

| Scenario | valid Hits@20 | test Hits@10 | test Hits@20 | test Hits@50 |
| --- | --- | --- | --- | --- |
| official | 0.6787 ± 0.0041 | 0.3644 ± 0.1042 | **0.5450 ± 0.0713** | 0.8219 ± 0.0391 |
| random | 0.9094 ± 0.0104 | 0.7384 ± 0.1022 | **0.8836 ± 0.0184** | 0.9413 ± 0.0064 |
| edges0.5 | 0.5010 ± 0.0198 | 0.1708 ± 0.0561 | **0.2745 ± 0.0495** | 0.4919 ± 0.0526 |

Test Hits@20 for seeds 0–4:

- official: 0.5084, 0.5658, 0.5258, 0.4686, 0.6563
- random: 0.8782, 0.8814, 0.8807, 0.8639, 0.9139
- edges0.5: 0.2468, 0.3329, 0.2138, 0.3167, 0.2624

Reference values from the OGB paper (Table 11) are in **percent**: official split 53.90 ± 4.74, which is
0.5390 ± 0.0474 as a fraction, and random split 80.88 ± 2.42, which is 0.8088 ± 0.0242.

- **The official split matches OGB.** Test Hits@20 is 0.5450 against 0.5390, a difference of 0.006,
  well inside one standard deviation.
- **Valid is stable but test is not.** Valid Hits@20 varies by only 0.004 across seeds, while test
  ranges from 0.47 to 0.66, and test Hits@10 from 0.19 to 0.47. In the official protein-target split,
  test drugs mostly bind different proteins than the train and valid drugs (OGB paper), so a model
  chosen on valid can still land anywhere on test.
- **A random split is much easier** (0.88 against 0.55), and its valid–test gap almost disappears
  (0.91 against 0.88). Our `random` scenario is the team's own re-split, so it is not directly
  comparable to OGB's 0.8088, which used a different random split.
- **Half the training edges halves test Hits@20** (0.27 against 0.55). Two effects are mixed here: the
  encoder sees half the graph, and each epoch has half as many gradient steps, because the epoch
  count stays at 200. Early stopping (patience 50) ended 4 of the 5 runs, between epochs 127 and 178,
  on a noisy valid curve. Longer training might narrow the gap. Hyperparameters may be tuned on valid
  only, never on test.

## Notes

- **Runs are not bit-reproducible, not even on CPU.** We trained official seed 0 for 2 epochs twice
  in one process with the same config. The epoch-1 losses already differed in the eighth digit, and
  after 2 epochs the valid scores differed by up to 0.013. Over 200 epochs the differences grow: an
  earlier full run of seed 0 with this config scored test Hits@20 0.3920, and the formal run 0.5084.
  The likely cause is floating-point sums done in a different order by multithreaded kernels (torch
  used 4 threads); this was not isolated further. On CUDA, PyG's scatter kernels are also
  non-deterministic. This is why the result is the 5-seed mean ± std, never a single seed.
- `checkpoint.pt` (git-ignored) holds the model weights and the final node representations
  (`node_repr`, 4267 × 256).

## References

- Hamilton, W. L., Ying, R., Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs.* NeurIPS 2017.
- Hu, W. et al. (2020). *Open Graph Benchmark: Datasets for Machine Learning on Graphs.* NeurIPS 2020.
