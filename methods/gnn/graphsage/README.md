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

## Runtime

| Machine | Device | Per epoch | Peak memory |
| --- | --- | --- | --- |
| Apple M4, 16 GB | CPU | 7.5–9.4 s | ~2 GB |

A full 200-epoch run took 31 minutes on that Mac (9.4 s per epoch, with other work running), just
over the 30-minute budget, which is defined on the course workstation. There, use
`device: auto`, which picks CUDA. MPS is slower than the CPU for this model, so `auto` never picks it.
The sparse CSR adjacency (`sparse_adjacency: true`) is about 2× faster than a plain `edge_index` on
CPU and gives the same outputs (max difference 2e-7). If it fails on a GPU, set it to `false`.

1,421,057 trainable parameters: embedding 1,092,352, SAGEConv layers 262,656, predictor 66,049.

## Results

Reference (OGB paper, Table 11, **percent**): official split 53.90 ± 4.74, random split 80.88 ± 2.42.
Divide by 100 to compare with `metrics.json`, which stores fractions.

First full run (official, seed 0, 200 epochs, Apple M4 CPU, 31 min). Not yet in `results/`:

| Hits@20 | train | valid | test |
| --- | --- | --- | --- |
| seed 0 | 0.7863 | 0.6826 | **0.3920** |

- Valid Hits@20 kept rising until about epoch 140, then stayed between 0.64 and 0.67. The kept epoch
  was 172 (0.6826), and early stopping never triggered.
- Test Hits@20 0.3920 is below the OGB mean (0.5390 ± 0.0474), while valid is above OGB's 0.6262.
  ddi's protein-target split gives a large, noisy valid–test gap, so one seed cannot settle this.
  Compare after all 5 seeds. Hyperparameters may be tuned on valid only, never on test.

Full 5-seed results for `official`, `edges0.5` and `random` still need to be run.

## Notes

- On CUDA, PyG's scatter and sparse kernels are not bit-deterministic, so rerunning the same seed on
  a GPU can differ slightly. On CPU, runs are reproducible.
- `checkpoint.pt` (git-ignored) holds the model weights and the final node representations
  (`node_repr`, 4267 × 256), for plots in the walkthrough.

## References

- Hamilton, W. L., Ying, R., Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs.* NeurIPS 2017.
- Hu, W. et al. (2020). *Open Graph Benchmark: Datasets for Machine Learning on Graphs.* NeurIPS 2020.
