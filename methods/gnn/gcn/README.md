# GCN (family: gnn)

Graph Convolutional Network (Kipf & Welling, 2017), set up as in the OGB `ogbl-ddi` example
(Hu et al., 2020) and identical to [GraphSAGE](../graphsage/README.md) except for the convolution:

- **GCN layer:** `h_v' = W · Σ_{u ∈ N(v) ∪ {v}} h_u / √(d̃_u d̃_v)`, where `d̃` is the degree plus 1
  for the self-loop. The node itself counts as one more neighbour, and it shares the same `W`.
  Neighbours with a high degree contribute less.
- **GraphSAGE layer, for comparison:** `h_v' = W_1 h_v + W_2 · mean_{u ∈ N(v)} h_u` keeps a separate
  weight for the node itself.
- **Shared with GraphSAGE:** the input embeddings, the 2-layer MLP on `h_u ⊙ h_v`, the sampled
  negatives, the hyperparameters and model selection on valid Hits@20. All of it is in
  [`../base.py`](../base.py), so any difference in results comes from the aggregation alone.
- **Caching:** the normalised adjacency is computed once per run (`cached=True`), because the
  training graph never changes during training.

```bash
python -m common.cli --method methods.gnn.gcn.model:GCNPredictor \
    --config methods/gnn/gcn/config.yaml --scenario official --seeds 0-4
```

Repeat with `--scenario edges0.5` and `--scenario random`.

## Runtime

| Machine | Device | Per epoch | Peak memory |
| --- | --- | --- | --- |
| Apple M4, 16 GB | CPU | ~9.8 s | ~2 GB |

At this speed, 200 epochs take about 33 minutes on that Mac. The 30-minute budget is defined on the
course workstation; use `device: auto` there, which picks CUDA. The sparse CSR adjacency gives the same
outputs as a plain `edge_index` (max difference 7e-7) and is about 1.6× faster per layer on CPU.

1,289,985 trainable parameters: embedding 1,092,352, GCNConv layers 131,584, predictor 66,049.

## Results

Reference (OGB paper, Table 11, **percent**): official split 37.07 ± 5.07.
Divide by 100 to compare with `metrics.json`, which stores fractions.

Smoke test only (official, seed 0, 5 epochs, CPU): valid Hits@20 0.1689, test Hits@20 0.1240.
Full 5-seed results for `official`, `edges0.5` and `random` still need to be run.

## Why GCN is expected to trail GraphSAGE on ddi

ddi is dense, with about 500 training neighbours per drug on average. In a GCN layer the node's own
vector is only one of about 500 terms, so its own information is largely averaged away. GraphSAGE keeps
it through `W_1`. This is a common explanation of the OGB gap (37.07 vs 53.90); our runs should test it,
not assume it.

## References

- Kipf, T. N., Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR 2017.
- Hu, W. et al. (2020). *Open Graph Benchmark: Datasets for Machine Learning on Graphs.* NeurIPS 2020.
