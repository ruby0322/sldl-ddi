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

Measured on the formal runs (5 seeds per scenario, one run at a time, peak memory about 2 GB):

| Machine | Device | Scenario | Per epoch (median) | Training time per run |
| --- | --- | --- | --- | --- |
| Apple M4, 16 GB | CPU | official | 10.7–11.8 s | 25.8–40.1 min |
| Apple M4, 16 GB | CPU | random | 10.7–10.9 s | 35.6–36.5 min |
| Apple M4, 16 GB | CPU | edges0.5 | 4.0 s | 6.2–13.4 min |

**On this Mac, 9 of the 10 full-graph runs took longer than 30 minutes** (35.6–40.1 min). Only official
seed 2 stayed under, because it stopped early at epoch 143. The 30-minute budget is defined on the
course workstation, so one run there must confirm it fits. Use `device: auto` on the workstation,
which picks CUDA. GCN is slower per epoch than GraphSAGE on CPU, even though it has fewer parameters.
The sparse CSR adjacency gives the same
outputs as a plain `edge_index` (max difference 7e-7) and is about 1.6× faster per layer on CPU.

1,289,985 trainable parameters: embedding 1,092,352, GCNConv layers 131,584, predictor 66,049.

## Results

Seeds 0–4, `config.yaml` as committed, code at commit `c7f00ca`, Apple M4 CPU. Values are
**fractions**, given as mean ± sample standard deviation (n − 1). Per-seed files are in
`results/gnn/gcn/<scenario>/seed<k>/`.

| Scenario | valid Hits@20 | test Hits@10 | test Hits@20 | test Hits@50 |
| --- | --- | --- | --- | --- |
| official | 0.5563 ± 0.0335 | 0.2214 ± 0.0263 | **0.3606 ± 0.0489** | 0.5903 ± 0.0311 |
| random | 0.7533 ± 0.0294 | 0.4815 ± 0.1805 | **0.7001 ± 0.0576** | 0.8366 ± 0.0199 |
| edges0.5 | 0.2959 ± 0.0544 | 0.1265 ± 0.0431 | **0.1973 ± 0.0314** | 0.3904 ± 0.0497 |

Test Hits@20 for seeds 0–4:

- official: 0.3866, 0.2853, 0.4172, 0.3560, 0.3582
- random: 0.6849, 0.7535, 0.7273, 0.6070, 0.7278
- edges0.5: 0.2142, 0.2105, 0.2234, 0.1941, 0.1443

Reference value from the OGB paper (Table 11) is in **percent**: official split 37.07 ± 5.07, which
is 0.3707 ± 0.0507 as a fraction.

- **The official split matches OGB.** Test Hits@20 is 0.3606 against 0.3707, a difference of 0.010,
  well inside one standard deviation.
- **Valid and test disagree.** Official seed 2 had the lowest valid score (0.5016) but the highest test
  score (0.4172). It also stopped early, at epoch 143, keeping epoch 93.
- **edges0.5 is held back by early stopping.** 3 of the 5 runs stopped early, at epochs 93, 96 and
  132, and they have the three lowest valid scores (0.23–0.29). The two runs that reached epoch 200
  found their best epoch near the end (epochs 194 and 197, valid 0.36 and 0.34). The valid curve is
  noisy, so patience 50 can end a run too soon. Longer training might raise this row.
  Hyperparameters may be tuned on valid only, never on test.

## GCN against GraphSAGE on ddi

ddi is dense, with about 500 training neighbours per drug on average. In a GCN layer the node's own
vector is only one of about 500 terms, so its own information is largely averaged away. GraphSAGE keeps
it through `W_1`. This is a common explanation of the OGB gap (37.07 vs 53.90).

Our runs agree with the gap. Test Hits@20 is below GraphSAGE's in every scenario:

| Scenario | GCN | GraphSAGE |
| --- | --- | --- |
| official | 0.3606 | 0.5450 |
| random | 0.7001 | 0.8836 |
| edges0.5 | 0.1973 | 0.2745 |

On official and random, every GraphSAGE seed scores higher than every GCN seed. On official, the
lowest GraphSAGE score is 0.4686 and the highest GCN score is 0.4172.

The gap alone does not prove the explanation, because the two layers differ in more than the self
weight: they also normalise differently. An ablation would test it.

## Notes

- Runs are not bit-reproducible, even on CPU. See the note in the [GraphSAGE README](../graphsage/README.md#notes);
  the training loop is the same.

## References

- Kipf, T. N., Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR 2017.
- Hu, W. et al. (2020). *Open Graph Benchmark: Datasets for Machine Learning on Graphs.* NeurIPS 2020.
