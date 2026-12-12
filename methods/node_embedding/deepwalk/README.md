# DeepWalk — `node_embedding` family (related method)

DeepWalk (Perozzi et al., KDD 2014) is node2vec with `p = q = 1`: the walk applies neither the return
bias nor the in-out bias. It is therefore the *same model*, and `DeepWalkPredictor` is a three-line
subclass of `Node2VecPredictor` that exists only so its results get their own directory
(`name` decides the results path).

There is deliberately **no `config.yaml` here** — a second copy of the same hyperparameters would drift
out of sync. The one config lives with the deep dive:

```bash
python -m common.cli --method methods.node_embedding.deepwalk.model:DeepWalkPredictor \
    --config methods/node_embedding/node2vec/config_deepwalk.yaml --scenario official --seeds 0-4
```

This configuration is also what OGB's own "node2vec" baseline runs — its script never passes `p` or `q`,
so it uses PyG's defaults `p = q = 1`. It is the run to compare against the paper's 23.26 ± 2.09
(percent; `metrics.json` uses fractions). See `../node2vec/README.md` for the full write-up, the
install notes and the results.
