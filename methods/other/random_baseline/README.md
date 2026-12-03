# Random baseline (family: other)

Scores every drug pair with a deterministic pseudo-random number. It exists to check the pipeline
(expected test Hits@20 close to 0) and as the template for new methods.

```bash
python -m common.cli --method methods.other.random_baseline.model:RandomPredictor \
    --config methods/other/random_baseline/config.yaml --scenario official --seeds 0-4
```

Runtime: seconds on CPU. No GPU needed.
