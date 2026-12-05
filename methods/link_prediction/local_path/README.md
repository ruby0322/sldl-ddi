# Local Path Index

Counts length-2 and length-3 walks; initial alpha fixed at 0.001 before test evaluation.

Uses the shared training graph only. CPU dense matrix computation; zero trainable parameters.
Validation and test scores are evaluated by the shared runner.

From repository root (after moving this folder to `methods/link_prediction/`):

```powershell
python -m pytest methods/link_prediction/local_path/test_local_path.py
python -m common.cli --method methods.link_prediction.local_path.model:LocalPathPredictor --config methods/link_prediction/local_path/config.yaml --scenario official --seeds 0-4
```

Repeat the CLI command for `edges0.5` and `random`. The results and interpretation will be added after formal experiments.
