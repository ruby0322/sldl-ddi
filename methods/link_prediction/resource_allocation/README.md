# Resource Allocation

Common neighbors weighted by 1/degree; isolated nodes contribute zero.

Uses the shared training graph only. CPU dense matrix computation; zero trainable parameters.
Validation and test scores are evaluated by the shared runner.

From repository root (after moving this folder to `methods/link_prediction/`):

```powershell
python -m pytest methods/link_prediction/resource_allocation/test_resource_allocation.py
python -m common.cli --method methods.link_prediction.resource_allocation.model:ResourceAllocationPredictor --config methods/link_prediction/resource_allocation/config.yaml --scenario official --seeds 0-4
```

Repeat the CLI command for `edges0.5` and `random`. The results and interpretation will be added after formal experiments.
