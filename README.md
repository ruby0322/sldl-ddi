# sldl-ddi

Link prediction on OGB `ogbl-ddi` (drug–drug interactions), comparing methods from several families —
team 10's final project for NTU SLDL (IM5056), Fall 2026.

## Setup

```bash
# 1. Install the PyTorch build for your machine (CPU, CUDA, or the course workstation's aarch64 build).
# 2. Then:
pip install -r requirements.txt
# 3. node2vec and DeepWalk also need two compiled packages (see below):
pip install pyg-lib torch_cluster -f https://data.pyg.org/whl/torch-2.9.0+cu128.html
# 4. Get the data and test:
python -m common.data --download   # downloads and verifies ogbl-ddi into data/ (no-op if already there)
pytest                             # should pass
```

`pyg-lib` and `torch_cluster` aren't in `requirements.txt` because their wheels must match the installed
PyTorch build. The URL above is for PyTorch 2.9 with CUDA 12.8; change `torch-<version>+<cuda>` to match
the output of `python -c "import torch; print(torch.__version__)"`, using `.0` for the patch version
(2.9.1 uses `torch-2.9.0`). If there's no `torch_cluster` wheel for that build, compile it with
`pip install torch_cluster --no-build-isolation`. Without these packages, the node2vec tests fail; the other
methods still work. Details are in the
[node2vec README](methods/node_embedding/node2vec/README.md#environment--read-this-before-installing).

## Quick start

```bash
python -m common.cli --method methods.other.random_baseline.model:RandomPredictor \
    --config methods/other/random_baseline/config.yaml --scenario official --seeds 0-4
```

Expected: test Hits@20 close to 0 (it is a random scorer). Results go to `results/other/random_baseline/official/seed<k>/`.
On a new machine, also run `pytest -m data` once (see AGENTS.md).

## Repository layout

| Path | What |
| --- | --- |
| `common/` | Shared loader (`data.py`), metrics (`evaluate.py`), base class (`interface.py`), result writer (`io.py`), runner and CLI |
| `methods/<family>/<method>/` | One folder per method; copy `methods/other/random_baseline/` to start |
| `results/` | Per-method, per-scenario, per-seed outputs |
| `docs/superpowers/` | Contract (spec) and implementation plan |

Rules for contributors and coding agents: [AGENTS.md](AGENTS.md).

## Data and citation

`ogbl-ddi` is released by the Open Graph Benchmark under CC-0 and is built from DrugBank.

- Hu, W., Fey, M., Zitnik, M., Dong, Y., Ren, H., Liu, B., Catasta, M., Leskovec, J. (2020).
  *Open Graph Benchmark: Datasets for Machine Learning on Graphs.* NeurIPS 2020. https://ogb.stanford.edu
- Wishart, D. S. et al. (2018). *DrugBank 5.0: a major update to the DrugBank database for 2018.* Nucleic Acids Research.
