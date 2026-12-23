"""node2vec on ogbl-ddi — the node_embedding family's deep-dive method.

Two stages, exactly as in the OGB baseline
(`examples/linkproppred/ddi/node2vec.py` + `mlp.py` in snap-stanford/ogb):

    Stage 1 (unsupervised)  biased random walks over the *training* graph, then skip-gram with
                            negative sampling. Sees no labels, no valid edges — just the graph.
    Stage 2 (supervised)    freeze the embeddings; train a small MLP on the Hadamard product
                            z_u * z_v with BCE against sampled non-edges. Early-stop on valid Hits@20.

Run it with:

    python -m common.cli --method methods.node_embedding.node2vec.model:Node2VecPredictor \
        --config methods/node_embedding/node2vec/config.yaml --scenario official --seeds 0-4
"""
from __future__ import annotations

import copy
import time

import torch
import torch.nn.functional as F
from torch_geometric.nn import Node2Vec

from common.data import Split, train_edge_index
from common.evaluate import evaluate
from common.interface import LinkPredictor

# Defaults match the OGB ogbl-ddi baseline scripts; config.yaml overrides them.
DEFAULTS: dict = {
    # Stage 1 — random walks + skip-gram (OGB node2vec.py)
    "embedding_dim": 128,
    "walk_length": 40,
    "context_size": 20,
    "walks_per_node": 10,
    "p": 1.0,
    "q": 1.0,
    "num_negative_samples": 1,
    "embedding_epochs": 100,
    "embedding_lr": 0.01,
    "embedding_batch_size": 256,
    "num_workers": 4,
    # Stage 2 — MLP link scorer on z_u * z_v (OGB mlp.py)
    "hidden_channels": 256,
    "num_layers": 3,
    "dropout": 0.5,
    "scorer_epochs": 200,
    "scorer_lr": 0.01,
    "scorer_batch_size": 64 * 1024,
    "patience": 50,
    "negatives": "non_edge",  # "non_edge" (resample collisions with train edges) or "uniform"
    "eval_every": 1,
}


class LinkMLP(torch.nn.Module):
    """Scores a pair from the elementwise product of its two embeddings.

    The Hadamard product is symmetric in (u, v), so `score` is symmetric by construction —
    which the LinkPredictor interface requires. This is OGB's `LinkPredictor` in mlp.py.
    """

    def __init__(self, in_channels: int, hidden_channels: int, num_layers: int, dropout: float):
        super().__init__()
        self.lins = torch.nn.ModuleList()
        if num_layers < 2:
            raise ValueError(f"num_layers must be >= 2, got {num_layers}")
        self.lins.append(torch.nn.Linear(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.lins.append(torch.nn.Linear(hidden_channels, hidden_channels))
        self.lins.append(torch.nn.Linear(hidden_channels, 1))
        self.dropout = dropout

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """Return a logit per pair; apply sigmoid outside for a probability."""
        x = z_i * z_j
        for lin in self.lins[:-1]:
            x = F.dropout(F.relu(lin(x)), p=self.dropout, training=self.training)
        return self.lins[-1](x).squeeze(-1)


def _pair_keys(pairs: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Orientation-free id of each pair: min * n + max (same convention as common.data)."""
    lo, hi = pairs.min(dim=1).values, pairs.max(dim=1).values
    return lo * num_nodes + hi


def _walk_backend(p: float, q: float):
    """Pick a random-walk kernel that can actually do the requested (p, q).

    Two separate traps, both silent if you do not check for them:

    1. PyG 2.8 routes walks through `pyg_lib`, whose kernel is uniform-only — it raises
       "Uniform sampling required for now" whenever p != 1 or q != 1. `torch_cluster` keeps the
       biased (second-order) kernel, with the identical signature. PyG holds the CSR graph on the
       CPU and samples walks inside the DataLoader, so a CPU-only torch_cluster costs nothing.
    2. `torch_cluster`'s biased kernel is only *correct* for p = 1, q >= 1. Outside that region its
       rejection sampler silently returns **uniform** walks instead of failing: measured on a 6-node
       graph, q = 0.9 / 0.5 / 0.25 all give an exactly uniform next step, as do most p != 1 settings,
       while q = 1, 2, 4, 10 reproduce node2vec's probabilities to three decimals. A config with
       q < 1 would therefore quietly run DeepWalk and be reported as node2vec, so we refuse it.
       `tests/test_node2vec.py::test_walk_bias_is_actually_applied` pins this down.
    """
    if p == 1.0 and q == 1.0:
        return None  # unbiased: pyg_lib's own kernel is correct (and runs on the GPU)
    if p != 1.0 or q < 1.0:
        raise ValueError(
            f"p={p}, q={q} is outside the region this project trusts for biased walks (p = 1, q >= 1). "
            f"torch_cluster's rejection sampler silently falls back to uniform walks there, which "
            f"would report DeepWalk results as node2vec. Use q >= 1 (BFS-like, keeps walks local) "
            f"with p = 1, or set p = q = 1 for DeepWalk."
        )
    try:
        import torch_cluster  # noqa: F401  (registers torch.ops.torch_cluster)

        return torch.ops.torch_cluster.random_walk
    except ImportError:
        raise ImportError(
            f"biased walks (p={p}, q={q}) need torch_cluster, because pyg_lib's walk kernel is "
            f"uniform-only. Install it with:\n"
            f"    pip install torch_cluster --no-build-isolation\n"
            f"or set p: 1.0 and q: 1.0 in the config to run DeepWalk-style uniform walks."
        ) from None


class Node2VecPredictor(LinkPredictor):
    name = "node2vec"
    family = "node_embedding"
    deep_dive = True

    # ---------------------------------------------------------------- stage 1
    def _train_embeddings(self, num_nodes: int, edge_index: torch.Tensor, cfg: dict,
                          log: list[dict]) -> torch.Tensor:
        """Random walks + skip-gram on the training graph. Returns the [num_nodes, dim] table."""
        model = Node2Vec(
            edge_index,
            embedding_dim=cfg["embedding_dim"],
            walk_length=cfg["walk_length"],
            context_size=cfg["context_size"],
            walks_per_node=cfg["walks_per_node"],
            p=cfg["p"],
            q=cfg["q"],
            num_negative_samples=cfg["num_negative_samples"],
            num_nodes=num_nodes,
            sparse=True,
        ).to(self.device)
        backend = _walk_backend(cfg["p"], cfg["q"])
        if backend is not None:
            model.random_walk_fn = backend

        loader = model.loader(batch_size=cfg["embedding_batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"])
        opt = torch.optim.SparseAdam(list(model.parameters()), lr=cfg["embedding_lr"])

        model.train()
        for epoch in range(1, cfg["embedding_epochs"] + 1):
            t0 = time.perf_counter()
            total = count = 0.0
            for pos_rw, neg_rw in loader:
                opt.zero_grad()
                loss = model.loss(pos_rw.to(self.device), neg_rw.to(self.device))
                loss.backward()
                opt.step()
                total += loss.item() * pos_rw.size(0)
                count += pos_rw.size(0)
            log.append({"epoch": len(log) + 1, "stage": "embedding", "stage_epoch": epoch,
                        "loss": round(total / max(count, 1), 6), "valid_hits20": None,
                        "seconds": round(time.perf_counter() - t0, 3)})

        return model.embedding.weight.detach()

    # ---------------------------------------------------------------- stage 2
    def _sample_negatives(self, n: int, cfg: dict, generator: torch.Generator) -> torch.Tensor:
        """`n` random pairs (u != v). With negatives="non_edge", resample any that is a train edge.

        ogbl-ddi is dense for its size (1.07M train edges over 4,267 nodes, ~12% of all pairs),
        so uniform pairs would silently label a real interaction as a negative about one time in
        eight. OGB's mlp.py avoids that with `negative_sampling(edge_index, ...)`; the sorted-key
        lookup below does the same thing, and stays on the GPU.
        """
        pairs = torch.empty((0, 2), dtype=torch.long, device=self.device)
        while pairs.shape[0] < n:
            need = n - pairs.shape[0]
            cand = torch.randint(0, self.num_nodes, (2 * need + 16, 2), generator=generator)
            cand = cand.to(self.device)
            cand = cand[cand[:, 0] != cand[:, 1]]
            if cfg["negatives"] == "non_edge":
                keys = _pair_keys(cand, self.num_nodes)
                idx = torch.searchsorted(self._train_keys, keys).clamp(max=self._train_keys.numel() - 1)
                cand = cand[self._train_keys[idx] != keys]
            pairs = torch.cat([pairs, cand[:need]])
        return pairs

    def _train_scorer(self, split: Split, cfg: dict, generator: torch.Generator,
                      log: list[dict]) -> None:
        """Freeze the embeddings; fit the MLP with BCE and early-stop on valid Hits@20."""
        train_edge = split["train"]["edge"].to(self.device)
        valid_pos = split["valid"]["edge"]
        valid_neg = split["valid"]["edge_neg"]
        opt = torch.optim.Adam(self.mlp.parameters(), lr=cfg["scorer_lr"])

        best_hits, best_state, best_epoch, since_best = -1.0, None, 0, 0
        for epoch in range(1, cfg["scorer_epochs"] + 1):
            t0 = time.perf_counter()
            self.mlp.train()
            perm_all = torch.randperm(train_edge.shape[0], generator=generator).to(self.device)
            total = count = 0.0
            for i in range(0, perm_all.shape[0], cfg["scorer_batch_size"]):
                perm = perm_all[i:i + cfg["scorer_batch_size"]]
                pos = train_edge[perm]
                neg = self._sample_negatives(perm.shape[0], cfg, generator)
                opt.zero_grad()
                pos_out = self.mlp(self.z[pos[:, 0]], self.z[pos[:, 1]])
                neg_out = self.mlp(self.z[neg[:, 0]], self.z[neg[:, 1]])
                loss = (F.binary_cross_entropy_with_logits(pos_out, torch.ones_like(pos_out))
                        + F.binary_cross_entropy_with_logits(neg_out, torch.zeros_like(neg_out)))
                loss.backward()
                opt.step()
                total += loss.item() * pos.shape[0]
                count += pos.shape[0]

            hits20 = None
            if epoch % cfg["eval_every"] == 0 or epoch == cfg["scorer_epochs"]:
                hits20 = evaluate(self.score(valid_pos), self.score(valid_neg), ks=(20,))["20"]
                if hits20 > best_hits:
                    best_hits, best_epoch, since_best = hits20, epoch, 0
                    best_state = copy.deepcopy(self.mlp.state_dict())
                else:
                    since_best += 1

            log.append({"epoch": len(log) + 1, "stage": "scorer", "stage_epoch": epoch,
                        "loss": round(total / max(count, 1), 6), "valid_hits20": hits20,
                        "seconds": round(time.perf_counter() - t0, 3)})

            if since_best >= cfg["patience"]:
                break

        if best_state is not None:  # early stopping: score test with the best-valid weights
            self.mlp.load_state_dict(best_state)
        self.best_valid_hits20 = best_hits
        self.best_epoch = best_epoch

    # ---------------------------------------------------------------- interface
    def fit(self, num_nodes: int, split: Split, cfg: dict, generator: torch.Generator) -> list[dict]:
        cfg = {**DEFAULTS, **(cfg or {})}
        self.cfg = cfg
        self.num_nodes = num_nodes
        self.device = torch.device(cfg.get("device")
                                   or ("cuda" if torch.cuda.is_available() else "cpu"))

        # Train edges only, both directions — this is the graph the walks explore.
        edge_index = train_edge_index(split)
        self._train_keys = _pair_keys(split["train"]["edge"], num_nodes).to(self.device).sort().values

        log: list[dict] = []
        self.z = self._train_embeddings(num_nodes, edge_index, cfg, log)  # frozen from here on
        self.mlp = LinkMLP(cfg["embedding_dim"], cfg["hidden_channels"],
                           cfg["num_layers"], cfg["dropout"]).to(self.device)
        self._train_scorer(split, cfg, generator, log)
        return log

    @torch.no_grad()
    def score(self, pairs: torch.Tensor) -> torch.Tensor:
        self.mlp.eval()  # dropout off
        pairs = pairs.to(self.device)
        z_i, z_j = self.z[pairs[:, 0]], self.z[pairs[:, 1]]
        return torch.sigmoid(self.mlp(z_i, z_j)).float().cpu()

    def num_params(self) -> int:
        embedding = self.z.numel()  # the table is trained in stage 1, then frozen
        return int(embedding + sum(p.numel() for p in self.mlp.parameters()))

    def state_dict_for_checkpoint(self) -> dict:
        """Embeddings + scorer, so the demo can plot the 2-D projection without retraining."""
        return {"embedding": self.z.detach().cpu(),
                "mlp": {k: v.cpu() for k, v in self.mlp.state_dict().items()}}
