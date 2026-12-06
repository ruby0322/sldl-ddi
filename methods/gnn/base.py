"""Shared pieces of the GNN family: learnable node embeddings -> GNN encoder -> MLP on h_u * h_v.

Follows the OGB ogbl-ddi example (Hu et al., 2020). ddi has no node features, so every drug gets a learnable
embedding that is the GNN's input. A pair is scored by an MLP on the element-wise product of the two GNN
outputs, so score(u, v) == score(v, u) exactly. Subclasses only choose the graph convolution.
"""
from __future__ import annotations

import abc
import copy
import time

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.utils import to_torch_csr_tensor

from common.data import Split, train_edge_index
from common.evaluate import evaluate
from common.interface import LinkPredictor

# Every key must be in config.yaml, so metrics.json records the full configuration of each run.
CONFIG_KEYS = ("hidden_channels", "num_layers", "predictor_layers", "dropout", "lr", "batch_size",
               "epochs", "patience", "grad_clip", "sparse_adjacency", "device")


def pick_device(name: str) -> torch.device:
    """'auto' -> cuda if available, else cpu. (MPS is slower than CPU for PyG message passing.)"""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def sample_negatives(num_nodes: int, count: int, is_edge: torch.Tensor,
                     generator: torch.Generator) -> torch.Tensor:
    """`count` uniformly random pairs [count, 2] that are neither self-loops nor training edges.

    `is_edge` is a dense [num_nodes, num_nodes] bool matrix of training edges (both directions).
    ddi is dense (~12% of all pairs are training edges), so unfiltered random pairs would often be positives.
    """
    found, have = [], 0
    while have < count:
        cand = torch.randint(0, num_nodes, (count - have + count // 4 + 16, 2), generator=generator)
        cand = cand[(cand[:, 0] != cand[:, 1]) & ~is_edge[cand[:, 0], cand[:, 1]]][: count - have]
        if cand.shape[0] == 0 and not (~is_edge).fill_diagonal_(False).any():
            raise ValueError("no negative pairs exist: every pair of distinct nodes is a training edge")
        found.append(cand)
        have += cand.shape[0]
    return torch.cat(found) if found else torch.empty((0, 2), dtype=torch.long)


class Encoder(nn.Module):
    """Graph convolutions with ReLU and dropout between them (none after the last one)."""

    def __init__(self, convs: list[nn.Module], dropout: float):
        super().__init__()
        self.convs = nn.ModuleList(convs)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x, adj)
            if i < len(self.convs) - 1:
                x = F.dropout(F.relu(x), p=self.dropout, training=self.training)
        return x


class PairPredictor(nn.Module):
    """MLP on h_u * h_v -> one logit per pair. The product makes the score symmetric in (u, v)."""

    def __init__(self, channels: int, num_layers: int, dropout: float):
        super().__init__()
        hidden = [nn.Linear(channels, channels) for _ in range(num_layers - 1)]
        self.lins = nn.ModuleList(hidden + [nn.Linear(channels, 1)])
        self.dropout = dropout

    def forward(self, h_u: torch.Tensor, h_v: torch.Tensor) -> torch.Tensor:
        x = h_u * h_v
        for lin in self.lins[:-1]:
            x = F.dropout(F.relu(lin(x)), p=self.dropout, training=self.training)
        return self.lins[-1](x).squeeze(-1)


class GNNLinkModel(nn.Module):
    """Node embedding table + GNN encoder + pair predictor."""

    def __init__(self, num_nodes: int, convs: list[nn.Module], channels: int, predictor_layers: int,
                 dropout: float):
        super().__init__()
        self.emb = nn.Embedding(num_nodes, channels)
        nn.init.xavier_uniform_(self.emb.weight)
        self.encoder = Encoder(convs, dropout)
        self.predictor = PairPredictor(channels, predictor_layers, dropout)

    def encode(self, adj: torch.Tensor) -> torch.Tensor:
        """Representation of every node, [num_nodes, channels]."""
        return self.encoder(self.emb.weight, adj)

    def decode(self, h: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
        """Logits for [N, 2] pairs, given node representations h."""
        return self.predictor(h[pairs[:, 0]], h[pairs[:, 1]])


class GNNPredictor(LinkPredictor):
    """Trains a GNNLinkModel with sampled negatives; keeps the epoch with the best valid Hits@20."""

    family = "gnn"

    @abc.abstractmethod
    def make_conv(self, in_channels: int, out_channels: int) -> nn.Module:
        """One graph convolution layer, called with (x, adj) where adj is a sparse CSR matrix or edge_index."""

    def fit(self, num_nodes: int, split: Split, cfg: dict, generator: torch.Generator) -> list[dict]:
        missing = [k for k in CONFIG_KEYS if k not in cfg]
        if missing:
            raise ValueError(f"{self.name}: config is missing {missing}; put every key in config.yaml")
        if cfg["epochs"] < 1:
            raise ValueError(f"{self.name}: epochs must be >= 1, got {cfg['epochs']}")
        self.device = pick_device(cfg["device"])
        ch = cfg["hidden_channels"]
        convs = [self.make_conv(ch, ch) for _ in range(cfg["num_layers"])]
        self.model = GNNLinkModel(num_nodes, convs, ch, cfg["predictor_layers"], cfg["dropout"]).to(self.device)

        ei = train_edge_index(split)  # both directions
        adj = to_torch_csr_tensor(ei, size=(num_nodes, num_nodes)) if cfg["sparse_adjacency"] else ei
        self.adj = adj.to(self.device)
        is_edge = torch.zeros(num_nodes, num_nodes, dtype=torch.bool)
        is_edge[ei[0], ei[1]] = True
        pos = split["train"]["edge"]
        optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg["lr"])

        rows: list[dict] = []
        best_hits, best_epoch, best_state, stale = -1.0, 0, None, 0
        for epoch in range(1, cfg["epochs"] + 1):
            t0 = time.perf_counter()
            loss = self._train_epoch(pos, is_edge, num_nodes, optimizer, cfg, generator)
            hits = self._valid_hits20(split["valid"], cfg["batch_size"])
            rows.append({"epoch": epoch, "loss": loss, "valid_hits20": hits,
                         "seconds": round(time.perf_counter() - t0, 3)})
            if hits > best_hits:
                best_hits, best_epoch, best_state, stale = hits, epoch, copy.deepcopy(self.model.state_dict()), 0
            else:
                stale += 1
                if cfg["patience"] and stale >= cfg["patience"]:
                    break

        self.model.load_state_dict(best_state)
        for row in rows:
            row["selected"] = int(row["epoch"] == best_epoch)  # the epoch whose weights are evaluated
        self._h = self._embed()
        return rows

    def _train_epoch(self, pos: torch.Tensor, is_edge: torch.Tensor, num_nodes: int,
                     optimizer: torch.optim.Optimizer, cfg: dict, generator: torch.Generator) -> float:
        self.model.train()
        total = 0.0
        for idx in torch.randperm(pos.shape[0], generator=generator).split(cfg["batch_size"]):
            pos_pairs = pos[idx].to(self.device)
            neg_pairs = sample_negatives(num_nodes, idx.shape[0], is_edge, generator).to(self.device)
            h = self.model.encode(self.adj)  # full-graph forward every step, as in the OGB example
            pos_logit = self.model.decode(h, pos_pairs)
            neg_logit = self.model.decode(h, neg_pairs)
            # Binary cross-entropy: -log sigmoid(pos) - log(1 - sigmoid(neg)).
            loss = F.softplus(-pos_logit).mean() + F.softplus(neg_logit).mean()
            optimizer.zero_grad()
            loss.backward()
            for part in (self.model.emb, self.model.encoder, self.model.predictor):
                nn.utils.clip_grad_norm_(part.parameters(), cfg["grad_clip"])
            optimizer.step()
            total += loss.item() * idx.shape[0]
        return total / pos.shape[0]

    @torch.no_grad()
    def _embed(self) -> torch.Tensor:
        self.model.eval()
        return self.model.encode(self.adj)

    @torch.no_grad()
    def _decode(self, h: torch.Tensor, pairs: torch.Tensor, batch: int) -> torch.Tensor:
        return torch.cat([self.model.decode(h, chunk.to(self.device)).float().cpu()
                          for chunk in pairs.split(batch)])

    def _valid_hits20(self, valid: dict[str, torch.Tensor], batch: int) -> float:
        h = self._embed()
        return evaluate(self._decode(h, valid["edge"], batch), self._decode(h, valid["edge_neg"], batch))["20"]

    @torch.no_grad()
    def score(self, pairs: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        return self.model.decode(self._h, pairs.to(self.device)).float().cpu()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def state_dict_for_checkpoint(self) -> dict:
        return {"model": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                "node_repr": self._h.detach().cpu()}
