"""GCN (Kipf & Welling, 2017) on ogbl-ddi: the GNN family's comparison method.

Each layer mixes a drug with its neighbours using one shared weight and symmetric degree normalisation:

    h_v' = W * sum_{u in N(v) + {v}} h_u / sqrt(d_u * d_v)      (d = degree + 1, counting the self-loop)

Everything else (input embeddings, pair MLP on h_u * h_v, training, model selection) is the same as GraphSAGE
(methods/gnn/base.py), so the two methods differ only in how a layer combines a node with its neighbours.

    python -m common.cli --method methods.gnn.gcn.model:GCNPredictor \
        --config methods/gnn/gcn/config.yaml --scenario official --seeds 0-4
"""
from __future__ import annotations

from torch import nn
from torch_geometric.nn import GCNConv

from methods.gnn.base import GNNPredictor


class GCNPredictor(GNNPredictor):
    name = "gcn"
    deep_dive = False

    def make_conv(self, in_channels: int, out_channels: int) -> nn.Module:
        # cached: the training graph never changes during fit, so the normalised adjacency is computed once.
        return GCNConv(in_channels, out_channels, cached=True)
