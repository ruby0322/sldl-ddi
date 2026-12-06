"""GraphSAGE (Hamilton et al., 2017) on ogbl-ddi: the GNN family's deep-dive method.

Each layer updates a drug from its own vector and the mean of its neighbours' vectors:

    h_v' = W_1 h_v + W_2 * mean_{u in N(v)} h_u

The input is a learnable embedding per drug (ddi has no node features), and a pair is scored by an MLP on
h_u * h_v. The training loop, negative sampling and model selection are in methods/gnn/base.py.

    python -m common.cli --method methods.gnn.graphsage.model:GraphSAGEPredictor \
        --config methods/gnn/graphsage/config.yaml --scenario official --seeds 0-4
"""
from __future__ import annotations

from torch import nn
from torch_geometric.nn import SAGEConv

from methods.gnn.base import GNNPredictor


class GraphSAGEPredictor(GNNPredictor):
    name = "graphsage"
    deep_dive = True

    def make_conv(self, in_channels: int, out_channels: int) -> nn.Module:
        return SAGEConv(in_channels, out_channels, aggr="mean")
