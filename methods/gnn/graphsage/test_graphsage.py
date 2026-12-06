"""GraphSAGE-specific checks. The shared training loop is tested in methods/gnn/test_base.py."""

import torch
from torch_geometric.nn import SAGEConv

from .model import GraphSAGEPredictor


def test_identity():
    assert (GraphSAGEPredictor.name, GraphSAGEPredictor.family, GraphSAGEPredictor.deep_dive) == \
        ("graphsage", "gnn", True)


def test_layer_is_self_plus_mean_of_neighbours():
    # Path 0 - 1 - 2, one-hot inputs, both weights set to the identity:
    # h_v' = h_v + mean of neighbours.
    conv = GraphSAGEPredictor().make_conv(3, 3)
    assert isinstance(conv, SAGEConv) and conv.aggr == "mean"
    with torch.no_grad():
        conv.lin_r.weight.copy_(torch.eye(3))  # W_1, applied to the node itself
        conv.lin_l.weight.copy_(torch.eye(3))  # W_2, applied to the neighbour mean
        conv.lin_l.bias.zero_()
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    out = conv(torch.eye(3), edge_index)
    assert torch.allclose(out, torch.tensor([[1.0, 1.0, 0.0], [0.5, 1.0, 0.5], [0.0, 1.0, 1.0]]))


def test_parameter_count_per_layer():
    conv = GraphSAGEPredictor().make_conv(16, 16)
    assert sum(p.numel() for p in conv.parameters()) == 2 * 16 * 16 + 16  # W_1, W_2 and one bias
