"""GCN-specific checks. The shared training loop is tested in methods/gnn/test_base.py."""
import math

import torch
from torch_geometric.nn import GCNConv

from .model import GCNPredictor


def test_identity():
    assert (GCNPredictor.name, GCNPredictor.family, GCNPredictor.deep_dive) == ("gcn", "gnn", False)


def test_layer_is_symmetric_normalised_sum_with_self_loop():
    # Path 0 - 1 - 2, one-hot inputs, W = identity. Degrees counting the self-loop: d = [2, 3, 2].
    # h_v' = sum over u in N(v) + {v} of h_u / sqrt(d_u * d_v).
    conv = GCNPredictor().make_conv(3, 3)
    assert isinstance(conv, GCNConv) and conv.add_self_loops and conv.normalize and conv.cached
    with torch.no_grad():
        conv.lin.weight.copy_(torch.eye(3))
        conv.bias.zero_()
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    out = conv(torch.eye(3), edge_index)
    a, b = 1 / 2, 1 / math.sqrt(6)
    expected = torch.tensor([[a, b, 0.0], [b, 1 / 3, b], [0.0, b, a]])
    assert torch.allclose(out, expected, atol=1e-6)


def test_parameter_count_per_layer():
    conv = GCNPredictor().make_conv(16, 16)
    assert sum(p.numel() for p in conv.parameters()) == 16 * 16 + 16  # one shared W and a bias
