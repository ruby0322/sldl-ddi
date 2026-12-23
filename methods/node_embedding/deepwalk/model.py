"""DeepWalk — node2vec with p = q = 1, kept apart only so its results get their own folder.

DeepWalk (Perozzi et al., KDD 2014) is the special case of node2vec (Grover & Leskovec, KDD 2016)
in which the walk applies neither the return bias p nor the in-out bias q, so the same class runs
both; `config_deepwalk.yaml` sets p = q = 1. The subclass exists because `name` decides the results
directory, and we want the two runs side by side rather than overwriting each other.

    python -m common.cli --method methods.node_embedding.deepwalk.model:DeepWalkPredictor \
        --config methods/node_embedding/node2vec/config_deepwalk.yaml --scenario official --seeds 0-4
"""
from __future__ import annotations

from methods.node_embedding.node2vec.model import Node2VecPredictor


class DeepWalkPredictor(Node2VecPredictor):
    name = "deepwalk"
    family = "node_embedding"
    deep_dive = False  # node2vec is the family's deep dive; this is the cheap related method
