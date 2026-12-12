"""node2vec with 300 stage-1 epochs — a committed counter-example, not a better model.

Identical to `node2vec` in every respect except `embedding_epochs` (300 instead of OGB's 100).
Training stage 1 three times longer makes the embeddings measurably better and the headline
number worse: raw-embedding cosine valid Hits@20 rises 0.1140 -> 0.1831 (+61%), valid Hits@20
rises 0.2898 -> 0.3206, and test Hits@20 falls 0.1889 -> 0.1575. On ogbl-ddi's protein-target
split, valid and test are not samples from the same distribution, so a valid improvement is not
evidence of a better method. That is the point this run exists to document.

The subclass exists only because `name` decides the results directory, so these results sit
beside node2vec's rather than overwriting them — the same reason `deepwalk` is its own class.
`config.yaml` remains the method's configuration; this is a comparison run.

    python -m common.cli --method methods.node_embedding.node2vec_ep300.model:Node2VecEp300Predictor \
        --config methods/node_embedding/node2vec/config_ep300.yaml --scenario official --seeds 0-4
"""
from __future__ import annotations

from methods.node_embedding.node2vec.model import Node2VecPredictor


class Node2VecEp300Predictor(Node2VecPredictor):
    name = "node2vec_ep300"
    family = "node_embedding"
    deep_dive = False  # node2vec is the family's deep dive; this is its counter-example
