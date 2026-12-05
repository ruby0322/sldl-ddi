
# Power-law Common Neighbors

## Overview

Power-law Common Neighbors is a degree-weighted extension of
the Common Neighbors heuristic for link prediction.

## Formula

S_beta(u, v) =
    sum_{z in N(u) intersection N(v)} d(z)^(-beta)

Matrix form:

S = A D^(-beta) A

where:
- A is the binary training adjacency matrix.
- d(z) is the training degree of common neighbor z.
- beta controls the degree penalty.

## Relationship to Other Methods

- beta = 0: Common Neighbors
- beta = 1: Resource Allocation
- beta = 0.2: Power-law CN used in this project

Adamic-Adar is a separate logarithmic weighting method.

## Configuration

The selected beta is fixed at 0.2.

It was selected using the official validation set.
The same value is used across official, edges0.5 and random
scenarios. No scenario-specific tuning is performed.

## Implementation

- Family: link_prediction
- Deep dive: False
- Trainable parameters: 0
- Input graph: training edges only
- Evaluation: shared OGB Hits@K evaluator

## Run

python -m common.cli --method \
    scratch_link_prediction.methods.link_prediction.power_law_cn.model:PowerLawCNPredictor \
    --config scratch_link_prediction/methods/link_prediction/power_law_cn/config.yaml \
    --scenario official --seeds 0-4

## Tests

python -m pytest \
    scratch_link_prediction/methods/link_prediction/power_law_cn -v
