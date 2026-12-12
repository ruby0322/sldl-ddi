"""Teaching examples from the original demo notebook."""
from math import sqrt


def teaching_examples():
    return dict(
        metric=dict(kind="toy", k=20, negative=[i / 30 for i in range(30)],
                    positive=[.90, .50, .34, 10 / 30, .10]),
        walk=dict(kind="toy", options=[0, 1, 3], deepwalk=[1 / 3] * 3,
                  node2vec=[4 / 9, 4 / 9, 1 / 9]),
        aggregation=dict(kind="toy", graphsage=[.5, 1, .5],
                         gcn=[1 / sqrt(6), 1 / 3, 1 / sqrt(6)]),
        weights=dict(kind="toy", degrees=[2, 3, 6], beta=.2, alpha=1e-6),
    )
