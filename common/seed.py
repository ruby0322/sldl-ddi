"""Reproducibility helper: one call seeds every RNG and hands back a private generator."""
import random

import numpy as np
import torch


def set_seed(seed: int) -> torch.Generator:
    """Seed Python, NumPy and PyTorch (CPU and CUDA); return a fresh torch.Generator seeded with `seed`.

    Code in `common/` draws randomness only from the returned generator, never the global RNG,
    so the same seed gives the same split on every machine.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return g
