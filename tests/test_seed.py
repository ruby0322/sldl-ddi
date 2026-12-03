import torch

from common.seed import set_seed


def test_set_seed_is_deterministic():
    g1 = set_seed(7)
    a_global, a_gen = torch.rand(3), torch.rand(3, generator=g1)
    g2 = set_seed(7)
    b_global, b_gen = torch.rand(3), torch.rand(3, generator=g2)
    assert torch.equal(a_global, b_global)
    assert torch.equal(a_gen, b_gen)
    set_seed(8)
    assert not torch.equal(torch.rand(3), a_global)
