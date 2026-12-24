"""train_ssn_ksdd2.Accumulate: k micro-batches of b give the update of one batch of k*b (no batch norm)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_ssn_ksdd2 as S  # noqa: E402


def loop(model, opt, batches, clip):
    """The shape of its train(): zero_grad, forward, backward, clip, step for every batch."""
    for x, y in batches:
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        clip(model.parameters(), 1)
        opt.step()


def test_accumulation_matches_the_full_batch():
    torch.manual_seed(0)
    X, Y = torch.randn(32, 5), torch.randn(32, 1)
    m1, m2 = torch.nn.Linear(5, 1), torch.nn.Linear(5, 1)
    m2.load_state_dict(m1.state_dict())
    o1 = torch.optim.SGD(m1.parameters(), lr=0.1)
    loop(m1, o1, [(X, Y)] * 3, torch.nn.utils.clip_grad_norm_)
    acc = S.Accumulate(torch.optim.SGD(m2.parameters(), lr=0.1), 4, torch.nn.utils.clip_grad_norm_)
    micro = [(X[i:i + 8], Y[i:i + 8]) for i in range(0, 32, 8)] * 3
    loop(m2, acc, micro, acc.clip)
    assert acc.i == 12
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)


def test_clip_is_applied_once_to_the_mean():
    w = torch.nn.Parameter(torch.zeros(3))
    acc = S.Accumulate(torch.optim.SGD([w], lr=1.0), 2, torch.nn.utils.clip_grad_norm_)
    for g in (torch.tensor([3.0, 0, 0]), torch.tensor([1.0, 0, 0])):
        acc.zero_grad()
        (w * g).sum().backward()
        n = acc.clip([w], 1)
        acc.step()
    assert abs(float(n) - 2.0) < 1e-6                  # norm of the mean gradient (2, 0, 0), then clipped to 1
    assert torch.allclose(w.detach(), torch.tensor([-1.0, 0, 0]), atol=1e-6)
