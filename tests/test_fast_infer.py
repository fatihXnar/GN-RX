"""The GroupNorm of _run_block (inference on the GPU, large groups: one parallel reduction instead of PyTorch's
GroupNorm kernel) gives the values of nn.GroupNorm up to rounding (2026-11-19)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_gnrx_base as TC  # noqa: E402


def _block(dev):
    blk = TC._double_conv(3, 8).to(dev).eval()
    with torch.no_grad():
        for p in blk.parameters():
            p.add_(torch.randn_like(p) * 0.2)
    return blk


def test_run_block_is_the_block_on_a_cpu_and_with_gradients():
    blk = _block("cpu")
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(TC._run_block(blk, x), blk(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_group_norm_of_run_block_on_the_gpu():
    blk = _block("cuda")
    x = torch.randn(1, 3, 768, 768, device="cuda")
    # without cuDNN: its convolutions round by up to 5e-3 (RTX 5090, against float64), the block and the shortcut alike
    with torch.no_grad(), torch.backends.cudnn.flags(enabled=False):
        assert float((TC._run_block(blk, x) - blk(x)).abs().max()) < 1e-4
    with torch.enable_grad():                          # training: the block itself
        assert torch.equal(TC._run_block(blk, x), blk(x))


@pytest.mark.parametrize("hin,win,hout,wout", [(62, 168, 248, 672), (16, 42, 248, 672), (31, 84, 248, 672),
                                               (8, 8, 64, 64), (5, 7, 9, 13), (20, 30, 7, 11)])
def test_resize_matrices_equal_bilinear_interpolation(hin, win, hout, wout):
    """The matrix form of resize (deterministic GPU training) gives F.interpolate(bilinear, align_corners=False):
    the same values and the same gradients up to rounding, for the sizes of KolektorSDD2 and of the pyramid."""
    import torch.nn.functional as F
    x = torch.randn(2, 3, hin, win, dtype=torch.float64, requires_grad=True)
    ref = F.interpolate(x, size=(hout, wout), mode="bilinear", align_corners=False)
    Ah = TC._resize_matrix(hin, hout, x.device, x.dtype)
    Aw = TC._resize_matrix(win, wout, x.device, x.dtype)
    new = torch.matmul(torch.matmul(Ah, x), Aw.t())
    assert float((new - ref).abs().max()) < 1e-12
    g = torch.randn_like(ref)
    g1, = torch.autograd.grad(ref, x, g)
    g2, = torch.autograd.grad(new, x, g)
    assert float((g1 - g2).abs().max()) < 1e-10


def test_resize_is_interpolate_without_deterministic_gpu_training():
    import torch.nn.functional as F
    x = torch.randn(1, 4, 31, 84)
    assert torch.equal(TC.resize(x, (248, 672)), F.interpolate(x, size=(248, 672), mode="bilinear", align_corners=False))
