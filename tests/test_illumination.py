import torch

from cnrx.data.illumination import (IlluminationConfig, fractal_perlin_2d, illuminate, illumination_field,
                                    perlin_2d)


def test_range_and_determinism():
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    p1, p2 = perlin_2d((64, 64), 32, g1), perlin_2d((64, 64), 32, g2)
    assert torch.equal(p1, p2)
    assert p1.abs().max() <= 1.0 and p1.std() > 0.05


def test_zero_at_lattice_points():
    """Perlin noise is zero at every lattice point (offset 0)."""
    p = perlin_2d((65, 65), 16, torch.Generator().manual_seed(0), offset=(0.0, 0.0))
    assert p[::16, ::16].abs().max() < 1e-6


def test_smoothness_grows_with_cell():
    """Mean neighbor difference falls as the cell grows (smoother light)."""
    def rough(cell):
        p = perlin_2d((256, 256), cell, torch.Generator().manual_seed(1))
        return (p.diff(dim=0).abs().mean() + p.diff(dim=1).abs().mean()).item()
    assert rough(256) < rough(64) < rough(16)


def test_octaves_bounded():
    p = fractal_perlin_2d((128, 128), 128, octaves=2, generator=torch.Generator().manual_seed(2))
    assert p.abs().max() <= 1.0


def test_illuminate_is_gain_on_all_channels():
    x = torch.rand(3, 64, 64) + 0.1
    field, a = illumination_field((64, 64), IlluminationConfig(gain=(0.2, 0.2)), torch.Generator().manual_seed(4))
    assert abs(a - 0.2) < 1e-9
    y = illuminate(x, field, a)
    ratio = y / x
    assert torch.allclose(ratio[0], ratio[1]) and torch.allclose(ratio[0], ratio[2])
    assert torch.allclose(ratio[0], 1 + 0.2 * field)
    assert y.min() >= 0
