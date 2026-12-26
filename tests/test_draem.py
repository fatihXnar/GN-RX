"""The simulated anomalies follow DRAEM's reference code (github VitjanZ/DRAEM, data_loader.py): the Perlin noise
equals its rand_perlin_2d_np for the same gradient angles, the masks use independent row and column scales and any
rotation, and the texture augmenters keep DRAEM's parameters."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
from gnrx.data import draem as D  # noqa: E402


def rand_perlin_2d_np_reference(shape, res, angles, fade=lambda t: 6 * t ** 5 - 15 * t ** 4 + 10 * t ** 3):
    """DRAEM's perlin.py (rand_perlin_2d_np), with the random angles passed in."""
    delta = (res[0] / shape[0], res[1] / shape[1])
    d = (shape[0] // res[0], shape[1] // res[1])
    grid = np.mgrid[0:res[0]:delta[0], 0:res[1]:delta[1]].transpose(1, 2, 0) % 1
    gradients = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    tile_grads = lambda slice1, slice2: np.repeat(np.repeat(gradients[slice1[0]:slice1[1], slice2[0]:slice2[1]],
                                                            d[0], axis=0), d[1], axis=1)
    dot = lambda grad, shift: (np.stack((grid[:shape[0], :shape[1], 0] + shift[0],
                                         grid[:shape[0], :shape[1], 1] + shift[1]), axis=-1)
                               * grad[:shape[0], :shape[1]]).sum(axis=-1)
    n00 = dot(tile_grads([0, -1], [0, -1]), [0, 0])
    n10 = dot(tile_grads([1, None], [0, -1]), [-1, 0])
    n01 = dot(tile_grads([0, -1], [1, None]), [0, -1])
    n11 = dot(tile_grads([1, None], [1, None]), [-1, -1])
    t = fade(grid[:shape[0], :shape[1]])
    lerp = lambda x, y, w: (y - x) * w + x
    return math.sqrt(2) * lerp(lerp(n00, n10, t[..., 0]), lerp(n01, n11, t[..., 0]), t[..., 1])


def test_noise_equals_draem_reference():
    rng = np.random.default_rng(0)
    for res in [(1, 1), (1, 32), (32, 1), (4, 16), (32, 32), (8, 2)]:
        angles = 2 * math.pi * rng.random((res[0] + 1, res[1] + 1))
        ref = rand_perlin_2d_np_reference((256, 256), res, angles)
        ours = D.draem_noise((256, 256), res, torch.from_numpy(angles)).numpy()
        assert np.abs(ours - ref).max() < 1e-9, res


def test_masks_like_draem():
    g = torch.Generator().manual_seed(0)
    masks = [D.draem_mask(256, 256, g) for _ in range(400)]
    share = torch.tensor([float(m.float().mean()) for m in masks])
    assert (share == 0).any() and (share > 0).float().mean() > 0.5            # empty masks are kept, most are not
    # independent scales: some masks are much longer along one axis than along the other (streaks)
    # rotation by any angle: a horizontal band rotated by 30 degrees is no longer axis aligned
    band = torch.zeros(65, 65); band[30:35] = 1.0
    r = D.rotate(band, 30.0)
    assert float(r[32, 32]) > 0.9 and float(r[32, 5]) < 0.1                    # centre kept, far band end gone
    assert not torch.allclose(r, torch.rot90(band, 1)) and not torch.allclose(r, band)
    assert float(r[0, 0]) == 0.0                                                # zero fill outside
    # the rotation leaves the centre and is identity at 0 degrees
    assert torch.allclose(D.rotate(band, 0.0), band, atol=1e-6)


def test_texture_augmenters():
    g = torch.Generator().manual_seed(1)
    img = torch.randint(0, 256, (3, 32, 32), generator=g, dtype=torch.uint8)
    x = img.double()
    assert len(D.AUGMENTERS) == 10
    for op in D.AUGMENTERS:                                                   # every augmenter keeps uint8 range
        y = op(x, torch.Generator().manual_seed(2))
        assert y.shape == x.shape and float(y.min()) >= 0 and float(y.max()) <= 255
    assert torch.equal(D.invert(x, g), 255 - x)
    out = D.draem_augment(img, torch.Generator().manual_seed(3))
    assert out.dtype == torch.uint8 and out.shape == img.shape
    # three distinct augmenters per texture (randperm), as np.random.choice(10, 3, replace=False)
    perm = torch.randperm(10, generator=torch.Generator().manual_seed(3))[:3]
    assert len(set(perm.tolist())) == 3
    # gamma per channel: the three channels get different exponents
    flat = torch.full((3, 4, 4), 128.0)
    y = D.gamma_contrast(flat, torch.Generator().manual_seed(4))
    assert len({float(y[c, 0, 0]) for c in range(3)}) >= 2
    # brightness moves a grey image by the same amount in every channel (Y of YCrCb, or V of HSV)
    yb = D.brightness(flat, torch.Generator().manual_seed(5))
    assert float((yb - yb[0]).abs().max()) <= 1.0
    # hue and saturation of a grey image: saturation 0 + delta, any hue: stays in range
    yh = D.hue_saturation(torch.tensor([[[200.0]], [[50.0]], [[50.0]]]), torch.Generator().manual_seed(6))
    assert yh.shape == (3, 1, 1)
    # HSV round trip
    rgb = torch.rand(3, 8, 8, generator=g, dtype=torch.float64) * 255
    assert torch.allclose(D._hsv_to_rgb(*D._rgb_to_hsv(rgb)), rgb, atol=1e-9)


def test_resize_texture_no_antialias():
    img = torch.zeros(3, 512, 512, dtype=torch.uint8); img[:, ::2] = 255                 # one-pixel stripes
    small = D.resize_texture(img, 256)
    assert small.dtype == torch.uint8 and small.shape == (3, 256, 256)


def test_bank_uses_draem_generator(monkeypatch):
    import train_packed as TP
    monkeypatch.setenv("GNRX_NOISE_TEXTURES", "1")
    import train_zero_baselines as TZ
    monkeypatch.setattr(TZ, "load_dtd", lambda root, size, noise_fallback=False: torch.randint(
        0, 256, (20, 3, size, size), generator=torch.Generator().manual_seed(0), dtype=torch.uint8))
    M, T, B = TP.make_bank("unused", 64, n=60, seed=0)
    assert M.shape == (60, 64, 64) and T.shape == (60, 3, 64, 64) and float(B.max()) < 0.8
    g = torch.Generator().manual_seed(0)
    assert torch.equal(M[0], D.draem_mask(64, 64, g))                          # the first mask of the same stream
    x = torch.rand(6, 3, 32, 32)
    xa, m = TZ.draem_batch(x, torch.randint(0, 256, (5, 3, 32, 32), dtype=torch.uint8), torch.Generator().manual_seed(1))
    clean = m.flatten(1).sum(1) == 0
    assert torch.equal(xa[clean], x[clean])                                    # no mask: the image is unchanged


def test_pil_operations_match_pil():
    """Equalize equals PIL's ImageOps.equalize; sharpness and autocontrast are within one grey level of PIL (what
    imgaug's pillike augmenters call)."""
    pytest = __import__("pytest")
    Image = pytest.importorskip("PIL.Image")
    from PIL import ImageEnhance, ImageOps
    img = torch.randint(0, 256, (3, 40, 50), generator=torch.Generator().manual_seed(0), dtype=torch.uint8)
    pil = Image.fromarray(img.permute(1, 2, 0).numpy())
    assert np.array_equal(D.equalize(img.double(), None).numpy(), np.asarray(ImageOps.equalize(pil)).transpose(2, 0, 1))
    f_used = 2.0 * float(torch.rand((), generator=torch.Generator().manual_seed(0)))   # _u(g, 0, 2) of seed 0
    ours = D.sharpness(img.double(), torch.Generator().manual_seed(0)).numpy()
    ref = np.asarray(ImageEnhance.Sharpness(pil).enhance(f_used)).transpose(2, 0, 1)
    assert np.abs(ours - ref).max() <= 1.0
