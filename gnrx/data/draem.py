"""Simulated anomalies exactly as DRAEM (Zavrtanik, Kristan and Skocaj, ICCV 2021; github VitjanZ/DRAEM,
data_loader.py), in torch, so that GN-RX (--sa, scripts/train_packed.make_bank) and the DRAEM baseline
(scripts/train_zero_baselines.draem_batch) share one generator that follows the reference code (2026-11-16; before,
both used isotropic Perlin noise, rotations by multiples of 90 degrees and other texture augmentations).

Mask (DRAEMTrainDataset.augment_image):
  perlin_scalex, perlin_scaley = 2 ** randint(0, 6) each (1 ... 32 periods along rows and along columns,
  independently); rand_perlin_2d_np (lattice at 0, gradients (cos a, sin a) with a ~ U(0, 2 pi), quintic fade,
  times sqrt 2); rotated by U(-90, 90) degrees (imgaug Affine: bilinear, zero fill, about the centre); mask =
  noise > 0.5. A mask can be empty: the image then stays as it is (DRAEM labels it normal).
Texture: a DTD image resized to the image size (cv2.resize: bilinear, no antialiasing), then three distinct
augmenters of DRAEM's list of ten (imgaug semantics, the parameters of the reference code):
  GammaContrast((0.5, 2.0), per_channel=True)       MultiplyAndAddToBrightness(mul=(0.8, 1.2), add=(-30, 30))
  pillike.EnhanceSharpness() (factor 0 ... 2)        AddToHueAndSaturation((-50, 50), per_channel=True)
  Solarize(0.5, threshold=(32, 128))                 Posterize() (1 ... 8 bits)
  Invert()                                           pillike.Autocontrast() (cutoff 0 ... 20 %)
  pillike.Equalize()                                 Affine(rotate=(-45, 45))
  DRAEM reads its images with cv2 (BGR) and hands them to imgaug, whose colour augmenters assume RGB; the colour
  operations here run on the channel-reversed texture to do the same.
Blend: x (1 - m) + (1 - beta) tex m + beta x m, beta ~ U(0, 0.8) (unchanged).
Remaining differences, of rounding only: imgaug works in uint8 with its own rounding at each step and OpenCV's
colour conversions; here the colour steps run in float and are rounded to uint8 once per augmenter.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

SQRT2 = math.sqrt(2.0)


def _fade(t: torch.Tensor) -> torch.Tensor:
    return 6 * t ** 5 - 15 * t ** 4 + 10 * t ** 3


def draem_noise(shape: tuple[int, int], res: tuple[int, int], angles: torch.Tensor) -> torch.Tensor:
    """DRAEM's rand_perlin_2d_np for given gradient angles (res[0] + 1, res[1] + 1): (H, W) float64. res[0] periods
    along the rows, res[1] along the columns; the lattice starts at 0. Equal to the reference for shapes divisible
    by res (tests/test_draem.py); the same formula at continuous positions otherwise."""
    H, W = shape
    gy = torch.arange(H, dtype=torch.float64) * res[0] / H                # lattice coordinates of the pixels
    gx = torch.arange(W, dtype=torch.float64) * res[1] / W
    iy, ix = gy.floor().long(), gx.floor().long()
    fy, fx = (gy - iy)[:, None].expand(H, W), (gx - ix)[None, :].expand(H, W)
    grad = torch.stack([angles.cos(), angles.sin()], -1).to(torch.float64)   # (res0 + 1, res1 + 1, 2)

    def n(dy, dx):                                   # dot product with the gradient of corner (iy + dy, ix + dx)
        g = grad[(iy + dy)[:, None], (ix + dx)[None, :]]
        return g[..., 0] * (fy - dy) + g[..., 1] * (fx - dx)
    t0, t1 = _fade(fy), _fade(fx)
    n00, n10, n01, n11 = n(0, 0), n(1, 0), n(0, 1), n(1, 1)
    lerp = lambda a, b, w: (b - a) * w + a
    return SQRT2 * lerp(lerp(n00, n10, t0), lerp(n01, n11, t0), t1)


def rotate(img: torch.Tensor, degrees: float, fill: float = 0.0) -> torch.Tensor:
    """Rotation about the image centre by `degrees` (counter-clockwise, as imgaug's Affine rotate for positive
    angles on screen), bilinear, constant fill. img (C, H, W) or (H, W) float."""
    two = img.dim() == 2
    x = img[None, None] if two else img[None]
    H, W = x.shape[-2:]
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    theta = torch.tensor([[c, -s * H / W, 0.0], [s * W / H, c, 0.0]], dtype=x.dtype)[None]
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    out = F.grid_sample(x - fill, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + fill
    return out[0, 0] if two else out[0]


def draem_mask(H: int, W: int, g: torch.Generator) -> torch.Tensor:
    """One DRAEM anomaly mask (H, W) bool (can be empty)."""
    rx = 2 ** int(torch.randint(0, 6, (), generator=g))
    ry = 2 ** int(torch.randint(0, 6, (), generator=g))
    angles = 2 * math.pi * torch.rand(rx + 1, ry + 1, generator=g, dtype=torch.float64)
    noise = draem_noise((H, W), (rx, ry), angles)
    noise = rotate(noise, -90.0 + 180.0 * float(torch.rand((), generator=g)))
    return noise > 0.5


# ------------------------------------------------------------------------------------------- texture augmenters
def _u(g, lo, hi):
    return lo + (hi - lo) * float(torch.rand((), generator=g))


def _to8(x: torch.Tensor) -> torch.Tensor:
    return x.round().clamp(0, 255)


def _rgb_to_hsv(x):
    """(3, H, W) in [0, 255] -> H in degrees [0, 360), S and V in [0, 255]."""
    r, gg, b = x
    mx, mn = x.max(0).values, x.min(0).values
    d = mx - mn
    h = torch.zeros_like(mx)
    nz = d > 0
    rc = torch.where(nz, (mx - r) / d.clamp(min=1e-12), torch.zeros_like(r))
    gc = torch.where(nz, (mx - gg) / d.clamp(min=1e-12), torch.zeros_like(r))
    bc = torch.where(nz, (mx - b) / d.clamp(min=1e-12), torch.zeros_like(r))
    h = torch.where(mx == r, bc - gc, torch.where(mx == gg, 2.0 + rc - bc, 4.0 + gc - rc))
    h = torch.where(nz, (h / 6.0) % 1.0, torch.zeros_like(h)) * 360.0
    s = torch.where(mx > 0, d / mx.clamp(min=1e-12), torch.zeros_like(mx)) * 255.0
    return h, s, mx


def _hsv_to_rgb(h, s, v):
    s = s / 255.0
    hh = (h % 360.0) / 60.0
    i = hh.floor()
    f = hh - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    i = i.long() % 6
    r = torch.stack([v, q, p, p, t, v])
    gch = torch.stack([t, v, v, q, p, p])
    b = torch.stack([p, p, t, v, v, q])
    idx = i[None]
    return torch.cat([r.gather(0, idx), gch.gather(0, idx), b.gather(0, idx)])


def gamma_contrast(x, g):                            # GammaContrast((0.5, 2.0), per_channel=True)
    gam = torch.tensor([_u(g, 0.5, 2.0) for _ in range(x.shape[0])], dtype=x.dtype).view(-1, 1, 1)
    return _to8(255.0 * (x / 255.0) ** gam)


def brightness(x, g):                                # MultiplyAndAddToBrightness(mul=(0.8, 1.2), add=(-30, 30))
    mul, add = _u(g, 0.8, 1.2), _u(g, -30.0, 30.0)  # brightness channel of YCrCb or HSV (chosen at random),
    ycrcb = bool(torch.rand((), generator=g) < 0.5)  # multiply and add in random order
    mul_first = bool(torch.rand((), generator=g) < 0.5)
    f = (lambda c: (c * mul + add)) if mul_first else (lambda c: (c + add) * mul)
    if ycrcb:                                        # Y with Cr and Cb fixed: every channel moves by the Y change
        y = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
        return _to8(x + (_to8(f(y)) - y)[None])
    h, s, v = _rgb_to_hsv(x)
    return _to8(_hsv_to_rgb(h, s, _to8(f(v))))


def sharpness(x, g):                                 # pillike.EnhanceSharpness(): factor 0 ... 2
    """PIL ImageEnhance.Sharpness: blend of the image and its SMOOTH filter ([[1, 1, 1], [1, 5, 1], [1, 1, 1]] / 13,
    border pixels unchanged), out = smooth + factor (image - smooth)."""
    f = _u(g, 0.0, 2.0)
    k = torch.ones(3, 3, dtype=x.dtype); k[1, 1] = 5.0
    k = (k / 13.0).view(1, 1, 3, 3).expand(x.shape[0], 1, 3, 3)
    sm = x.clone()
    sm[:, 1:-1, 1:-1] = _to8(F.conv2d(x[None], k, groups=x.shape[0])[0])
    return _to8(sm + f * (x - sm))


def hue_saturation(x, g):                            # AddToHueAndSaturation((-50, 50), per_channel=True)
    dh, ds = _u(g, -50.0, 50.0), _u(g, -50.0, 50.0)  # hue: value / 255 x 360 degrees; saturation: + value
    h, s, v = _rgb_to_hsv(x)
    return _to8(_hsv_to_rgb(h + dh / 255.0 * 360.0, (s + ds).clamp(0, 255), v))


def solarize(x, g):                                  # Solarize(0.5, threshold=(32, 128)): p = 0.5 per image
    thr = _u(g, 32.0, 128.0)
    if float(torch.rand((), generator=g)) >= 0.5:
        return x
    return torch.where(x >= thr, 255.0 - x, x)


def posterize(x, g):                                 # Posterize(): keep 1 ... 8 most significant bits
    bits = int(torch.randint(1, 9, (), generator=g))
    q = 2 ** (8 - bits)
    return (x / q).floor() * q


def invert(x, g):                                    # Invert()
    return 255.0 - x


def autocontrast(x, g):                              # pillike.Autocontrast(): cutoff 0 ... 20 % per end
    cut = int(torch.randint(0, 21, (), generator=g)) / 100.0
    out = []
    for c in x:                                      # PIL: per channel, cut the darkest and lightest share
        v = c.flatten().sort().values
        n = v.numel()
        lo = v[min(n - 1, int(math.floor(cut * n)))]
        hi = v[max(0, n - 1 - int(math.floor(cut * n)))]
        if hi <= lo:
            out.append(c)
            continue
        out.append(_to8((c - lo) * 255.0 / (hi - lo)))
    return torch.stack(out)


def equalize(x, g):                                  # pillike.Equalize()
    """PIL ImageOps.equalize per channel: lut[i] = (step // 2 + cumulative count below i) // step, step = (pixels -
    count of the largest value present) // 255; identity when step is 0."""
    out = []
    for c in x:
        v = c.round().clamp(0, 255).long()
        h = torch.bincount(v.flatten(), minlength=256)
        nz = h.nonzero()[:, 0]
        step = (int(h.sum()) - int(h[nz[-1]])) // 255
        if step == 0:
            out.append(c)
            continue
        cum = torch.cat([torch.zeros(1, dtype=torch.long), h.cumsum(0)[:-1]])
        lut = ((step // 2 + cum) // step).clamp(max=255)
        out.append(lut[v].to(x.dtype))
    return torch.stack(out)


def rotate45(x, g):                                  # Affine(rotate=(-45, 45)): bilinear, zero fill
    return _to8(rotate(x, _u(g, -45.0, 45.0)))


AUGMENTERS = (gamma_contrast, brightness, sharpness, hue_saturation, solarize, posterize, invert, autocontrast,
              equalize, rotate45)
COLOR = {brightness, hue_saturation}                # the operations that depend on the channel order


def draem_augment(img: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Three distinct augmenters of DRAEM's list, in a random order, uint8 (3, H, W) -> uint8. The colour
    operations see the channel-reversed image (DRAEM hands cv2's BGR images to imgaug)."""
    x = img.to(torch.float64)
    for k in torch.randperm(len(AUGMENTERS), generator=g)[:3].tolist():
        op = AUGMENTERS[k]
        x = op(x.flip(0), g).flip(0) if op in COLOR else op(x, g)
    return x.round().clamp(0, 255).to(torch.uint8)


def resize_texture(img: torch.Tensor, size: int) -> torch.Tensor:
    """cv2.resize(img, (size, size)) with its default bilinear interpolation (no antialiasing), uint8."""
    x = F.interpolate(img[None].to(torch.float32), size=(size, size), mode="bilinear", align_corners=False,
                      antialias=False)[0]
    return x.round().clamp(0, 255).to(torch.uint8)
