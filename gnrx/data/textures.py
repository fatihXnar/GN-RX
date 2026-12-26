"""Mixed 64 x 64 crops of the 768 x 768 texture sources in Data/Synthetic (12 materials).

Every crop follows the same chain, in this order:
  1. geometry      one resampling of the source: window of 64 to 128 px (zoom 1 to 2), small stretch per
                   axis, any rotation, and a smooth Perlin warp of 1 to 3 px. Antialiased when it shrinks.
  2. anomalies     0 (30% of crops) or 1 to 3 per crop, small or medium (80 to 330 px each, at most 10% of
                   the crop in total), soft edges, opacity beta in [0.9, 1]. Kinds:
                     1 foreign  texture of another material of the same split, its mean moved part of the way to the crop's
                     2 size     the same source at another place with 4 to 6 times coarser grain, matched the same way
                     3 color    an additive color or brightness shift (target embedding)
                     4 line     a thin curve beyond the crop's normal range (bright on dark, dark on bright)
                     5 smooth   the texture is blurred inside the mask (worn or polished area)
                   Shapes: ellipse, Perlin blob, spot cluster, or curve.
  3. illumination  Perlin gain x * (1 + a p) (gnrx.data.illumination).
  4. noise         white Gaussian noise per channel and pixel, sigma = r * std(crop), r in [0.02, 0.04].

Masks: a position is anomalous where the soft weight of an anomaly is at least 0.25. Weights below 0.1 are
set to zero, so a position outside the mask changes by at most a quarter of the anomaly's full effect. The kind map holds the
kind code (0 = background). All random draws use CPU generators seeded per crop, so a set is reproducible
on CPU and GPU (up to floating-point rounding of the resampling).

Splits follow the stored folders (Train, Validation, Test). Training crops use random windows. Validation
and test crops are centered on cells of the 12 x 12 grid of each source, drawn without replacement.
Foreign textures come only from other materials of the same split.

Every sampling window lies inside its source (mixed_v2). Earlier sets (mixed_v1) mirrored the source at its
border, which created V, chevron and diamond seams in about 30% of the crops. Now the geometry is drawn first.
Its reach (the largest distance from the center that the resampling reads, for any rotation) then fixes the
interior where the center may lie, and the nominal center is mapped linearly into that interior. All values
are clipped to [0, 1] at every step, like an 8-bit sensor.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .illumination import IlluminationConfig, illuminate, illumination_field, perlin_2d

MATERIALS = ("Asphalt", "Concrete", "Fabric", "Farmland", "Ice", "Leather", "Metal", "Sand", "Soil", "Stone",
             "Water", "Wood")
GROUPS = {"Natural and agricultural": ("Water", "Sand", "Ice", "Soil", "Stone", "Wood", "Farmland"),
          "Infrastructure and construction": ("Asphalt", "Concrete"),
          "Industrial and manufactured": ("Metal",),
          "Clothing and upholstery": ("Fabric", "Leather")}
SPLITS = ("Train", "Validation", "Test")
LABEL_THRESHOLD = 0.25
WEIGHT_FLOOR = 0.1
KINDS = ("background", "foreign", "size", "color", "line", "smooth")


@dataclass
class GeometryConfig:
    zoom: tuple[float, float] = (1.0, 2.0)          # source window / 64 (1 = plain crop, 2 = 128 px window)
    stretch: tuple[float, float] = (0.85, 1.2)      # extra scale per axis
    rotate: bool = True                             # uniform angle in [0, 2 pi)
    warp_px: tuple[float, float] = (1.0, 3.0)       # Perlin displacement amplitude, output pixels
    warp_cell: tuple[float, float] = (32.0, 64.0)   # Perlin cell of the warp, output pixels


@dataclass
class AnomalyConfig:
    empty_fraction: float = 0.3
    count: tuple[int, int] = (1, 3)
    area: tuple[float, float] = (80.0, 330.0)       # target area per anomaly (log-uniform), positions (2 to 8% of a crop)
    min_area: int = 60                              # smaller labeled areas are redrawn
    max_total_fraction: float = 0.10                # cap on the anomalous share of a crop
    opacity: tuple[float, float] = (0.9, 1.0)       # beta (DRAEM: 0.2 to 1, MemSeg: 0.15 to 1; raised so a U-Net with full labels reaches 0.95)
    texture_opacity: tuple[float, float] = (1.0, 1.0)   # foreign and size anomalies (a weak blend of two textures is invisible)
    std_match: float = 0.0                          # foreign and size patches: 0 keeps the patch std, 1 copies the crop std
    foreign_mean_match: tuple[float, float] = (0.0, 0.3)   # 0 keeps the foreign mean (a stain), 1 copies the crop mean
    kinds: tuple[str, ...] = ("foreign", "size", "color", "line", "smooth")
    color_shift: tuple[float, float] = (4.0, 6.0)   # in crop std
    line_width: tuple[float, float] = (3.0, 5.0)
    line_length: tuple[float, float] = (10.0, 40.0)
    line_depth: tuple[float, float] = (0.8, 1.0)    # blend toward the line value
    line_offset: tuple[float, float] = (4.0, 6.0)   # line value = median +- offset * std of the crop, per channel
    line_far_side: float = 0.8                      # probability of the side with more room (bright on dark crops)
    smooth_sigma: tuple[float, float] = (5.0, 10.0)
    size_factor: tuple[float, float] = (4.0, 6.0)   # zoom ratio of a size anomaly
    size_coarser: float = 1.0                       # probability of coarser grain (zoom in); otherwise finer
    feather: float = 0.5                            # Gaussian sigma of the soft edge, positions


@dataclass
class NoiseConfig:
    relative_sigma: tuple[float, float] = (0.02, 0.04)


@dataclass
class MixedConfig:
    crop: int = 64
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    illumination: IlluminationConfig = field(default_factory=IlluminationConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)


# ------------------------------------------------------------------ helpers
def stable_seed(*parts) -> int:
    """Seed from strings and integers, the same on every machine and Python run."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def _u(gen: torch.Generator, lo: float, hi: float) -> float:
    return lo + (hi - lo) * float(torch.rand((), generator=gen))


def _log_u(gen: torch.Generator, lo: float, hi: float) -> float:
    return math.exp(_u(gen, math.log(lo), math.log(hi)))


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (..., H, W) with reflect padding."""
    if sigma <= 0:
        return x
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    shape = x.shape
    y = x.reshape(-1, 1, *shape[-2:])
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return y.reshape(shape)


def load_source(path: str | Path) -> torch.Tensor:
    """(3, H, W) float32 in [0, 1]."""
    from PIL import Image
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def list_sources(root: str | Path, material: str, split: str) -> list[Path]:
    return sorted((Path(root) / split / material).glob("*.png"))


# ------------------------------------------------------------------ geometry
class OutsideSource(ValueError):
    """A sampling window would leave the source image."""


class Source:
    """A 768 x 768 source kept as uint8. A window must lie inside the image (no mirroring at the borders)."""

    def __init__(self, x: torch.Tensor, device="cpu"):
        self.h, self.w = x.shape[1:]
        self.x = (x.clamp(0, 1) * 255).round().to(torch.uint8).to(device)

    def window(self, y0: int, x0: int, size: int) -> torch.Tensor:
        if y0 < 0 or x0 < 0 or y0 + size > self.h or x0 + size > self.w:
            raise OutsideSource(f"window ({y0}, {x0}, {size}) leaves the {self.h} x {self.w} source")
        return self.x[:, y0:y0 + size, x0:x0 + size].float() / 255.0


def _blur_sigma(zoom: float, stretch: tuple[float, float]) -> float:
    k = zoom * max(stretch)
    return 0.5 * math.sqrt(k * k - 1) if k > 1 else 0.0


def window_reach(out: int, zoom: float, stretch: tuple[float, float] = (1.0, 1.0),
                 warp: torch.Tensor | None = None) -> int:
    """Largest distance (source pixels, per axis) from the center that sample_window reads, for any angle.

    The output offsets (plus the warp) are scaled by at most zoom * max(stretch) and then rotated, so their
    norm bounds both coordinates for every angle. The margin covers the Gaussian prefilter (3 sigma), the
    rounding of the center, and the 4 x 4 support of bicubic interpolation.
    """
    c = torch.arange(out, dtype=torch.float32) - (out - 1) / 2
    oy, ox = torch.meshgrid(c, c, indexing="ij")
    if warp is not None:
        oy, ox = oy + warp[0].cpu(), ox + warp[1].cpu()
    r = float((oy ** 2 + ox ** 2).sqrt().max()) * zoom * max(stretch)
    return int(math.ceil(r)) + int(math.ceil(3 * _blur_sigma(zoom, stretch))) + 4


def fit_center(center: tuple[float, float], reach: int, h: int, w: int) -> tuple[float, float]:
    """Map a nominal center in [0, h-1] x [0, w-1] linearly into the interior [reach, h-1-reach] x ...

    A uniform nominal center stays uniform, and a regular grid of nominal centers stays a regular grid.
    """
    if 2 * reach >= min(h, w) - 1:
        raise OutsideSource(f"reach {reach} does not fit into a {h} x {w} source")
    cy = reach + min(max(center[0], 0.0), h - 1) / (h - 1) * (h - 1 - 2 * reach)
    cx = reach + min(max(center[1], 0.0), w - 1) / (w - 1) * (w - 1 - 2 * reach)
    return cy, cx


def random_center(gen: torch.Generator, src: "Source", reach: int) -> tuple[float, float]:
    return fit_center((_u(gen, 0, src.h - 1), _u(gen, 0, src.w - 1)), reach, src.h, src.w)



def sample_window(src: Source, center: tuple[float, float], out: int, zoom: float,
                  stretch: tuple[float, float] = (1.0, 1.0), angle: float = 0.0,
                  warp: torch.Tensor | None = None) -> torch.Tensor:
    """One resampling of the source: (3, out, out).

    Output pixel offset c (from the crop center, in output pixels, plus the warp) maps to the source point
    center + R(angle) diag(zoom * stretch) c. Pixel i has its center at coordinate i. Bicubic interpolation,
    with a Gaussian prefilter when the map shrinks (scale > 1), so fine grain does not alias.
    The read window has the reach of window_reach and must lie inside the source (OutsideSource otherwise),
    so the caller places the center with fit_center or random_center.
    """
    dev = src.x.device
    sy, sx = zoom * stretch[0], zoom * stretch[1]
    c = torch.arange(out, dtype=torch.float32, device=dev) - (out - 1) / 2
    oy, ox = torch.meshgrid(c, c, indexing="ij")
    if warp is not None:
        oy, ox = oy + warp[0].to(dev), ox + warp[1].to(dev)
    ca, sa = math.cos(angle), math.sin(angle)
    py = center[0] + ca * sy * oy - sa * sx * ox
    px = center[1] + sa * sy * oy + ca * sx * ox
    blur = _blur_sigma(zoom, stretch)
    reach = window_reach(out, zoom, stretch, warp)
    y0, x0 = int(round(center[0])) - reach, int(round(center[1])) - reach
    win = src.window(y0, x0, 2 * reach + 1)
    if blur > 0:
        win = gaussian_blur(win, blur)
    ny = (py - y0 + 0.5) / win.shape[1] * 2 - 1
    nx = (px - x0 + 0.5) / win.shape[2] * 2 - 1
    grid = torch.stack([nx, ny], dim=-1)[None]
    out_img = F.grid_sample(win[None], grid, mode="bicubic", padding_mode="border", align_corners=False)[0]
    return out_img.clamp(0.0, 1.0)


def draw_geometry(gen: torch.Generator, cfg: GeometryConfig, out: int) -> dict:
    g = {"zoom": _u(gen, *cfg.zoom), "stretch": (_u(gen, *cfg.stretch), _u(gen, *cfg.stretch)),
         "angle": _u(gen, 0.0, 2 * math.pi) if cfg.rotate else 0.0,
         "warp_px": _u(gen, *cfg.warp_px), "warp_cell": _u(gen, *cfg.warp_cell)}
    g["warp"] = torch.stack([perlin_2d((out, out), g["warp_cell"], gen), perlin_2d((out, out), g["warp_cell"], gen)]) \
        * g["warp_px"]
    return g


# ------------------------------------------------------------------ anomaly shapes
def _grid(n: int, device="cpu"):
    t = torch.arange(n, dtype=torch.float32, device=device)
    return torch.meshgrid(t, t, indexing="ij")


def shape_ellipse(gen, n, area):
    aspect = _u(gen, 1.0, 3.0)
    a = math.sqrt(area * aspect / math.pi)
    b = area / (math.pi * a)
    cy, cx = _u(gen, 0, n - 1), _u(gen, 0, n - 1)
    phi = _u(gen, 0, math.pi)
    yy, xx = _grid(n)
    dy, dx = yy - cy, xx - cx
    u = dy * math.cos(phi) + dx * math.sin(phi)
    v = -dy * math.sin(phi) + dx * math.cos(phi)
    return ((u / a) ** 2 + (v / b) ** 2 <= 1).float()


def shape_blob(gen, n, area):
    envelope = shape_ellipse(gen, n, 2.0 * area)
    if envelope.sum() < 4:
        return envelope
    p = perlin_2d((n, n), _u(gen, 6.0, 12.0), gen)
    inside = p[envelope > 0]
    q = torch.quantile(inside, max(0.0, 1.0 - area / float(envelope.sum())))
    return ((p >= q) & (envelope > 0)).float()


def shape_spots(gen, n, area):
    k = int(torch.randint(3, 9, (), generator=gen))
    r = min(2.5, max(1.0, math.sqrt(area / (k * math.pi))))
    spread = max(4.0, 2.5 * math.sqrt(area))
    cy, cx = _u(gen, 0, n - 1), _u(gen, 0, n - 1)
    yy, xx = _grid(n)
    m = torch.zeros(n, n)
    for _ in range(k):
        y, x = cy + _u(gen, -spread / 2, spread / 2), cx + _u(gen, -spread / 2, spread / 2)
        m = torch.maximum(m, (((yy - y) ** 2 + (xx - x) ** 2) <= r * r).float())
    return m


def curve_distance(gen, n, length):
    """Distance map to a random quadratic Bezier curve of about the given length."""
    p0 = torch.tensor([_u(gen, 0, n - 1), _u(gen, 0, n - 1)])
    ang = _u(gen, 0, 2 * math.pi)
    p2 = p0 + length * torch.tensor([math.sin(ang), math.cos(ang)])
    mid = (p0 + p2) / 2 + _u(gen, -0.3, 0.3) * length * torch.tensor([math.cos(ang), -math.sin(ang)])
    t = torch.linspace(0, 1, max(16, int(3 * length)))[:, None]
    pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * mid + t ** 2 * p2           # (T, 2)
    yy, xx = _grid(n)
    d2 = (yy[..., None] - pts[:, 0]) ** 2 + (xx[..., None] - pts[:, 1]) ** 2
    return d2.min(dim=-1).values.sqrt()


def soft_weight(binary: torch.Tensor, feather: float = 0.8) -> torch.Tensor:
    """Feathered weight of a binary shape (soft edge of about 2 feather)."""
    return gaussian_blur(binary[None], feather)[0].clamp(0, 1)


# ------------------------------------------------------------------ one crop
@dataclass
class Context:
    """What one crop may draw from: its source, the other sources of the material, foreign sources."""
    source: Source
    same_material: list[Source]
    foreign: list[tuple[str, Source]]       # (material, source) of other materials in the same split


def _match(patch: torch.Tensor, ref: torch.Tensor, std_match: float = 1.0, mean_match: float = 1.0) -> torch.Tensor:
    """Per-channel mean and std of patch moved toward those of ref.

    mean_match: 0 keeps the patch mean, 1 copies the ref mean (linear). std_match: 0 keeps the patch std,
    1 copies the ref std (geometric)."""
    pm, ps = patch.mean(dim=(1, 2), keepdim=True), patch.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
    rm, rs = ref.mean(dim=(1, 2), keepdim=True), ref.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
    std = ps ** (1 - std_match) * rs ** std_match
    mean = pm + mean_match * (rm - pm)
    return ((patch - pm) / ps * std + mean).clamp(0.0, 1.0)


def _appearance(kind: str, x: torch.Tensor, ctx: Context, gen, cfg: MixedConfig, geo: dict, info: dict):
    n = cfg.crop
    a = cfg.anomaly
    if kind == "foreign":
        mat, src = ctx.foreign[int(torch.randint(len(ctx.foreign), (), generator=gen))]
        zoom = _u(gen, *cfg.geometry.zoom)
        center = random_center(gen, src, window_reach(n, zoom))
        y = sample_window(src, center, n, zoom, angle=_u(gen, 0, 2 * math.pi)).cpu()
        lam = _u(gen, *a.foreign_mean_match)
        info["foreign_material"], info["mean_match"] = mat, lam
        return _match(y, x, a.std_match, lam)
    if kind == "size":
        f = _u(gen, *a.size_factor)
        f = 1.0 / f if float(torch.rand((), generator=gen)) < a.size_coarser else f     # smaller zoom = coarser grain
        zoom = min(max(geo["zoom"] * f, 0.4), 4.0)
        src = ctx.source
        center = random_center(gen, src, window_reach(n, zoom, geo["stretch"]))
        y = sample_window(src, center, n, zoom, geo["stretch"], _u(gen, 0, 2 * math.pi)).cpu()
        info["size_zoom"] = zoom
        return _match(y, x, a.std_match)
    if kind == "color":
        d = torch.randn(x.shape[0], generator=gen)
        d = d / d.norm()
        m = _u(gen, *a.color_shift)
        info["color_shift"] = m
        return (x + m * float(x.std()) * d.view(-1, 1, 1)).clamp(0.0, 1.0)
    if kind == "line":
        # The line value lies beyond the normal range of the crop: median -+ offset * std per channel.
        # The side with more room (bright on dark crops, dark on bright crops) is chosen with line_far_side.
        depth, offset = _u(gen, *a.line_depth), _u(gen, *a.line_offset)
        med = x.flatten(1).median(dim=1).values.view(-1, 1, 1)
        sd = x.flatten(1).std(dim=1).view(-1, 1, 1)
        bright_room = float((1 - med).mean()) > float(med.mean())
        far = float(torch.rand((), generator=gen)) < a.line_far_side
        bright = bright_room if far else not bright_room
        t = (med + offset * sd).clamp(max=1.0) if bright else (med - offset * sd).clamp(min=0.0)
        info.update({"line_depth": depth, "line_offset": offset, "line_bright": bright})
        return x + depth * (t - x)
    if kind == "smooth":
        s = _u(gen, *a.smooth_sigma)
        info["smooth_sigma"] = s
        return gaussian_blur(x, s)
    raise ValueError(f"unknown anomaly kind {kind}")


def _shape(kind: str, gen, cfg: MixedConfig, info: dict) -> torch.Tensor:
    """Soft weight (n, n) of one anomaly."""
    n, a = cfg.crop, cfg.anomaly
    if kind == "line":
        width = _u(gen, *a.line_width)
        d = curve_distance(gen, n, _u(gen, *a.line_length))
        info["shape"], info["width"] = "curve", width
        sigma = width / 2.355                                   # FWHM = width
        return torch.exp(-0.5 * (d / sigma) ** 2)
    choices = {"color": ("ellipse", "blob", "spots", "curve")}.get(kind, ("ellipse", "blob"))
    shape = choices[int(torch.randint(len(choices), (), generator=gen))]
    info["shape"] = shape
    if shape == "curve":
        width = _u(gen, *a.line_width)
        d = curve_distance(gen, n, _u(gen, *a.line_length))
        return torch.exp(-0.5 * (d / (width / 2.355)) ** 2)
    area = _log_u(gen, *a.area)
    info["target_area"] = area
    binary = {"ellipse": shape_ellipse, "blob": shape_blob, "spots": shape_spots}[shape](gen, n, area)
    return soft_weight(binary, a.feather)


def make_crop(ctx: Context, center: tuple[float, float], anomalous: bool, seed: int, cfg: MixedConfig = MixedConfig()):
    """One mixed crop. Returns x (3, n, n), mask (n, n) uint8, kinds (n, n) uint8, params (dict).

    center is the nominal center in [0, h-1] x [0, w-1]. It is mapped into the interior allowed by the drawn
    geometry (fit_center), so the window never leaves the source. params holds both centers.
    """
    gen = torch.Generator().manual_seed(seed)
    n = cfg.crop
    geo = draw_geometry(gen, cfg.geometry, n)
    reach = window_reach(n, geo["zoom"], geo["stretch"], geo["warp"])
    nominal = center
    center = fit_center(nominal, reach, ctx.source.h, ctx.source.w)
    x = sample_window(ctx.source, center, n, geo["zoom"], geo["stretch"], geo["angle"], geo["warp"]).cpu()
    params = {"seed": seed, "center": [float(center[0]), float(center[1])],
              "nominal_center": [float(nominal[0]), float(nominal[1])], "reach": reach,
              "geometry": {k: v for k, v in geo.items() if k != "warp"}, "anomalies": []}
    mask = torch.zeros(n, n, dtype=torch.bool)
    kinds = torch.zeros(n, n, dtype=torch.uint8)
    if anomalous:
        a = cfg.anomaly
        kinds_ok = [k for k in a.kinds if k != "foreign" or ctx.foreign]
        budget = a.max_total_fraction * n * n
        target = int(torch.randint(a.count[0], a.count[1] + 1, (), generator=gen))
        tries = 0
        while len(params["anomalies"]) < target and tries < 30:
            tries += 1
            kind = kinds_ok[int(torch.randint(len(kinds_ok), (), generator=gen))]
            info = {"kind": kind}
            w = _shape(kind, gen, cfg, info)
            w = torch.where(w >= WEIGHT_FLOOR, w, torch.zeros_like(w))   # no faint unlabeled tail
            core = w >= LABEL_THRESHOLD
            area = int(core.sum())
            grown = gaussian_blur(mask.float()[None], 1.0)[0] > 0.05      # keep a gap of about 2 px
            if area < a.min_area or area + int(mask.sum()) > budget or bool((core & grown).any()):
                continue
            beta = _u(gen, *(a.texture_opacity if kind in ("foreign", "size") else a.opacity))
            y = _appearance(kind, x, ctx, gen, cfg, geo, info)
            x = x + beta * w * (y - x)
            x = x.clamp(0.0, 1.0)
            mask |= core
            kinds[core] = KINDS.index(kind)
            info.update({"opacity": beta, "area": area})
            params["anomalies"].append(info)
    field_, gain = illumination_field((n, n), cfg.illumination, gen)
    x = illuminate(x, field_, gain)
    r = _u(gen, *cfg.noise.relative_sigma)
    sigma = r * float(x.std())
    x = (x + sigma * torch.randn(x.shape, generator=gen)).clamp(0.0, 1.0)   # 8-bit range, like a sensor
    params.update({"illumination": {"cell": cfg.illumination.cell, "octaves": cfg.illumination.octaves, "gain": gain},
                   "noise": {"relative": r, "sigma": sigma}})
    return x, mask.to(torch.uint8), kinds, params


# ------------------------------------------------------------------ one set
def make_split(root: str | Path, material: str, split: str, n: int, seed: int = 0,
               cfg: MixedConfig = MixedConfig(), device="cpu", foreign_materials: tuple[str, ...] | None = None,
               foreign_paths: list[tuple[str, Path]] | None = None):
    """n mixed crops of one material and split.

    The crops are spread evenly over the sources of the split. Train: random nominal centers. Validation and
    test: nominal centers of 12 x 12 grid cells, drawn without replacement (more crops than cells reuse cells).
    make_crop maps each nominal center into the interior of the source.
    foreign_materials: the materials that may give foreign textures (default: every other material that has
    sources in this split). foreign_paths: an explicit list of (material, path) instead (preview sets).
    Returns X (n, 3, c, c) float32, Y (n, c, c) uint8, K (n, c, c) uint8, manifest list.
    """
    paths = list_sources(root, material, split)
    if not paths:
        raise FileNotFoundError(f"no sources for {material}/{split} under {root}")
    sources = [Source(load_source(p), device) for p in paths]
    if foreign_materials is None:
        foreign_materials = tuple(m for m in MATERIALS if m != material and list_sources(root, m, split))
    if foreign_paths is None:
        foreign_paths = [(m, p) for m in foreign_materials if m != material for p in list_sources(root, m, split)]
    foreign = [(m, Source(load_source(p), device)) for m, p in foreign_paths if m != material]
    split_seed = stable_seed(seed, material, split)
    gen = torch.Generator().manual_seed(split_seed)
    n_empty = int(round(cfg.anomaly.empty_fraction * n))
    anomalous = torch.ones(n, dtype=torch.bool)
    anomalous[torch.randperm(n, generator=gen)[:n_empty]] = False
    per_source = [n // len(sources) + (1 if s < n % len(sources) else 0) for s in range(len(sources))]
    cells = 768 // cfg.crop
    X, Y, K, manifest = [], [], [], []
    i = 0
    for s, (src, path) in enumerate(zip(sources, paths)):
        if split == "Train":
            centers = [(_u(gen, 0, src.h - 1), _u(gen, 0, src.w - 1)) for _ in range(per_source[s])]
            cell_ids = [None] * per_source[s]
        else:
            order = torch.cat([torch.randperm(cells * cells, generator=gen)
                               for _ in range(-(-per_source[s] // (cells * cells)))])[:per_source[s]]
            cell_ids = [int(c) for c in order]
            centers = [((c // cells) * cfg.crop + (cfg.crop - 1) / 2, (c % cells) * cfg.crop + (cfg.crop - 1) / 2)
                       for c in cell_ids]
        ctx = Context(src, sources, foreign)
        for center, cell in zip(centers, cell_ids):
            crop_seed = stable_seed(split_seed, i)
            x, y, k, p = make_crop(ctx, center, bool(anomalous[i]), crop_seed, cfg)
            p.update({"index": i, "source": path.stem, "cell": cell, "anomalous": bool(anomalous[i])})
            X.append(x); Y.append(y); K.append(k); manifest.append(p)
            i += 1
    return torch.stack(X), torch.stack(Y), torch.stack(K), manifest


def config_dict(cfg: MixedConfig) -> dict:
    return asdict(cfg)


# ------------------------------------------------------------------ loading
def load_set(folder: str | Path, split: str, standardize: bool = True):
    """Load one saved split.

    Returns X float32 (n, 3, c, c), Y uint8, K uint8. With standardize=True, the channels are standardized with
    the mean and std of the training crops of the same material (stored in the file of each split).
    """
    d = torch.load(Path(folder) / f"{split.lower()}.pt", weights_only=False)
    X = d["X"].float()
    if standardize:
        m, s = d["train_mean"].view(1, -1, 1, 1), d["train_std"].view(1, -1, 1, 1)
        if m.dtype == s.dtype == X.dtype:    # in place (8 Dec 2026): the same float32 values without the two temporary
            X = X.sub_(m).div_(s)            # copies (KolektorSDD2 training set: 6.2 GB each; laptop with 16 GB RAM)
        else:
            X = (X - m) / s
    return X, d["Y"], d["K"]
