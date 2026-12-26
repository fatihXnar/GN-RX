"""EfficientAD-S (Batzner, Heckler and Koenig, WACV 2024) on the MVTec AD textures and KolektorSDD2 (N = 0), scored with
the metrics of this project.

Implementation: the reference reimplementation of the paper (github.com/nelson1425/EfficientAD, which reproduces its
MVTec AD results), written out here so that it runs on our sets without anomalib:
  teacher   PDN-S (patch description network, 4 convolutions, 384 output channels at 1/4 of the 256 px input),
            frozen, with the published weights distilled from an ImageNet Wide-ResNet-101 (teacher_small.pth of that
            repository; downloaded on first use into --weights-dir); its outputs are normalized with the channel
            mean and std over the training images
  student   PDN-S with 768 output channels: 384 imitate the teacher, 384 the autoencoder
  autoenc.  the convolutional autoencoder of the paper (6 strided convolutions to a 64-dim. code, 8 upsampling
            convolutions back to 56 x 56 x 384)
  training  70,000 steps of batch 1, Adam (lr 1e-4, weight decay 1e-5, x0.1 after 95%); hard feature loss (the
            distances above their 0.999 quantile) + a penalty on the student's teacher channels for images
            outside the training distribution + autoencoder loss + student-autoencoder loss; the autoencoder sees
            colour-jittered images (brightness, contrast or saturation, 0.2)
  scoring   map_st = mean over channels of (teacher - student)^2, map_ae = mean of (autoencoder - student)^2, each
            mapped with its 0.9 and 0.995 quantiles on held-out normal images (10% of the training images, seeded)
            to 0.1 (m - q_a) / (q_b - q_a); the map is their mean, padded by 4 and upsampled to the image.
Deviations from the paper: (1) the penalty images are textures of the Describable Textures Dataset (DTD, already used
for the simulated anomalies) instead of ImageNet, which is not available here; (2) KolektorSDD2 images (padded to
248 x 672) are resized to 256 x 256 like every EfficientAD input and the map back to the image, and the padding is
left out of the metrics; (3) three seeds (student, autoencoder and sampling).
--tiles: the image is cut into square tiles with the
side of its shorter side, spread evenly over the longer side (248 x 672: three 248 x 248 tiles at 0, 212, 424), so the
unchanged networks see undistorted 256 x 256 inputs. Training draws a random tile position per step, the teacher
statistics and the map quantiles use the fixed tiles, and the tile maps are averaged where they overlap. Entry
"Baseline: EfficientAD-S tiles 0%"; without --tiles nothing changes.
Metrics: MVTec AD as eval_mvtec_metrics.py (pixel AUPRC, AUROC, AUPRO up to FPR 0.3; image AUROC from the maximum of
the map after a Gaussian blur with sigma 4, the same rule as for every model there); KolektorSDD2 as ksdd2_zero.py.
Results: <out>/<category>/results_s<seed>.json, entry "Baseline: EfficientAD-S 0%". Finished entries are skipped.
Examples:
  python scripts/efficientad.py --data mvtec --sets ../Data/Suite/real/MVTec_256 --out runs/effad_mvtec --seeds 0 1 2
  python scripts/efficientad.py --data ksdd2 --sets ../Data/Suite/real_full --out runs/effad_ksdd2 --seeds 0 1 2
  python scripts/efficientad.py --data ksdd2 --tiles --sets ../Data/Suite/real_full --out runs/effad_ksdd2_tiles
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import math
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gnrx.evaluate import auprc, auroc

TEACHER_URL = "https://github.com/nelson1425/EfficientAD/raw/main/models/teacher_small.pth"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CATS = ["carpet", "grid", "leather", "tile", "wood"]
OUT = 384


def pdn_small(out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 128, 4), nn.ReLU(inplace=True), nn.AvgPool2d(2, 2),       # no padding (the reference
        nn.Conv2d(128, 256, 4), nn.ReLU(inplace=True), nn.AvgPool2d(2, 2),     # default): 256 px -> 56 x 56
        nn.Conv2d(256, 256, 3), nn.ReLU(inplace=True),
        nn.Conv2d(256, out_channels, 4))


def autoencoder(out_channels: int = OUT) -> nn.Sequential:
    def up(size):
        return [nn.Upsample(size=size, mode="bilinear"), nn.Conv2d(64, 64, 4, padding=2), nn.ReLU(inplace=True),
                nn.Dropout(0.2)]
    return nn.Sequential(
        nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(inplace=True), nn.Conv2d(32, 32, 4, 2, 1), nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(inplace=True), nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 4, 2, 1), nn.ReLU(inplace=True), nn.Conv2d(64, 64, 8),
        *up(3), *up(8), *up(15), *up(32), *up(63), *up(127),
        nn.Upsample(size=56, mode="bilinear"), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(64, out_channels, 3, padding=1))


def teacher(weights_dir: Path, pretrained: bool) -> nn.Sequential:
    t = pdn_small(OUT)
    if pretrained:
        p = weights_dir / "teacher_small.pth"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(f".{os.getpid()}.tmp")        # a download cut off must not look like a finished one
            urllib.request.urlretrieve(TEACHER_URL, tmp)
            os.replace(tmp, p)
        sd = torch.load(p, map_location="cpu", weights_only=False)
        if not isinstance(sd, dict):
            sd = sd.state_dict()
        t.load_state_dict(sd)
    return t.eval()


def prep(x: torch.Tensor) -> torch.Tensor:
    """(B, 3, h, w) in [0, 1] -> 256 x 256, ImageNet-normalized."""
    x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def jitter(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """One of brightness, contrast, saturation, factor in [0.8, 1.2] (torchvision ColorJitter(0.2) per kind)."""
    k = int(torch.randint(3, (1,), generator=g))
    f = float(0.8 + 0.4 * torch.rand(1, generator=g))
    if k == 0:
        return (x * f).clamp(0, 1)
    if k == 1:
        m = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).mean((1, 2), keepdim=True)[:, None]
        return (m + f * (x - m)).clamp(0, 1)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]
    return (gray + f * (x - gray)).clamp(0, 1)


def tile_offsets(h: int, w: int) -> list[int]:
    """Offsets along the longer side of the square tiles (side = the shorter side) that cover it evenly."""
    s, L = min(h, w), max(h, w)
    n = math.ceil(L / s)
    return [round(i * (L - s) / (n - 1)) for i in range(n)] if n > 1 else [0]


def cut(x: torch.Tensor, o: int) -> torch.Tensor:
    """The square tile of x (..., h, w) at offset o along its longer side."""
    h, w = x.shape[-2:]
    s = min(h, w)
    return x[..., :, o:o + s] if w >= h else x[..., o:o + s, :]


def tiles_of(x: torch.Tensor) -> torch.Tensor:
    """(B, c, h, w) -> (n B, c, s, s): the tiles of tile_offsets, offset by offset."""
    return torch.cat([cut(x, o) for o in tile_offsets(*x.shape[-2:])])


def stitch(m: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Tile maps (n B, s, s) in the order of tiles_of -> (B, h, w), the mean where tiles overlap."""
    offs = tile_offsets(h, w)
    B = m.shape[0] // len(offs)
    out, cnt = torch.zeros(B, h, w, dtype=m.dtype, device=m.device), torch.zeros(h, w, dtype=m.dtype, device=m.device)
    for k, o in enumerate(offs):
        cut(out, o).add_(m[k * B:(k + 1) * B])
        cut(cnt, o).add_(1.0)
    return out / cnt


def penalty_images(dtd: Path, n: int, seed: int, smoke: bool) -> torch.Tensor:
    """n DTD textures at 256 x 256 in [0, 1] (random crops of the images resized to 512 on the short side, a third
    in grayscale, as the paper treats its ImageNet penalty images)."""
    g = torch.Generator().manual_seed(seed + 7)
    files = sorted(dtd.rglob("*.jpg"))
    if smoke or not files:
        return torch.rand(n, 3, 256, 256, generator=g)
    from PIL import Image
    pick = torch.randperm(len(files), generator=g)[:n]
    out = []
    for i in pick.tolist():
        im = Image.open(files[i]).convert("RGB")
        s = 512 / min(im.size)
        im = im.resize((max(256, round(im.size[0] * s)), max(256, round(im.size[1] * s))))
        x = torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 255.0
        h0 = int(torch.randint(x.shape[1] - 255, (1,), generator=g)); w0 = int(torch.randint(x.shape[2] - 255, (1,), generator=g))
        x = x[:, h0:h0 + 256, w0:w0 + 256]
        if float(torch.rand(1, generator=g)) < 0.3:
            x = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]).expand(3, -1, -1)
        out.append(x)
    return torch.stack(out)


class Model:
    def __init__(self, t, s, ae, t_mean, t_std, tiles: bool = False):
        self.t, self.s, self.ae, self.t_mean, self.t_std = t, s, ae, t_mean, t_std
        self.q = None
        self.tiles = tiles                               # --tiles: square tiles along the longer side

    @torch.no_grad()
    def raw_maps(self, x):
        x = prep(x)
        to = (self.t(x) - self.t_mean) / self.t_std
        so = self.s(x)
        ao = self.ae(x)
        return ((to - so[:, :OUT]) ** 2).mean(1), ((ao - so[:, OUT:]) ** 2).mean(1)

    @torch.no_grad()
    def calibrate(self, X, device, bs=8):
        st, ae = [], []
        for i in range(0, len(X), bs):
            x = X[i:i + bs].to(device)
            a, b = self.raw_maps(tiles_of(x) if self.tiles else x)
            st.append(a.cpu()); ae.append(b.cpu())
        st, ae = torch.cat(st).flatten(), torch.cat(ae).flatten()
        qs = lambda v, q: float(torch.quantile(v[torch.randperm(len(v))[:2_000_000]], q))
        self.q = (qs(st, 0.9), qs(st, 0.995), qs(ae, 0.9), qs(ae, 0.995))

    @torch.no_grad()
    def maps(self, X, device, bs=8):
        out = []
        qa_st, qb_st, qa_ae, qb_ae = self.q
        for i in range(0, len(X), bs):
            x = X[i:i + bs].to(device)
            xt = tiles_of(x) if self.tiles else x
            st, ae = self.raw_maps(xt)
            st = 0.1 * (st - qa_st) / (qb_st - qa_st)
            ae = 0.1 * (ae - qa_ae) / (qb_ae - qa_ae)
            m = F.pad(0.5 * st + 0.5 * ae, (4, 4, 4, 4))
            m = F.interpolate(m[:, None], size=xt.shape[2:], mode="bilinear", align_corners=False)[:, 0]
            if self.tiles:                               # the tile maps back to the image
                m = stitch(m, *x.shape[2:])
            out.append(m.cpu())
        return torch.cat(out)


def channel_stats(t, Xtr, device, batch: int = 8, tiles: bool = False):
    """Mean and std (unbiased) of every teacher channel over all training images and positions, from running sums
    in float64, so the outputs are never held at once (22 Nov: 1877 KolektorSDD2 images, about 9 GB, ran out of
    memory on a 12 GB GPU). Same values as torch.cat(outs).mean / .std up to rounding."""
    s1 = s2 = None
    n = 0
    for i in range(0, len(Xtr), batch):
        xb = Xtr[i:i + batch].to(device)
        o = t(prep(tiles_of(xb) if tiles else xb)).double()
        a1, a2 = o.sum((0, 2, 3)), (o * o).sum((0, 2, 3))
        s1, s2 = (a1, a2) if s1 is None else (s1 + a1, s2 + a2)
        n += o.shape[0] * o.shape[2] * o.shape[3]
    mean = s1 / n
    var = (s2 - n * mean * mean) / (n - 1)
    return mean.float()[None, :, None, None], var.clamp(min=0).sqrt().float()[None, :, None, None]


def train(Xtr, seed, device, steps, dtd, weights_dir, smoke, log_every=5000, tiles: bool = False):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    t = teacher(weights_dir, not smoke).to(device)
    with torch.no_grad():
        t_mean, t_std = channel_stats(t, Xtr, device, tiles=tiles)
    s = pdn_small(2 * OUT).to(device).train()
    ae = autoencoder().to(device).train()
    opt = torch.optim.Adam(list(s.parameters()) + list(ae.parameters()), lr=1e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=int(0.95 * steps), gamma=0.1)
    pen = penalty_images(dtd, min(steps, 2000), seed, smoke)
    t0 = time.time()
    for k in range(steps):
        i = int(torch.randint(len(Xtr), (1,), generator=g))
        x = Xtr[i:i + 1].to(device)
        if tiles:                                        # a random square tile along the longer side
            x = cut(x, int(torch.randint(max(x.shape[2:]) - min(x.shape[2:]) + 1, (1,), generator=g)))
        x_st, x_ae = prep(x), prep(jitter(x, g))
        with torch.no_grad():
            to_st = (t(x_st) - t_mean) / t_std
            to_ae = (t(x_ae) - t_mean) / t_std
        so = s(x_st)[:, :OUT]
        d = (to_st - so) ** 2
        d_hard = torch.quantile(d.flatten(), 0.999)
        loss_st = d[d >= d_hard].mean()
        xp = prep(pen[k % len(pen)][None].to(device))
        loss_st = loss_st + (s(xp)[:, :OUT] ** 2).mean()
        ao = ae(x_ae)
        so_ae = s(x_ae)[:, OUT:]
        loss = loss_st + ((to_ae - ao) ** 2).mean() + ((ao - so_ae) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        if log_every and (k + 1) % log_every == 0:
            print(f"  step {k + 1}/{steps}: loss {float(loss):.4f} ({time.time() - t0:.0f} s)", flush=True)
    s.eval(); ae.eval()
    npar = sum(p.numel() for m in (t, s, ae) for p in m.parameters())
    return Model(t, s, ae, t_mean, t_std, tiles), time.time() - t0, npar


def load_split_raw(path: Path) -> torch.Tensor:
    """The images of one split file as raw RGB values in [0, 1] (as load_mvtec)."""
    d = torch.load(path, weights_only=False)
    X = d["X"].float() / (255.0 if d["X"].dtype == torch.uint8 else 1.0)
    return X[:, :3]


def load_mvtec(sets: Path, cat: str):
    out = {}
    for split in ("train", "test"):
        d = torch.load(sets / cat / f"{split}.pt", weights_only=False)
        X = d["X"].float() / (255.0 if d["X"].dtype == torch.uint8 else 1.0)
        if float(X.max()) > 1.0 + 1e-3:
            raise SystemExit(f"{sets / cat}: expected raw values in [0, 1]")
        out[split] = (X[:, :3], d["Y"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", choices=["mvtec", "ksdd2"], required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--categories", nargs="+", default=CATS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=70000)
    ap.add_argument("--dtd", default="../Data/External/DTD")
    ap.add_argument("--weights-dir", default="../Data/External/efficientad")
    ap.add_argument("--smoke", action="store_true", help="tiny data, random teacher, 20 steps")
    ap.add_argument("--material", default="KSDD2", help="--data ksdd2: the set folder (KSDD2, or KSDD: gray, "
                    "repeated to three channels)")
    ap.add_argument("--tiles", action="store_true",
                    help="square tiles along the longer image side instead of resizing the whole image to a square")
    ap.add_argument("--cal-sets", default="",
                    help="CFAR study (cfar_eval.py): also score <cal-sets>/<category>/validation.pt (defect-free images "
                         "unseen in training) and save the maps of these and of the test images to "
                         "<out>/<category>/maps_s<seed>.pt (MVTec AD only)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.smoke:
        a.steps = min(a.steps, 20)
    sets = Path(a.sets)
    cats = [a.material] if a.data == "ksdd2" else a.categories
    for cat in cats:
        if a.data == "ksdd2":
            import ksdd2_zero as KZ
            Xtr, _, Ytr = KZ.load(sets, "train", a.material)
            Xtr = Xtr[(Ytr.flatten(1) == 0).all(1)]
            Xte, Vte, Yte = KZ.load(sets, "test", a.material)
        else:
            D = load_mvtec(sets, cat)
            Xtr, _ = D["train"]
            Xte, Yte = D["test"]
            Vte = None
        if a.smoke:
            Xtr, Xte, Yte = Xtr[:10], Xte[:6], Yte[:6]
            Vte = None if Vte is None else Vte[:6]
        out = Path(a.out) / cat
        out.mkdir(parents=True, exist_ok=True)
        for seed in a.seeds:
            f = out / f"results_s{seed}.json"
            R = json.loads(f.read_text()) if f.exists() else {}
            key = "Baseline: EfficientAD-S tiles 0%" if a.tiles else "Baseline: EfficientAD-S 0%"
            if key in R:
                continue
            g = torch.Generator().manual_seed(seed + 31)
            perm = torch.randperm(len(Xtr), generator=g)
            n_val = max(1, len(Xtr) // 10)
            Xval, Xfit = Xtr[perm[:n_val]], Xtr[perm[n_val:]]
            print(f"{cat} s{seed}: {len(Xfit)} training, {len(Xval)} held-out normal, {len(Xte)} test images", flush=True)
            model, t_train, npar = train(Xfit, seed, a.device, a.steps, Path(a.dtd), Path(a.weights_dir), a.smoke,
                                         tiles=a.tiles)
            model.calibrate(Xval, a.device)
            t1 = time.time()
            M = model.maps(Xte, a.device)
            t_inf = (time.time() - t1) / len(Xte)
            if a.data == "ksdd2":
                r = KZ.metrics(M, Yte, Vte)
            else:
                import eval_mvtec_metrics as EM
                y = (Yte > 0)
                img_y = y.flatten(1).any(1).numpy()
                if a.cal_sets:
                    Xc = load_split_raw(Path(a.cal_sets) / cat / "validation.pt")
                    Mc = model.maps(Xc[:6] if a.smoke else Xc, a.device)
                    torch.save({"test": M.float(), "cal": Mc.float()}, out / f"maps_s{seed}.pt")
                r = {"AUPRC": auprc(M.flatten(), y.flatten()), "AUROC": auroc(M.flatten(), y.flatten()),
                     "AUPRO": EM.aupro(M.numpy(), y.numpy()),
                     "image AUROC": auroc(torch.from_numpy(EM.image_scores(M)), torch.from_numpy(img_y))}
            R[key] = r | {"train seconds": t_train, "inference s per image": t_inf, "parameters": npar,
                          "steps": a.steps, "penalty images": "DTD",
                          "input": "square tiles" if a.tiles else "resized to 256 x 256"}
            f.write_text(json.dumps(R, indent=1))
            print(f"{cat} s{seed}: pixel AUPRC {r['AUPRC']:.3f}", flush=True)


if __name__ == "__main__":
    main()
