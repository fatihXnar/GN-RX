"""Zero-label baselines on the texture sets: PaDiM, PatchCore, DRAEM and Deep-RX.

All three use no labels, like classical RX and CN-RX + reconstruction head at 0%. They are fitted on the same
unlabeled training crops, which contain anomalies (about 70% of the crops, 4.7% of the pixels), exactly as for
CN-RX at 0%. None of them is tuned on our data: each uses the settings of its paper, and DRAEM and Deep-RX get the
training budget of CN-RX (3000 steps of batch 8). The score maps are evaluated with the same pixel AUPRC, AUROC
and per-kind AUPRC as all other models.

PaDiM (Defard et al., ICPR Workshops 2021)
  ImageNet-pretrained ResNet-18, layers 1 to 3 (448 channels) at the resolution of layer 1, a fixed random subset
  of 100 channels (seeded), a Gaussian per position with covariance + 0.01 I, Mahalanobis score, bilinear
  upsampling to the input and a Gaussian filter with sigma 4 (at the 224 px network input). Crops are resized from
  64 to 224 px and normalized with the ImageNet statistics. Two variants:
    "PaDiM"         one Gaussian per position, as in the paper (assumes aligned images)
    "PaDiM shared"  one Gaussian shared by all positions (our crops are randomly placed and rotated)
  No training. Needs the torchvision ResNet-18 weights (downloaded on first use).
PatchCore (Roth et al., CVPR 2022)
  ImageNet-pretrained Wide-ResNet-50-2, layers 2 and 3 at the input size 224 (28 x 28 patches), each averaged over
  its 3 x 3 neighbourhood, layer 3 upsampled to layer 2, concatenated (1536) and averaged down to 1024 dimensions
  (as the reference implementation). Memory bank: greedy k-center coreset of the patches of the training crops
  (10%, at most --coreset-max patches; selection on a seeded random projection to 128 dimensions, start index
  from the seed). Score: distance to the nearest patch of the bank, bilinear upsampling to 224, Gaussian filter
  sigma 4, resized to the input. No training. Needs the torchvision Wide-ResNet-50-2 weights (--prepare).
DRAEM (Zavrtanik et al., ICCV 2021)
  Reconstructive sub-network (encoder-decoder without skips, base width 128) and discriminative U-Net (6 input
  channels, base width 64), trained with simulated anomalies exactly as its reference code (cnrx/data/draem.py,
  from 2026-11-16): Perlin noise with independent row and column scales 2^0 to 2^5, rotated by U(-90, 90) degrees,
  threshold 0.5; textures from the Describable Textures Dataset (DTD) resized like cv2.resize, three of DRAEM's ten
  augmenters; opacity beta in [0, 0.8]; no anomaly in half of the images. (Before 2026-11-16: isotropic noise,
  scales 2^0 to 2^4 at 64 px, rotations by multiples of 90 degrees, other augmentation parameters.) Loss: L2 + SSIM (reconstruction) + focal loss
  (segmentation). Adam, learning rate 1e-4. Score: the log-odds of the anomaly class of the discriminative network (the ranking of its probability).
  Needs DTD (torchvision downloads it, about 600 MB, into --dtd).
Deep-RX (Song et al., IGARSS 2023), adapted to images
  A variational autoencoder whose latent codes are scored by RX. The paper's model is a fully connected VAE on
  single hyperspectral pixel spectra (hidden layers 128, 64, 32; latent dimension 10; loss 0.1 reconstruction +
  0.9 KL; 300 epochs on the scene itself; scripts/hsi_deeprx.py runs it as specified). A pixel-wise VAE on three
  RGB channels has nothing to learn from, so for the texture sets we adapt the idea: a convolutional VAE with the
  encoder widths of CN-RX (16, 32, 64), latent mean and log-variance with 8 channels at 1/4 resolution, and a
  mirrored decoder without skips. Loss: squared error +
  KL divergence. Adam, learning rate 1e-3. RX on the latent means: background mean and covariance of all training
  latents, ridge 1e-3 (trace / d), bilinear upsampling of the score to the input.

Results: <out>/<Material>/results_s<seed>.json with "Baseline: PaDiM 0%", "Baseline: PaDiM shared 0%",
"Baseline: PatchCore 0%", "Baseline: DRAEM 0%", "Baseline: Deep-RX 0%". Finished entries are skipped.
Example: python scripts/train_zero_baselines.py --sets ../Data/Synthetic/Cache/mixed_v2 --out runs/mixed_v2/zero
         --methods padim draem deeprx --seeds 0 1 2 --device cuda
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from cnrx.data.illumination import perlin_2d
from cnrx.data.textures import MATERIALS, gaussian_blur, load_set
from cnrx.results import write_result
from cnrx.weights import save_weights, weight_path
from cnrx.evaluate import auprc, auroc
from cnrx.evaluate import per_kind

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
NET_SIZE = 224                   # network input of PaDiM and PatchCore (int or (H, W); ksdd2_zero.py keeps the aspect ratio)


def raw_and_std(folder: Path, split: str):
    """Raw crops in [0, 1] and the CN-RX standardization (training statistics)."""
    X, Y, K = load_set(folder, split, standardize=False)
    if float(X.max()) > 1.0 + 1e-3:
        raise ValueError(f"{folder}: unstandardized values must lie in [0, 1] (max {float(X.max()):.1f}); "
                         "store them in 0-1")
    d = torch.load(folder / f"{split.lower()}.pt", weights_only=False)
    Xs = (X - d["train_mean"].view(1, -1, 1, 1)) / d["train_std"].view(1, -1, 1, 1)
    return X, Xs, Y, K


def evaluate(s: torch.Tensor, Y, K) -> dict:
    s = s.float().cpu()
    return {"AUPRC": auprc(s, Y), "AUROC": auroc(s, Y), "per kind": per_kind(s, Y, K)}


# ------------------------------------------------------------------ PaDiM
class PaDiMFeatures(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.l1, self.l2, self.l3 = net.layer1, net.layer2, net.layer3

    @torch.no_grad()
    def forward(self, x):
        x = F.interpolate(x, size=NET_SIZE, mode="bilinear", align_corners=False)
        x = (x - IMNET_MEAN.to(x.device)) / IMNET_STD.to(x.device)
        f1 = self.l1(self.stem(x)); f2 = self.l2(f1); f3 = self.l3(f2)
        s = f1.shape[2:]
        return torch.cat([f1, F.interpolate(f2, size=s, mode="nearest"), F.interpolate(f3, size=s, mode="nearest")], 1)


def padim(Xtr, Xte, seed, device, pretrained, batch=50):
    t0 = time.time()
    net = PaDiMFeatures(pretrained).to(device).eval()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(448, generator=g)[:100].to(device)
    # running sums in float64 (memory independent of the number of training crops)
    S1 = S2 = None
    N = 0
    for i in range(0, len(Xtr), batch):
        f = net(Xtr[i:i + batch].to(device))[:, idx].double()                   # (B, d, 56, 56)
        B, d, H, W = f.shape
        P = f.permute(2, 3, 0, 1).reshape(H * W, B, d)                           # per position
        s1, s2 = P.sum(1), P.transpose(1, 2) @ P
        S1, S2 = (s1, s2) if S1 is None else (S1 + s1, S2 + s2)
        N += B
    mu = S1 / N                                                                  # (HW, d)
    C = (S2 - N * mu[:, :, None] * mu[:, None, :]) / (N - 1)
    eye = torch.eye(d, device=device, dtype=torch.float64)
    Cinv = torch.linalg.inv(C + 0.01 * eye).float()                              # (HW, d, d)
    M = N * H * W                                                                # shared Gaussian over all positions
    mu_s = S1.sum(0) / M
    Cs = (S2.sum(0) - M * mu_s[:, None] * mu_s[None, :]) / (M - 1)
    Cs_inv = torch.linalg.inv(Cs + 0.01 * eye).float()
    mu, mu_s = mu.float(), mu_s.float()
    del S1, S2, C, Cs
    t_fit = time.time() - t0

    def score(x, shared):
        f = net(x)[:, idx]                                                      # (B, d, 56, 56)
        if shared:
            z = f.permute(0, 2, 3, 1) - mu_s
            m = ((z @ Cs_inv) * z).sum(-1)                                      # (B, 56, 56)
        else:
            z = f.permute(2, 3, 0, 1).reshape(H * W, -1, d) - mu[:, None]
            m = ((z @ Cinv) * z).sum(-1).reshape(H, W, -1).permute(2, 0, 1)
        m = F.interpolate(m.sqrt()[:, None], size=NET_SIZE, mode="bilinear", align_corners=False)[:, 0]
        m = gaussian_blur(m, 4.0)
        return F.interpolate(m[:, None], size=x.shape[2:], mode="area")[:, 0]

    out = {}
    for shared in (False, True):
        t1 = time.time()
        with torch.no_grad():
            s = torch.cat([score(Xte[i:i + batch].to(device), shared).cpu() for i in range(0, len(Xte), batch)])
        out["PaDiM shared" if shared else "PaDiM"] = (s, t_fit, (time.time() - t1) / len(Xte),
                                                    sum(p.numel() for p in net.parameters()))
    return out


# ------------------------------------------------------------------ PatchCore
class PatchCoreFeatures(nn.Module):
    def __init__(self, pretrained: bool = True, dim: int = 1024):
        super().__init__()
        from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
        net = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.l1, self.l2, self.l3 = net.layer1, net.layer2, net.layer3
        self.dim = dim

    @torch.no_grad()
    def forward(self, x):
        """(B, 3, h, w) in [0, 1] -> (B, 28, 28, dim) locally aggregated patch features."""
        x = F.interpolate(x, size=NET_SIZE, mode="bilinear", align_corners=False)
        x = (x - IMNET_MEAN.to(x.device)) / IMNET_STD.to(x.device)
        f2 = self.l2(self.l1(self.stem(x)))
        f3 = self.l3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.interpolate(F.avg_pool2d(f3, 3, 1, 1), size=f2.shape[2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], 1).permute(0, 2, 3, 1)                            # (B, 28, 28, 1536)
        B, H, W, C = f.shape
        return F.adaptive_avg_pool1d(f.reshape(-1, 1, C), self.dim).view(B, H, W, self.dim)


def greedy_coreset(Z: torch.Tensor, k: int, seed: int) -> torch.Tensor:
    """Indices of a greedy k-center coreset of the rows of Z (N, d) (Z on the device)."""
    g = torch.Generator().manual_seed(seed)
    idx = [int(torch.randint(len(Z), (1,), generator=g))]
    dmin = torch.cdist(Z, Z[idx[0]][None])[:, 0]
    for _ in range(k - 1):
        j = int(torch.argmax(dmin))
        idx.append(j)
        dmin = torch.minimum(dmin, torch.cdist(Z, Z[j][None])[:, 0])
    return torch.tensor(idx)


def patchcore(Xtr, Xte, seed, device, pretrained, coreset=0.1, coreset_max=16384, batch=25):
    t0 = time.time()
    net = PatchCoreFeatures(pretrained).to(device).eval()
    g = torch.Generator().manual_seed(seed)
    proj = (torch.randn(net.dim, 128, generator=g) / math.sqrt(128)).to(device)
    feats, zs = [], []
    for i in range(0, len(Xtr), batch):
        f = net(Xtr[i:i + batch].to(device)).reshape(-1, net.dim)
        feats.append(f.half().cpu()); zs.append(f @ proj)
    feats, Z = torch.cat(feats), torch.cat(zs)
    k = max(1, min(coreset_max, int(round(coreset * len(Z)))))
    sel = greedy_coreset(Z, k, seed)
    bank = feats[sel].float().to(device)
    del feats, Z, zs
    t_fit = time.time() - t0

    def score(x):
        f = net(x)                                                                # (B, 28, 28, d)
        B, H, W, d = f.shape
        q = f.reshape(-1, d)
        m = torch.cat([torch.cdist(q[j:j + 8192], bank).min(1).values for j in range(0, len(q), 8192)])
        m = F.interpolate(m.view(B, 1, H, W), size=NET_SIZE, mode="bilinear", align_corners=False)[:, 0]
        m = gaussian_blur(m, 4.0)
        return F.interpolate(m[:, None], size=x.shape[2:], mode="area")[:, 0]

    t1 = time.time()
    with torch.no_grad():
        s = torch.cat([score(Xte[i:i + batch].to(device)).cpu() for i in range(0, len(Xte), batch)])
    return s, t_fit, (time.time() - t1) / len(Xte), sum(p.numel() for p in net.parameters()), int(len(bank))


# ------------------------------------------------------------------ DRAEM
def _block(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                         nn.Conv2d(co, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class ReconstructiveSubNetwork(nn.Module):
    """Encoder-decoder without skip connections (DRAEM), base width w, four poolings."""

    def __init__(self, c=3, w=128):
        super().__init__()
        ch = [w, 2 * w, 4 * w, 8 * w, 8 * w]
        self.enc = nn.ModuleList([_block(c if i == 0 else ch[i - 1], ch[i]) for i in range(5)])
        self.up = nn.ModuleList([_block(ch[4 - i] if i == 0 else ch[4 - i], ch[3 - i]) for i in range(4)])
        self.out = nn.Conv2d(w, c, 3, padding=1)

    def forward(self, x):
        h = x
        for i, b in enumerate(self.enc):
            h = b(h if i == 0 else F.max_pool2d(h, 2))
        for b in self.up:
            h = b(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=True))
        return self.out(h)


class DiscriminativeSubNetwork(nn.Module):
    """U-Net with skip connections (DRAEM), 6 input channels, base width w, five poolings, 2 output channels."""

    def __init__(self, c_in=6, w=64):
        super().__init__()
        ch = [w, 2 * w, 4 * w, 8 * w, 8 * w, 8 * w]
        self.enc = nn.ModuleList([_block(c_in if i == 0 else ch[i - 1], ch[i]) for i in range(6)])
        self.dec = nn.ModuleList([_block(ch[5 - i] + ch[4 - i], ch[4 - i]) for i in range(5)])
        self.out = nn.Conv2d(w, 2, 3, padding=1)

    def forward(self, x):
        skips, h = [], x
        for i, b in enumerate(self.enc):
            h = b(h if i == 0 else F.max_pool2d(h, 2))
            skips.append(h)
        for i, b in enumerate(self.dec):
            h = F.interpolate(h, size=skips[4 - i].shape[2:], mode="bilinear", align_corners=True)
            h = b(torch.cat([h, skips[4 - i]], 1))
        return self.out(h)


def ssim_loss(a, b, win=11, sigma=1.5):
    """1 - SSIM with a Gaussian window (per channel), images in [0, 1]."""
    t = torch.arange(win, dtype=a.dtype, device=a.device) - win // 2
    k = torch.exp(-0.5 * (t / sigma) ** 2); k = k / k.sum()
    kk = (k[:, None] * k[None, :]).expand(a.shape[1], 1, win, win)
    f = lambda x: F.conv2d(x, kk, padding=win // 2, groups=a.shape[1])
    mu_a, mu_b = f(a), f(b)
    s_aa, s_bb, s_ab = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return 1 - ssim.mean()


def focal_loss(logits, mask, gamma=2.0):
    logp = F.log_softmax(logits, 1)
    lp = torch.where(mask[:, None] > 0.5, logp[:, 1:2], logp[:, 0:1])[:, 0]
    return (-(1 - lp.exp()) ** gamma * lp).mean()


def load_dtd(root: Path, size=64, noise_fallback=False, n_noise=2000):
    """DTD images resized to size x size as DRAEM does (cv2.resize: bilinear, no antialiasing), uint8 (N, 3, size,
    size). Cached as <root>/dtd_cv2_<size>.pt."""
    from cnrx.data.draem import resize_texture
    cache = root / f"dtd_cv2_{size}.pt"              # 2026-11-16: resized as DRAEM (dtd_<size>.pt: antialiased)
    if cache.exists():
        return torch.load(cache)
    if noise_fallback:                                # smoke tests only: Perlin textures instead of DTD
        g = torch.Generator().manual_seed(0)
        imgs = [((torch.stack([perlin_2d((size, size), float(2 ** torch.randint(2, 5, (), generator=g)), g)
                               for _ in range(3)]) + 1) * 127.5).clamp(0, 255).to(torch.uint8) for _ in range(n_noise)]
        return torch.stack(imgs)                    # uint8 per image: no float copy of all textures (memory at 256)
    from torchvision.datasets import DTD
    from torchvision.transforms.v2 import functional as TF
    out = []
    for split in ("train", "val", "test"):
        ds = DTD(str(root), split=split, download=True)
        for img, _ in ds:
            t = TF.pil_to_tensor(img.convert("RGB"))
            out.append(resize_texture(t, size))     # as DRAEM: cv2.resize, bilinear without antialiasing
    imgs = torch.stack(out)
    root.mkdir(parents=True, exist_ok=True)
    torch.save(imgs, cache)
    return imgs


def draem_batch(x: torch.Tensor, dtd: torch.Tensor, g: torch.Generator):
    """Simulated anomalies exactly as DRAEM: x (B, 3, H, W) in [0, 1] -> augmented images and masks (B, H, W).
    Half of the images (on average) stay clean, as in DRAEM's data loader."""
    from cnrx.data.draem import draem_augment, draem_mask
    B, _, H, W = x.shape
    xa, masks = x.clone(), torch.zeros(B, H, W)
    for b in range(B):
        if float(torch.rand((), generator=g)) < 0.5:
            continue
        m = draem_mask(H, W, g).float()                  # exactly as DRAEM (cnrx/data/draem.py; may be empty)
        tex = draem_augment(dtd[int(torch.randint(len(dtd), (), generator=g))], g).float() / 255.0
        beta = 0.8 * float(torch.rand((), generator=g))
        mm = m[None]
        xa[b] = x[b] * (1 - mm) + (1 - beta) * tex * mm + beta * x[b] * mm
        masks[b] = m
    return xa, masks


def draem(Xtr, Xte, seed, device, steps, dtd, batch=8, size=None, amp=False):
    """size: train and test at size x size (the crops are upsampled bilinearly, as PaDiM does to 224), and the
    score map is averaged back to the crop size. None = the crop size.
    amp: forward passes in bfloat16 autocast (weights, optimizer and losses stay float32), used only when float32
    does not fit into the GPU memory (DRAEM at 256 x 256 with batch 8 on a 12 GB GPU)."""
    torch.manual_seed(seed)
    H = Xtr.shape[-1]
    up = (lambda t: t) if size in (None, 0, H) else \
        (lambda t: F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False).clamp(0, 1))
    down = (lambda t: t) if size in (None, 0, H) else (lambda t: F.adaptive_avg_pool2d(t[:, None], (H, H))[:, 0])
    tb = max(1, int(50 * (64 / max(H, size or H)) ** 2))    # test batch by resolution
    rec, dis = ReconstructiveSubNetwork().to(device), DiscriminativeSubNetwork().to(device)
    opt = torch.optim.Adam(list(rec.parameters()) + list(dis.parameters()), 1e-4)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(0.8 * steps), int(0.9 * steps)], gamma=0.2)  # as its code
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    rec.train(); dis.train()
    for _ in range(steps):
        x = up(Xtr[torch.randint(len(Xtr), (batch,), generator=g)])
        xa, m = draem_batch(x, dtd, g)
        x, xa, m = x.to(device), xa.to(device), m.to(device)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            r = rec(xa)
            seg = dis(torch.cat([r, xa], 1))
        r, seg = r.float(), seg.float()
        loss = F.mse_loss(r, x) + ssim_loss(r, x) + focal_loss(seg, m)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    t_train = time.time() - t0
    rec.eval(); dis.eval()
    t1 = time.time()
    with torch.no_grad():
        # log-odds of the anomaly class: the same ranking as the softmax probability, without float32 ties at 1.0
        s = torch.cat([down((lambda o: o[:, 1] - o[:, 0])(dis(torch.cat([rec(xb), xb], 1)))).float().cpu()
                       for xb in (up(Xte[i:i + tb].to(device)) for i in range(0, len(Xte), tb))])
    n = sum(p.numel() for p in rec.parameters()) + sum(p.numel() for p in dis.parameters())
    return s, t_train, (time.time() - t1) / len(Xte), n, (rec, dis)


# ------------------------------------------------------------------ Deep-RX
class ConvVAE(nn.Module):
    def __init__(self, c=3, w=16, d=8):
        super().__init__()
        from cnrx.controls import _double_conv
        self.enc = nn.ModuleList([_double_conv(c, w), _double_conv(w, 2 * w), _double_conv(2 * w, 4 * w)])
        self.mu, self.logvar = nn.Conv2d(4 * w, d, 1), nn.Conv2d(4 * w, d, 1)
        self.dec_in = nn.Conv2d(d, 4 * w, 1)
        self.dec = nn.ModuleList([_double_conv(4 * w, 2 * w), _double_conv(2 * w, w)])
        self.out = nn.Conv2d(w, c, 3, padding=1)

    def encode(self, x):
        h = x
        for i, b in enumerate(self.enc):
            h = b(h if i == 0 else F.max_pool2d(h, 2))
        return self.mu(h), self.logvar(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        h = self.dec_in(z)
        for b in self.dec:
            h = b(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False))
        return self.out(h), mu, logvar


def deeprx(Xtr, Xte, seed, device, steps, batch=8):
    torch.manual_seed(seed)
    m = ConvVAE(Xtr.shape[1]).to(device)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    m.train()
    for _ in range(steps):
        x = Xtr[torch.randint(len(Xtr), (batch,), generator=g)].to(device)
        r, mu, logvar = m(x)
        rec = ((r - x) ** 2).flatten(1).sum(1).mean()
        kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp())).flatten(1).sum(1).mean()
        loss = (rec + kl) / x[0].numel()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        eb = max(1, int(100 * (64 / Xtr.shape[-1]) ** 2))                       # batch by resolution
        Z = torch.cat([m.encode(Xtr[i:i + eb].to(device))[0] for i in range(0, len(Xtr), eb)])
        d = Z.shape[1]
        Zf = Z.permute(0, 2, 3, 1).reshape(-1, d)
        mu0 = Zf.mean(0)
        C = (Zf - mu0).T @ (Zf - mu0) / len(Zf)
        Cinv = torch.linalg.inv(C + 1e-3 * C.trace() / d * torch.eye(d, device=device))
    t_train = time.time() - t0
    t1 = time.time()
    out = []
    with torch.no_grad():
        tb = max(1, int(50 * (64 / Xte.shape[-1]) ** 2))
        for i in range(0, len(Xte), tb):
            xb = Xte[i:i + tb].to(device)
            z = m.encode(xb)[0].permute(0, 2, 3, 1) - mu0
            u = ((z @ Cinv) * z).sum(-1)
            out.append(F.interpolate(u[:, None], size=xb.shape[2:], mode="bilinear", align_corners=False)[:, 0].cpu())
    return (torch.cat(out), t_train, (time.time() - t1) / len(Xte), sum(p.numel() for p in m.parameters()),
            (m, mu0, Cinv))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--materials", nargs="+", default=["all"])
    ap.add_argument("--methods", nargs="+", default=["padim", "draem", "deeprx"], choices=["padim", "patchcore", "draem", "deeprx"])
    ap.add_argument("--coreset-max", type=int, default=16384, help="PatchCore: at most this many bank patches")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--dtd", default="../Data/External/DTD")
    ap.add_argument("--no-pretrained", action="store_true", help="smoke tests only: random ResNet-18 weights")
    ap.add_argument("--noise-textures", action="store_true", help="smoke tests only: Perlin textures instead of DTD")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--prepare", action="store_true", help="only download DTD and the ResNet-18 weights, then exit")
    ap.add_argument("--draem-size", type=int, default=0,
                    help="train and test DRAEM at this size (256 as in its paper): crops are upsampled, scores averaged "
                         "back to the crop size. 0 = the crop size. Results are named 'DRAEM <size>px'")
    ap.add_argument("--clean", action="store_true",
                    help="one-class setting of PaDiM and DRAEM: train only on the training crops without anomaly "
                         "pixels. Results are named '<method> clean'")
    ap.add_argument("--draem-epochs", type=int, default=0,
                    help="train DRAEM for this many epochs over the training crops (700 in its paper) instead of "
                         "--steps. Results are named 'DRAEM ... <E>ep'")
    ap.add_argument("--no-save-draem", action="store_true",
                    help="do not save the DRAEM weights (float16, about 190 MB per model)")
    ap.add_argument("--fill-weights", action="store_true",
                    help="retrain finished DRAEM and Deep-RX models without saved weights (same seed); the reported "
                         "result is kept and the weights and the AUPRC of the rerun are added")
    a = ap.parse_args()
    from cnrx.gpu import limit_gpu_memory
    limit_gpu_memory(a.device)
    if a.prepare:
        load_dtd(Path(a.dtd))
        if a.draem_size:
            load_dtd(Path(a.dtd), size=a.draem_size)
        PaDiMFeatures(True)
        PatchCoreFeatures(True)
        print("DTD, ResNet-18 and Wide-ResNet-50-2 weights ready")
        return
    if a.threads:
        torch.set_num_threads(a.threads)
    sets = Path(a.sets)
    mats = [m for m in MATERIALS if (sets / m / "test.pt").exists()] if a.materials == ["all"] else a.materials
    dtds = {}

    def dtd_for(side):                               # DTD textures at the size DRAEM trains at
        if side not in dtds:
            dtds[side] = load_dtd(Path(a.dtd), size=side, noise_fallback=a.noise_textures)
        return dtds[side]
    tag = " (smoke)" if (a.no_pretrained or a.noise_textures) else ""
    dtag = f" {a.draem_size}px" if a.draem_size else ""
    ctag = " clean" if a.clean else ""
    etag = f" {a.draem_epochs}ep" if a.draem_epochs else ""
    for mat in mats:
        Xtr, Xtr_s, Ytr, _ = raw_and_std(sets / mat, "Train")
        if a.clean:                                  # one-class setting: only the training crops without anomalies
            keep = Ytr.flatten(1).sum(1) == 0
            Xtr, Xtr_s = Xtr[keep], Xtr_s[keep]
        Xte, Xte_s, Yte, Kte = raw_and_std(sets / mat, "Test")
        d_steps = a.draem_epochs * math.ceil(len(Xtr) / 8) if a.draem_epochs else a.steps
        for seed in a.seeds:
            path = Path(a.out) / mat / f"results_s{seed}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            res = json.loads(path.read_text()) if path.exists() else {}
            res["chance"] = float(Yte.float().mean())
            common = {"training crops": int(len(Xtr)), "training data": "clean crops only" if a.clean else
                      "all unlabeled crops (with anomalies)"}

            def save(name, s, t_train, t_inf, n, extra=None, wp=None, steps=None):
                key = f"Baseline: {name}{tag} 0%"
                r = evaluate(s, Yte, Kte)
                r.update({"parameters": n, "train seconds": t_train, "inference ms per crop": 1000 * t_inf,
                          "device": a.device, "steps": steps or a.steps, **common})
                r.update(extra or {})
                cur = json.loads(path.read_text()).get(key) if path.exists() else None
                if wp is not None:
                    r["weights"] = str(wp.relative_to(a.out))
                if isinstance(cur, dict) and "AUPRC" in cur:      # --fill-weights: keep the reported result
                    cur.update({"weights": r.get("weights"), "weights rerun AUPRC": r["AUPRC"]})
                    r = cur
                res[key] = r
                write_result(path, key, r, res.get("chance", float(Yte.float().mean())))
                print(f"{mat} s{seed} {name}{tag}: AUPRC {r['AUPRC']:.3f}  AUROC {r['AUROC']:.3f}  "
                      f"({t_train:.0f} s, {1000 * t_inf:.2f} ms/crop)", flush=True)

            def todo(name):
                key = f"Baseline: {name}{tag} 0%"
                if key not in res:
                    return True
                return a.fill_weights and not name.startswith("PaDiM") and not weight_path(a.out, mat, key, seed).exists()

            if "padim" in a.methods and todo("PaDiM" + ctag):
                for name, (s, tf, ti, n) in padim(Xtr, Xte, seed, a.device, not a.no_pretrained).items():
                    save(name + ctag, s, tf, ti, n, {"note": "ResNet-18 ImageNet weights, no training (refit in "
                                                             "about 1 s, nothing saved)"})
            if "patchcore" in a.methods and todo("PatchCore" + ctag):
                s, tf, ti, n, nb = patchcore(Xtr, Xte, seed, a.device, not a.no_pretrained,
                                             coreset_max=a.coreset_max)
                save("PatchCore" + ctag, s, tf, ti, n, {"memory bank patches": nb, "coreset": "10%, at most "
                                                       f"{a.coreset_max}", "note": "Wide-ResNet-50-2 ImageNet "
                                                       "weights, no training, nothing saved"})
            dname = "DRAEM" + dtag + ctag + etag
            if "draem" in a.methods and todo(dname) and not (a.fill_weights and a.no_save_draem):
                args = (Xtr, Xte, seed, a.device, d_steps, dtd_for(a.draem_size or int(Xtr.shape[-1])))
                precision, retry = "float32", False
                try:
                    s, tt, ti, n, (rec, dis) = draem(*args, size=a.draem_size)
                except torch.cuda.OutOfMemoryError:
                    retry = True                     # retried outside the except block, so the memory is freed
                if retry:
                    import gc
                    gc.collect(); torch.cuda.empty_cache()
                    print(f"{mat} s{seed} DRAEM: float32 does not fit into the GPU memory, "
                          "rerun from the start with bfloat16 autocast", flush=True)
                    precision = "bfloat16 autocast (float32 ran out of GPU memory)"
                    s, tt, ti, n, (rec, dis) = draem(*args, size=a.draem_size, amp=True)
                wp = None if a.no_save_draem else save_weights(
                    weight_path(a.out, mat, f"Baseline: {dname}{tag} 0%", seed), "DRAEM",
                    {"size": a.draem_size}, {"rec": rec, "dis": dis}, half=True)
                save(dname, s, tt, ti, n, {"input size": a.draem_size or int(Xtr.shape[-1]),
                                           "lr schedule": "x0.2 at 80% and 90% of the steps", "score": "logit",
                                           "precision": precision,
                                           "epochs": a.draem_epochs or None}, wp=wp, steps=d_steps)
                # free the 97M-parameter networks before the next material: on Windows, a full GPU does not fail
                # but spills into shared system memory (CUDA sysmem fallback), which made later materials many
                # times slower when all materials ran in one process
                del rec, dis, s
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if "deeprx" in a.methods and todo("Deep-RX" + ctag):
                s, tt, ti, n, (vae, mu0, Cinv) = deeprx(Xtr_s, Xte_s, seed, a.device, a.steps)
                wp = save_weights(weight_path(a.out, mat, f"Baseline: Deep-RX{ctag}{tag} 0%", seed), "DeepRX",
                                  {"c": int(Xtr_s.shape[1])}, {"model": vae}, {"mu0": mu0, "Cinv": Cinv})
                save("Deep-RX" + ctag, s, tt, ti, n, wp=wp)

if __name__ == "__main__":
    main()
