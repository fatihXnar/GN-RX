"""CFAR thresholding of anomaly maps: binary masks at a constant false-alarm rate.

Two ways to set the threshold of a score map, both without any anomalous example:

* empirical CFAR (`empirical_threshold`): the threshold that a share alpha of the pixels of defect-free CALIBRATION
  images exceeds. The calibration images must be unseen by the scored model (not in its training data). The same rule,
  the same calibration images and the same alpha serve every detector, whatever the scale of its scores.
* analytic CFAR (`chi2_threshold`): classical RX. With a Gaussian background, the squared Mahalanobis distance of a
  background pixel follows a chi-square law with `dof` degrees of freedom, so u = d^2 / D (the RX score of GN-RX,
  divided by the dimension D) exceeds chi2.isf(alpha, dof) / D with probability alpha. No calibration data; exact only
  for a Gaussian background.

An image is called defective when the largest connected region (8-connectivity) of its binary mask exceeds an area
set the same way at the image level: the share beta of the calibration images whose largest region is larger
(`area_threshold`). The measures of a binary mask against the ground truth are pooled over all real pixels of a split
(`mask_measures`).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import ndimage

EIGHT = np.ones((3, 3), dtype=bool)


def empirical_threshold(normal: torch.Tensor, alpha: float) -> float:
    """The threshold t with at most a share alpha of the values `normal` above it: the (k+1)-th largest value,
    k = floor(alpha n) (so at most k values are strictly larger). normal: any shape, float."""
    v = normal.flatten().double()
    n = v.numel()
    if n == 0:
        raise ValueError("no calibration values")
    k = int(math.floor(alpha * n))
    if k >= n:
        return float(v.min()) - 1.0
    return float(torch.kthvalue(v, n - k).values)          # the (n - k)-th smallest = the (k + 1)-th largest


def chi2_threshold(alpha: float, dof: int, D: int) -> float:
    """The RX threshold on u = d^2 / D for a false-alarm rate alpha under a Gaussian background with dof degrees of
    freedom (d^2 ~ chi-square(dof))."""
    from scipy.stats import chi2
    return float(chi2.isf(alpha, dof)) / D


def largest_region(mask: np.ndarray) -> int:
    """Area (pixels) of the largest 8-connected region of a 2-D boolean mask (0 if empty)."""
    if not mask.any():
        return 0
    lab, n = ndimage.label(mask, structure=EIGHT)
    return int(np.bincount(lab.ravel())[1:].max()) if n else 0


def largest_regions(maps: torch.Tensor, t: float, valid: torch.Tensor | None = None) -> np.ndarray:
    """Largest region area per image of the masks maps > t (n, H, W), real pixels only when valid is given."""
    m = (maps > t)
    if valid is not None:
        m = m & valid
    m = m.numpy()
    return np.array([largest_region(x) for x in m], dtype=np.int64)


def area_threshold(normal_areas: np.ndarray, beta: float) -> int:
    """The area A with at most a share beta of the calibration images having a largest region larger than A
    (an image is flagged when its largest region > A)."""
    return int(round(empirical_threshold(torch.as_tensor(normal_areas, dtype=torch.float64), beta)))


def mask_measures(maps: torch.Tensor, Y: torch.Tensor, t: float, valid: torch.Tensor | None = None) -> dict:
    """Binary mask maps > t against the ground truth Y (n, H, W), pooled over the real pixels of all images:
    the false-alarm rate on the defect-free pixels of all images and of the defect-free images alone, recall,
    precision, F1 and IoU of the defect pixels."""
    y = Y.bool()
    v = torch.ones_like(y) if valid is None else valid.bool()
    m = (maps > t) & v
    neg, pos = v & ~y, v & y
    tp = int((m & pos).sum()); fp = int((m & neg).sum()); fn = int((~m & pos).sum())
    clean = ~y.flatten(1).any(1)
    negc = neg[clean]
    r = {"pixel FAR": fp / max(int(neg.sum()), 1),
         "pixel FAR, defect-free images": (int((m[clean] & negc).sum()) / max(int(negc.sum()), 1)) if clean.any()
         else float("nan"),
         "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1) if tp + fp else float("nan"),
         "IoU": tp / max(tp + fp + fn, 1)}
    p, q = r["precision"], r["recall"]
    r["F1"] = 2 * p * q / (p + q) if (tp and p + q > 0) else 0.0
    return r


def image_measures(areas: np.ndarray, Y: torch.Tensor, A: int) -> dict:
    """Image decisions largest region > A against the image labels (any defect pixel): the image false-alarm rate
    on the defect-free images and the detection rate on the defective ones."""
    lab = Y.bool().flatten(1).any(1).numpy()
    flag = areas > A
    return {"image FAR": float(flag[~lab].mean()) if (~lab).any() else float("nan"),
            "image detection": float(flag[lab].mean()) if lab.any() else float("nan"),
            "area threshold": int(A)}


def cfar_report(cal_maps: torch.Tensor, test_maps: torch.Tensor, Y: torch.Tensor, alphas, beta: float,
                cal_valid: torch.Tensor | None = None, test_valid: torch.Tensor | None = None) -> dict:
    """For each alpha: the empirical threshold from the real pixels of the calibration maps (defect-free images
    unseen by the model), the area threshold from the same images at the image false-alarm share beta, and the
    measures of the test maps. {alpha: {...}}"""
    out = {}
    cal = cal_maps if cal_valid is None else cal_maps[cal_valid.bool()]
    for a in alphas:
        t = empirical_threshold(cal, a)
        A = area_threshold(largest_regions(cal_maps, t, cal_valid), beta)
        r = {"threshold": t, **mask_measures(test_maps, Y, t, test_valid)}
        r.update(image_measures(largest_regions(test_maps, t, test_valid), Y, A))
        out[str(a)] = r
    return out
