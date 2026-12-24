"""KolektorSDD: the set builder on a small fake copy of the dataset and
its split files, GN-RX trained on the one-channel (grayscale) sets with mixed supervision, and the baselines that read
these sets (PW, the zero-label detectors, EfficientAD-S) with the gray channel."""
from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import make_ksdd_sets as MK   # noqa: E402

N_ITEMS, PARTS, H, W = 12, 3, 80, 40


def fake_source(root: Path) -> tuple[Path, Path]:
    """12 items of 3 gray images (40 x 78-80 pixels); one image of every other item has a defect."""
    g = np.random.default_rng(0)
    src, spl = root / "src", root / "splits"
    for i in range(1, N_ITEMS + 1):
        d = src / f"kos{i:02d}"
        d.mkdir(parents=True)
        for p in range(PARTS):
            h = H - (i % 3)
            img = (120 + 30 * g.standard_normal((h, W))).clip(0, 255).astype(np.uint8)
            m = np.zeros((h, W), np.uint8)
            if i % 2 == 0 and p == 1:
                img[20:30, 10:14] = 250
                m[20:30, 10:14] = 255
            Image.fromarray(img).save(d / f"Part{p}.jpg")
            Image.fromarray(m).save(d / f"Part{p}_label.bmp")
    spl.mkdir()
    items = [f"kos{i:02d}" for i in range(1, N_ITEMS + 1)]
    folds = [items[k::3] for k in range(3)]
    for n in MK.SEG:
        tr, te = [], []
        for f in range(3):
            train = [it for k in range(3) if k != f for it in folds[k]]
            pos = [it for it in train if int(it[3:]) % 2 == 0]
            seg = set(pos[:min(n, len(pos))]) if n < 33 else set(pos)
            tr.append([(it, it in seg) for it in reversed(train)])          # order as in the files: not sorted
            te.append([(it, False) for it in folds[f]])
        pickle.dump((tr, te), open(spl / f"split_33_{n}.pyb", "wb"))
    return src, spl


@pytest.fixture(scope="module")
def sets(tmp_path_factory):
    root = tmp_path_factory.mktemp("ksdd")
    src, spl = fake_source(root)
    out = root / "sets"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_ksdd_sets.py"), "--src", str(src), "--splits", str(spl),
                        "--out", str(out), "--size", "48", "88"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    return out


def test_sets(sets):
    info = json.loads((sets / "info.json").read_text(encoding="utf-8"))
    names = []
    for f in range(3):
        tr = torch.load(sets / f"fold{f}" / "KSDD" / "train.pt", weights_only=False)
        te = torch.load(sets / f"fold{f}" / "KSDD" / "test.pt", weights_only=False)
        assert tr["X"].shape[1:] == (2, 88, 48) and tr["X"].dtype == torch.uint8 and te["X"].shape[1:] == (2, 88, 48)
        assert not set(tr["names"]) & set(te["names"])
        names += te["names"]
        v = tr["X"][:, 1].bool()
        assert int(v[0].sum()) == W * int(tr["sizes"][0, 1]) and not bool(tr["Y"][~v].any())
        pos = tr["Y"].flatten(1).bool().any(1)
        assert bool(tr["seg"][0][~pos].all()) and not bool(tr["seg"][0][pos].any())         # N = 0: image labels only
        assert bool(tr["seg"][33].all())
        assert int((tr["seg"][5] & pos).sum()) == info[f"fold{f}"]["masked defective images per N"]["5"] == min(5, int(pos.sum()))
        assert float(tr["train_std"][1]) == 1.0 and float(tr["train_mean"][1]) == 0.0
    assert sorted(names) == sorted(f"kos{i:02d}_Part{p}" for i in range(1, N_ITEMS + 1) for p in range(PARTS))


def test_gnrx_trains_on_gray_sets(sets, tmp_path, monkeypatch):
    import train_gnrx as TG
    monkeypatch.setenv("GNRX_DEVICE", "cpu")
    monkeypatch.setattr(sys, "argv", ["train_gnrx.py", "--final", "--mixed", "--refine", "headg", "--pyramid", "3",
                                      "--dilate", "--img-topk", "256", "--steps", "3", "--pack", "1",
                                      "--sets", str(sets / "fold0"), "--materials", "KSDD", "--seeds", "0",
                                      "--seg-split", "5", "--out", str(tmp_path / "o"), "--workers", "1", "--threads", "1"])
    TG.main()
    d = json.loads((tmp_path / "o" / "KSDD" / "results_s0.json").read_text(encoding="utf-8"))
    r = next(v for k, v in d.items() if k != "chance")
    assert 0 <= r["AUPRC"] <= 1 and "image AP by k" in r


def test_baselines_read_gray_sets(sets, tmp_path):
    import ksdd2_zero as KZ
    X, V, Y = KZ.load(sets / "fold0", "test", material="KSDD")
    assert X.shape[1] == 3 and torch.equal(X[:, 0], X[:, 2]) and float(X.max()) <= 1.0
    import pw_ksdd2 as PK
    Xp, Vp, Yp, seg = PK.load(sets / "fold0", "train", material="KSDD")
    assert Xp.shape[1] == 1 and 33 in seg
    r = subprocess.run([sys.executable, str(ROOT / "scripts/pw_ksdd2.py"), "--sets", str(sets / "fold0"), "--material",
                        "KSDD", "--out", str(tmp_path / "pw"), "--splits", "5", "--seeds", "0", "--steps", "3",
                        "--device", "cpu", "--models", "PW S"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    R = json.loads((tmp_path / "pw" / "seg5" / "KSDD" / "results_s0.json").read_text(encoding="utf-8"))
    assert R["Baseline: PW S N=5"]["parameters"] < 76369                    # one input channel
    r = subprocess.run([sys.executable, str(ROOT / "scripts/ksdd2_zero.py"), "--sets", str(sets / "fold0"), "--material",
                        "KSDD", "--out", str(tmp_path / "z"), "--seeds", "0", "--smoke", "--net-size", "64", "32",
                        "--device", "cpu"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "Baseline: PatchCore 0%" in json.loads((tmp_path / "z" / "KSDD" / "results_s0.json").read_text(encoding="utf-8"))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/efficientad.py"), "--data", "ksdd2", "--material", "KSDD",
                        "--sets", str(sets / "fold0"), "--out", str(tmp_path / "e"), "--seeds", "0", "--smoke", "--tiles",
                        "--device", "cpu"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "Baseline: EfficientAD-S tiles 0%" in json.loads((tmp_path / "e" / "KSDD" / "results_s0.json").read_text(encoding="utf-8"))


def test_hsi_pretrained_smoke(tmp_path):
    """hsi_pretrained.py (24 Nov): a fake scene of 30 bands, its first three principal components in [0, 1], and the
    three detectors with random backbones."""
    import scipy.io as sio
    import hsi_pretrained as HP
    g = np.random.default_rng(0)
    cube = g.standard_normal((40, 44, 30)) @ g.standard_normal((30, 30))
    m = np.zeros((40, 44), np.uint8); m[10:13, 20:23] = 1
    cube[10:13, 20:23] += 8.0
    (tmp_path / "ABU").mkdir()
    sio.savemat(tmp_path / "ABU" / "abu-test-1.mat", {"data": cube, "map": m})
    x = HP.pca3(cube)
    assert x.shape == (3, 40, 44) and float(x.min()) >= 0 and float(x.max()) <= 1
    r = subprocess.run([sys.executable, str(ROOT / "scripts/hsi_pretrained.py"), "--data", str(tmp_path), "--out",
                        str(tmp_path / "o"), "--seeds", "0", "--crops", "6", "--crop", "24", "--smoke", "--device", "cpu"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    R = json.loads((tmp_path / "o" / "ABU__abu-test-1.json").read_text(encoding="utf-8"))
    assert set(R) == {"padim s0", "patchcore s0", "effad s0"} and all(0 <= v["AUROC"] <= 1 for v in R.values())
    assert (tmp_path / "o" / "summary.md").exists()
