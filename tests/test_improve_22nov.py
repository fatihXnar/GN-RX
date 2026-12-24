"""--label-sa (simulated anomalies on the labeled crops, target = real mask +
simulated one), the image-score rules read on the validation images, and the stage plan."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG     # noqa: E402
from test_gnrx import toy   # noqa: E402


def test_image_score_rules():
    s = torch.zeros(3, 4, 4)
    s[0] += 5.0                                          # a bright normal image: high everywhere, no peak
    s[1, 0, 0] = 3.0                                     # a dim image with one standing-out peak
    s[2, 1, 1] = 1.0
    s[2, 3, 3] = float("nan")                            # padding is ignored
    top = TG.image_scores_rule(s, 1, "top")
    med = TG.image_scores_rule(s, 1, "top-median")
    z = TG.image_scores_rule(s, 1, "top-z")
    assert top.tolist() == [5.0, 3.0, 1.0]
    assert med.tolist() == [5.0 - 5.0, 3.0, 1.0]         # the bright image falls behind the peaked ones
    assert float(z[0]) == 0.0 and float(z[1]) > float(z[2]) > 0
    Y = torch.zeros(3, 4, 4, dtype=torch.uint8); Y[1, 0, 0] = 1; Y[2, 1, 1] = 1
    assert TG.image_ap_scores(med, Y) == pytest.approx(1.0) and TG.image_ap_scores(top, Y) < 1.0


def fake_bank(size, n=12):
    g = torch.Generator().manual_seed(0)
    M = torch.zeros(n, size, size, dtype=torch.bool)
    M[:, 2:6, 3:9] = True
    M[::3] = False                                       # some empty masks, as DRAEM draws
    return M, torch.randint(0, 256, (n, 3, size, size), generator=g, dtype=torch.uint8), torch.full((n,), 0.3)


def test_label_sa_end_to_end_packed(tmp_path, monkeypatch):
    """--label-sa runs packed, names its results, and changes the trained model; the single path refuses it."""
    X, Y, K = toy(n=16)
    d = tmp_path / "sets" / "T"
    d.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        torch.save({"X": X, "Y": Y, "K": K, "train_mean": torch.zeros(3), "train_std": torch.ones(3)}, d / f"{split}.pt")
    import train_packed as TP
    monkeypatch.setattr(TP, "make_bank", lambda dtd, size, **k: fake_bank(size))
    monkeypatch.setenv("GNRX_DEVICE", "cpu")
    common = ["train_gnrx.py", "--sets", str(tmp_path / "sets"), "--materials", "T", "--seeds", "0", "--steps", "6",
              "--fraction", "0.5", "--head-mode", "center", "--trim", "0.9", "--d", "4", "--threads", "1",
              "--pack", "8", "--save-weights"]
    res = {}
    for out, extra in (("ref", []), ("lsa", ["--label-sa", "1.0"])):
        monkeypatch.setattr(sys, "argv", common + ["--out", str(tmp_path / out)] + extra)
        TG.main()
        r = json.loads((tmp_path / out / "T" / "results_s0.json").read_text(encoding="utf-8"))
        res[out] = next((k, v) for k, v in r.items() if k != "chance")
    assert " lsa1" in res["lsa"][0] and " lsa" not in res["ref"][0]
    w = {o: torch.load(next((tmp_path / o / "T").rglob("*.pt")), weights_only=False)["state"] for o in res}
    assert any(not torch.equal(w["ref"][k], w["lsa"][k]) for k in w["ref"] if w["ref"][k].is_floating_point())
    monkeypatch.setattr(sys, "argv", common[:-3] + ["--out", str(tmp_path / "x"), "--label-sa", "0.5"])
    with pytest.raises(SystemExit):
        TG.main()


def test_label_sa_with_mixed_supervision(tmp_path, monkeypatch):
    """--label-sa with --mixed (padded KolektorSDD2-like images): runs packed, names its results, changes the model;
    --label-sa with --mixed-sa is refused."""
    import train_packed as TP
    g = torch.Generator().manual_seed(0)
    n, H, W = 12, 32, 48
    X = torch.rand(n, 4, H, W, generator=g)
    X[:, 3] = 0; X[:, 3, :, 4:44] = 1                      # the valid channel
    Y = torch.zeros(n, H, W, dtype=torch.uint8); Y[::2, 8:14, 10:20] = 1; Y[:, :, :4] = 0; Y[:, :, 44:] = 0
    d = tmp_path / "sets" / "K"
    d.mkdir(parents=True)
    seg = {0: torch.zeros(n, dtype=torch.bool)}
    for split in ("train", "validation", "test"):
        torch.save({"X": X, "Y": Y, "K": torch.zeros_like(Y), "train_mean": torch.zeros(4), "train_std": torch.ones(4),
                    "seg": seg, "valid_channel": True}, d / f"{split}.pt")
    monkeypatch.setattr(TP, "make_bank", lambda dtd, size, **k: fake_bank(size))
    monkeypatch.setenv("GNRX_DEVICE", "cpu")
    common = ["train_gnrx.py", "--sets", str(tmp_path / "sets"), "--materials", "K", "--seeds", "0", "--steps", "4",
              "--head-mode", "center", "--trim", "0.9", "--d", "4", "--threads", "1", "--pack", "2", "--mixed",
              "--seg-split", "0", "--save-weights"]
    res = {}
    for out, extra in (("ref", []), ("lsa", ["--label-sa", "1.0"])):
        monkeypatch.setattr(sys, "argv", common + ["--out", str(tmp_path / out)] + extra)
        TG.main()
        r = json.loads((tmp_path / out / "K" / "results_s0.json").read_text(encoding="utf-8"))
        res[out] = next(k for k in r if k != "chance")
    assert " lsa1" in res["lsa"]
    w = {o: torch.load(next((tmp_path / o / "K").rglob("*.pt")), weights_only=False)["state"] for o in res}
    assert any(not torch.equal(w["ref"][k], w["lsa"][k]) for k in w["ref"] if w["ref"][k].is_floating_point())
    monkeypatch.setattr(sys, "argv", common + ["--out", str(tmp_path / "x"), "--label-sa", "0.5", "--mixed-sa", "0.5"])
    with pytest.raises(SystemExit):
        TG.main()
