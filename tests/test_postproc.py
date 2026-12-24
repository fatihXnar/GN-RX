"""Map smoothing and seed ensembles of saved models (scripts/postproc_eval.py) and the warm start of train_gnrx.py
(--init), on small fake KolektorSDD sets (25 Nov 2026)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import postproc_eval as PE  # noqa: E402
import train_gnrx as TG  # noqa: E402
from test_ksdd import fake_source  # noqa: E402

FROZEN = ["--final", "--mixed", "--refine", "headg", "--pyramid", "3", "--dilate", "--img-topk", "256"]


def frozen_args():
    a = TG.finish_args(TG.build_parser(False).parse_args(TG.expand_presets(FROZEN)))
    a.valid_channel = True
    return a


def make_sets(tmp_path) -> Path:
    src, spl = fake_source(tmp_path)
    sets = tmp_path / "sets"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_ksdd_sets.py"), "--src", str(src), "--splits", str(spl),
                        "--out", str(sets), "--size", "48", "88"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-1500:]
    return sets


def train(monkeypatch, sets, out, seeds=("0", "1"), extra=()):
    monkeypatch.setenv("GNRX_DEVICE", "cpu")
    monkeypatch.setattr(sys, "argv", ["train_gnrx.py", *FROZEN, "--steps", "3", "--pack", "1", "--sets", str(sets),
                                      "--materials", "KSDD", "--seeds", *seeds, "--seg-split", "5", "--out", str(out),
                                      "--workers", "1", "--threads", "1", "--save-weights", *extra])
    TG.main()


def test_blur_and_choice():
    s = torch.randn(3, 12, 16)
    assert torch.equal(PE.blur(s, 0, "cpu"), s)
    b = PE.blur(s, 2, "cpu")
    assert b.shape == s.shape and float(b.std()) < float(s.std())
    c = torch.full((2, 10, 10), 3.0)
    assert torch.allclose(PE.blur(c, 4, "cpu"), c)                  # a constant map stays constant (reflected borders)
    m = TG.smooth_maps(torch.empty(2, 10, 12, device="meta"), 2)    # the kernel follows the maps to their device
    assert m.device.type == "meta" and m.shape == (2, 10, 12)
    S = {"0": {"0": {"single": {"pixel AUPRC": 0.5}}, "2": {"single": {"pixel AUPRC": 0.6}},
               "4": {"single": {"pixel AUPRC": 0.6}}},
         "5": {"0": {"single": {"pixel AUPRC": 0.7}}, "2": {"single": {"pixel AUPRC": 0.7}},
               "4": {"single": {"pixel AUPRC": 0.7}}}}
    assert PE.choose(S, [0, 2, 4]) == 2                              # tie of 2 and 4: the smaller sigma


def test_select_and_apply(tmp_path, monkeypatch):
    sets = make_sets(tmp_path)
    train(monkeypatch, sets / "fold0", tmp_path / "g" / "seg5")
    sel = tmp_path / "sel.json"
    monkeypatch.setattr(sys, "argv", ["postproc_eval.py", "select", "--target-dir", str(sets / "fold0" / "KSDD"),
                                      "--weights", str(tmp_path / "g" / "seg{n}" / "KSDD" / "weights" / "*.pt"),
                                      "--groups", "5", "--sigmas", "0", "1", "2", "--out", str(sel), "--device", "cpu"])
    PE.main()
    R = json.loads(sel.read_text(encoding="utf-8"))
    assert R["split"] == "validation" and R["sigma*"] in (0, 1, 2) and sel.with_suffix(".md").exists()
    assert len(R["results"]["5"]["-"]["models"]) == 2 and len(R["results"]["5"]["-"]["single"]["1"]) == 2
    out = tmp_path / "app.json"
    monkeypatch.setattr(sys, "argv", ["postproc_eval.py", "apply", "--sigma", "2", "--target-dir",
                                      str(sets / "fold{t}" / "KSDD"), "--targets", "0", "1",
                                      "--weights", str(tmp_path / "g" / "seg{n}" / "KSDD" / "weights" / "*.pt"),
                                      "--groups", "5", "--out", str(out), "--device", "cpu"])
    PE.main()
    A = json.loads(out.read_text(encoding="utf-8"))
    assert A["split"] == "test" and set(A["summary"]["5"]) == {"0", "2"}
    assert set(A["results"]["5"]) == {"0", "1"}                      # both targets, each on its own
    per_t = [PE.mean_rows(A["results"]["5"][t]["single"]["0"]) for t in ("0", "1")]
    m = A["summary"]["5"]["0"]["single"]
    assert abs(m["pixel AUPRC"] - (per_t[0]["pixel AUPRC"] + per_t[1]["pixel AUPRC"]) / 2) < 1e-9
    for t in ("0", "1"):                                             # the frozen row is the stored test result
        T = PE.load_split(str(sets / f"fold{t}" / "KSDD"), "test")
        for p, r in zip(A["results"]["5"][t]["models"], A["results"]["5"][t]["single"]["0"]):
            net = TG.load_weights(p, "cpu")
            s = PE.logit_maps(net, T["X"], "cpu")
            assert abs(PE.score(s, T)["pixel AUPRC"] - r["pixel AUPRC"]) < 1e-9
    assert "ensemble + sigma=2" in out.with_suffix(".md").read_text(encoding="utf-8")


def test_ensemble_of_one_model_is_the_model(tmp_path, monkeypatch):
    sets = make_sets(tmp_path)
    train(monkeypatch, sets / "fold0", tmp_path / "g" / "seg5", seeds=("0",))
    out = tmp_path / "one.json"
    monkeypatch.setattr(sys, "argv", ["postproc_eval.py", "apply", "--sigma", "1", "--target-dir",
                                      str(sets / "fold0" / "KSDD"), "--weights",
                                      str(tmp_path / "g" / "seg{n}" / "KSDD" / "weights" / "*.pt"),
                                      "--groups", "5", "--out", str(out), "--device", "cpu"])
    PE.main()
    S = json.loads(out.read_text(encoding="utf-8"))["summary"]["5"]["1"]
    for k in PE.METRICS:
        assert abs(S["single"][k] - S["ensemble"][k]) < 1e-9


def test_ens_subsets():
    assert PE.ens_subsets(5, 4) == [(0, 1, 2, 3), (0, 1, 2, 4), (0, 1, 3, 4), (0, 2, 3, 4), (1, 2, 3, 4)]
    assert len(PE.ens_subsets(10, 4, 10)) == 10 and PE.ens_subsets(10, 4, 10) == PE.ens_subsets(10, 4, 10)


def test_ens_size_is_the_mean_over_subsets(tmp_path, monkeypatch):
    sets = make_sets(tmp_path)
    train(monkeypatch, sets / "fold0", tmp_path / "g" / "seg5", seeds=("0", "1", "2"))
    out = tmp_path / "e2.json"
    w = str(tmp_path / "g" / "seg{n}" / "KSDD" / "weights" / "*.pt")
    monkeypatch.setattr(sys, "argv", ["postproc_eval.py", "apply", "--sigma", "0", "--target-dir",
                                      str(sets / "fold0" / "KSDD"), "--weights", w, "--groups", "5", "--ens-size", "2",
                                      "--out", str(out), "--device", "cpu"])
    PE.main()
    R = json.loads(out.read_text(encoding="utf-8"))
    T = PE.load_split(str(sets / "fold0" / "KSDD"), "test")
    maps = [PE.logit_maps(TG.load_weights(p, "cpu"), T["X"], "cpu") for p in R["results"]["5"]["-"]["models"]]
    want = PE.mean_rows([PE.score((maps[i] + maps[j]) / 2, T) for i, j in ((0, 1), (0, 2), (1, 2))])
    got = R["summary"]["5"]["0"]["ensemble"]
    for k in PE.METRICS:
        assert abs(got[k] - want[k]) < 2e-3, k                       # float16 storage of the maps


def test_init_from_rgb_to_gray(tmp_path):
    a = frozen_args()
    torch.manual_seed(0)
    rgb = TG.build(4, a, 0)
    with torch.no_grad():
        for p in rgb.parameters():
            p.add_(0.1 * torch.randn_like(p))
    p = tmp_path / "rgb.pt"
    torch.save({"kind": "gnrx", "name": "x", "material": "KSDD2", "seed": 0, "channels": 4,
                "args": {k: v for k, v in vars(a).items() if isinstance(v, (int, float, str, bool, list))},
                "state": {k: v.detach().cpu() for k, v in rgb.state_dict().items()}}, p)
    gray = TG.build(2, a, 0)
    info = TG.init_from(gray, str(p))
    assert info["mapped"] == ["m.blocks.0.0.weight"]
    src = dict(rgb.named_parameters())
    for k, v in gray.named_parameters():
        if k != "m.blocks.0.0.weight":
            assert torch.equal(v, src[k]), k
    x = torch.randn(2, 1, 16, 16)                                    # the same response to a gray image
    conv_r, conv_g = rgb.m.blocks[0][0], gray.m.blocks[0][0]
    assert torch.allclose(conv_g(x), conv_r(x.repeat(1, 3, 1, 1)), atol=1e-5)
    assert not bool(gray.m.ready)                                    # the reference statistics start anew
    bad = TG.build(2, argparse.Namespace(**(vars(a) | {"width": 16})), 0)
    try:
        TG.init_from(bad, str(p))
        raise AssertionError("a model of other options must be refused")
    except SystemExit:
        pass


def test_init_option_trains_from_the_weights(tmp_path, monkeypatch):
    sets = make_sets(tmp_path)
    train(monkeypatch, sets / "fold0", tmp_path / "src", seeds=("0",))
    w = next((tmp_path / "src" / "KSDD" / "weights").glob("*_s0.pt"))
    tmpl = str(w).replace("_s0.pt", "_s{seed}.pt")
    train(monkeypatch, sets / "fold1", tmp_path / "warm", seeds=("0",), extra=("--init", tmpl))
    R = json.loads((tmp_path / "warm" / "KSDD" / "results_s0.json").read_text(encoding="utf-8"))
    name = next(k for k in R if k.startswith("GN-RX"))
    assert name.endswith("100%") and " init" in name and R[name]["init"]["init"] == str(w)
    assert R[name]["init"]["mapped"] == []                           # gray to gray: every shape matches


def test_init_from_gray_to_rgb(tmp_path):
    a = frozen_args()
    torch.manual_seed(1)
    gray = TG.build(2, a, 0)                                          # 1 image channel + the valid channel
    with torch.no_grad():
        for p in gray.parameters():
            p.add_(0.1 * torch.randn_like(p))
    p = tmp_path / "gray.pt"
    torch.save({"kind": "gnrx", "name": "x", "material": "KSDD", "seed": 0, "channels": 2,
                "args": {k: v for k, v in vars(a).items() if isinstance(v, (int, float, str, bool, list))},
                "state": {k: v.detach().cpu() for k, v in gray.state_dict().items()}}, p)
    rgb = TG.build(4, a, 0)
    info = TG.init_from(rgb, str(p))
    assert info["mapped"] == ["m.blocks.0.0.weight"]
    x = torch.randn(2, 3, 16, 16)                                     # RGB: the gray response to the channel mean
    conv_r, conv_g = rgb.m.blocks[0][0], gray.m.blocks[0][0]
    assert torch.allclose(conv_r(x), conv_g(x.mean(1, keepdim=True)), atol=1e-5)
