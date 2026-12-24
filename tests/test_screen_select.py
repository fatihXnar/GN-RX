import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import screen_select as SS  # noqa: E402


def write(root, n, seed, v):
    p = root / f"seg{n}" / "KSDD2"
    p.mkdir(parents=True, exist_ok=True)
    (p / f"results_s{seed}.json").write_text(json.dumps({"chance": 0.01, "GN-RX x": {"validation AUPRC": v}}))


def test_rule():
    ok, info = SS.decide({"0": [0.5], "53": [0.6]}, {"0": [0.51], "53": [0.61]}, 0.005, 0.01)
    assert ok and abs(info["mean difference"] - 0.01) < 1e-9
    assert not SS.decide({"0": [0.5], "53": [0.6]}, {"0": [0.53], "53": [0.585]}, 0.005, 0.01)[0]   # one loses 0.015
    assert not SS.decide({"0": [0.5]}, {"0": [0.503]}, 0.005, 0.01)[0]                            # gain too small


def test_main_exit_codes(tmp_path, monkeypatch):
    for s, (b, n) in enumerate([(0.50, 0.52), (0.52, 0.54)]):
        write(tmp_path / "base", 0, s, b)
        write(tmp_path / "new", 0, s, n)
    monkeypatch.setattr(sys, "argv", ["x", "--base", str(tmp_path / "base"), "--new", str(tmp_path / "new"),
                                      "--groups", "0", "--out", str(tmp_path / "sel")])
    with pytest.raises(SystemExit) as e:
        SS.main()
    assert e.value.code == 0 and "ADOPTED" in (tmp_path / "sel.md").read_text(encoding="utf-8")


def test_main_image_metric_with_pixel_guard(tmp_path, monkeypatch):
    def w(root, s, px, img):
        p = root / "seg0" / "KSDD2"
        p.mkdir(parents=True, exist_ok=True)
        (p / f"results_s{s}.json").write_text(json.dumps({"chance": 0.01, "GN-RX x": {
            "validation AUPRC": px, "validation image AP": img}}))
    for s in (0, 1):
        w(tmp_path / "base", s, 0.50, 0.90)
        w(tmp_path / "ok", s, 0.50, 0.92)            # image AP +0.02, pixel level
        w(tmp_path / "bad", s, 0.48, 0.95)           # image AP +0.05, pixel -0.02: guard fails
    for new, code in (("ok", 0), ("bad", 3)):
        monkeypatch.setattr(sys, "argv", ["x", "--base", str(tmp_path / "base"), "--new", str(tmp_path / new),
                                          "--groups", "0", "--metric", "validation image AP",
                                          "--guard-metric", "validation AUPRC", "--out", str(tmp_path / new)])
        with pytest.raises(SystemExit) as e:
            SS.main()
        assert e.value.code == code
    r = json.load(open(tmp_path / "bad.json"))
    assert r["guard"]["passed"] is False and abs(r["differences"]["0"] - 0.05) < 1e-9


def test_extra_group_from_any_material(tmp_path, monkeypatch):
    def w(root, sub, s, v):
        p = root / sub
        p.mkdir(parents=True, exist_ok=True)
        (p / f"results_s{s}.json").write_text(json.dumps({"chance": 0.01, "GN-RX x": {"validation AUPRC": v}}))
    for s in (0, 1):
        w(tmp_path / "base" / "seg0", "KSDD2", s, 0.50); w(tmp_path / "new" / "seg0", "KSDD2", s, 0.52)
        for t in ("carpet", "wood"):
            w(tmp_path / "mb", t, s, 0.60); w(tmp_path / "mn", t, s, 0.58)      # extra group loses 0.02
    monkeypatch.setattr(sys, "argv", ["x", "--base", str(tmp_path / "base"), "--new", str(tmp_path / "new"),
                                      "--groups", "0", "--extra-base", str(tmp_path / "mb"), "--extra-new",
                                      str(tmp_path / "mn"), "--extra-label", "mvtec", "--out", str(tmp_path / "sel")])
    with pytest.raises(SystemExit) as e:
        SS.main()
    assert e.value.code == 3                                   # -0.02 on the extra group: not adopted
    r = json.load(open(tmp_path / "sel.json"))
    assert abs(r["differences"]["mvtec"] + 0.02) < 1e-9 and len(r["new"]["mvtec"]) == 4
