"""The final KolektorSDD2 runs (scripts/ksdd2_final.py) and the batch-1 timing of
GN-RX on a KolektorSDD2 image (scripts/time_ksdd2.py). No data files are needed."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import ksdd2_final as KF  # noqa: E402
import time_ksdd2 as TK   # noqa: E402


def test_final_commands():
    cmds = KF.commands("--mixed --refine head0 --pack 2", "../Data/Suite/real_full", "runs/f")
    assert len(cmds) == 5
    for n, cmd in zip(KF.SPLITS, cmds):
        assert cmd[1:3] == ["scripts/train_gnrx.py", "--final"]
        assert cmd[cmd.index("--seg-split") + 1] == str(n) and cmd[cmd.index("--out") + 1] == f"runs/f/seg{n}"
        i = cmd.index("--seeds")
        assert cmd[i + 1:i + 6] == ["0", "1", "2", "3", "4"] and cmd[i + 6].startswith("--")
        assert "--save-weights" in cmd and cmd[cmd.index("--sets") + 1] == "../Data/Suite/real_full"
    for bad in ("--mixed --seg-split 16", "--mixed --seeds 0", "--mixed --crop 248", "--refine head0",
                "--mixed --steps 0"):
        with pytest.raises(SystemExit):
            KF.commands(bad, "s", "o")


def test_final_table(tmp_path):
    for n in (0, 16):
        for sd in (0, 1, 2):
            p = tmp_path / f"seg{n}" / "KSDD2" / f"results_s{sd}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"chance": 0.01, "GN-RX x": {
                "AUPRC": 0.4 + 0.01 * sd + n / 1000, "parameters": 19163, "numeric": {"gate": True},
                "image AP by k": {"1": 0.5, "16": 0.8 + 0.01 * sd}}}))
    txt, R = KF.table(str(tmp_path), 16)
    assert R[0]["seeds"] == 3 and abs(sum(R[0]["image AP"]) / 3 - 0.81) < 1e-12
    assert "| 0 | 3 | 0.410 (0.400 - 0.420) | 0.810 (0.800 - 0.820) | 19,163 | 3/3 |" in txt
    assert "| 53 | 0 |" in txt
    with pytest.raises(SystemExit):
        KF.table(str(tmp_path), 64)                      # no test image AP for that k


def test_timing_small_image():
    r = TK.measure("--mixed --refine head0", "cpu", n=1, warm=1, size=(64, 48, 40, 32))
    assert r["parameters"] == 19163 and r["GFLOP"] > 0
    assert r["ms per image (infer)"] > 0 and r["ms per image (plain call)"] > 0
    assert TK.measure("--mixed", "cpu", n=1, warm=1, size=(64, 48, 40, 32))["parameters"] == 18659
