"""Distillation of a teacher ensemble into one GN-RX (scripts/distill_targets.py, train_gnrx.py --distill), on small
fake KolektorSDD sets (25 Nov 2026)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import train_gnrx as TG  # noqa: E402
from test_postproc import make_sets, train  # noqa: E402


def test_distill_needs_packed_training(tmp_path, monkeypatch):
    sets = make_sets(tmp_path)
    torch.save({"P": torch.zeros(1)}, tmp_path / "t.pt")
    monkeypatch.setenv("GNRX_DEVICE", "cpu")
    monkeypatch.setattr(sys, "argv", ["train_gnrx.py", "--final", "--mixed", "--steps", "2", "--pack", "0",
                                      "--sets", str(sets / "fold0"), "--materials", "KSDD", "--seeds", "0",
                                      "--seg-split", "5", "--out", str(tmp_path / "o"), "--workers", "1",
                                      "--threads", "1", "--distill", str(tmp_path / "t.pt")])
    with pytest.raises(SystemExit):
        TG.main()


def fake_result(folder: Path, seed: int, v: float):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"results_s{seed}.json").write_text(json.dumps({"chance": 0.1, "GN-RX x": {"validation AUPRC": v}}))
