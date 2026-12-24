"""--contaminate q (train_gnrx.contaminate): defective images without a mask relabelled defect-free."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import train_gnrx as TG  # noqa: E402


def masks():
    Y = torch.zeros(10, 4, 4, dtype=torch.uint8)
    Y[:6, 1, 1] = 1                                   # images 0-5 defective
    lab = torch.zeros(10, dtype=torch.bool)
    lab[:2] = True                                    # images 0-1 have a pixel mask
    return Y, lab


def test_only_unmasked_defective_images_change():
    Y, lab = masks()
    Z, k = TG.contaminate(Y, lab, 0.5)
    assert k == 2
    changed = (Y.flatten(1).any(1) != Z.flatten(1).any(1)).nonzero()[:, 0].tolist()
    assert len(changed) == 2 and all(2 <= i <= 5 for i in changed)
    assert Y[:6, 1, 1].all()                           # the input is not modified in place
    Z2, _ = TG.contaminate(Y, lab, 0.5)
    assert torch.equal(Z, Z2)                          # fixed choice, the same for every call (every seed)


def test_zero_share_and_no_split():
    Y, lab = masks()
    Z, k = TG.contaminate(Y, lab, 0.0)
    assert k == 0 and Z is Y
    Z, k = TG.contaminate(Y, None, 1.0)               # no split: every defective image may be taken
    assert k == 6 and not Z.any()


def test_option_and_tag():
    a = TG.finish_args(TG.build_parser(False).parse_args(TG.expand_presets(
        ["--final", "--mixed", "--refine", "headg", "--contaminate", "0.3"])))
    assert a.contaminate == 0.3
    assert "contam0.3" in TG.result_name(a)


def test_training_runs_with_contamination(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "tests"))
    import json
    from test_postproc import make_sets, train
    sets = make_sets(tmp_path)
    train(monkeypatch, sets / "fold0", tmp_path / "c", seeds=("0",), extra=("--seg-split", "0", "--contaminate", "0.5"))
    r = [json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "c").rglob("results_s0.json")][0]
    e = [v for v in r.values() if isinstance(v, dict) and "AUPRC" in v][0]
    assert e["contaminated images"] >= 1 and any("contam0.5" in k for k in r)
