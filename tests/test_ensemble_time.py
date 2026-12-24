import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ensemble_time as ET  # noqa: E402


def _save(path, vc: bool, c_img: int = 3):
    import train_gnrx as TG
    a = TG.build_parser().parse_args("--final --mixed --refine headg --pyramid 3 --dilate --img-topk 256 "
                                     "--sets x --out y".split())
    a.valid_channel = vc
    c = c_img + int(vc)
    g = TG.build(c, a, 0).eval()
    torch.save({"kind": "gnrx", "name": "x", "material": "M", "seed": 0, "channels": c,
                "args": {k: v for k, v in vars(a).items() if isinstance(v, (int, float, str, bool, list))},
                "state": {k: v.detach() for k, v in g.state_dict().items()}}, path)


def test_input_channels_valid_channel_and_mismatch(tmp_path):
    _save(tmp_path / "v.pt", True)
    _save(tmp_path / "p.pt", False)
    assert ET.input_channels(str(tmp_path / "v.pt")) == (4, 1)
    assert ET.input_channels(str(tmp_path / "v.pt"), 3) == (4, 1)
    assert ET.input_channels(str(tmp_path / "p.pt")) == (3, 0)
    with pytest.raises(SystemExit, match="image channels"):
        ET.input_channels(str(tmp_path / "v.pt"), 1)


def test_main_runs_with_valid_channel_model(tmp_path, monkeypatch):
    _save(tmp_path / "v.pt", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out = tmp_path / "t.json"
    monkeypatch.setattr(sys, "argv", ["x", "--weights", str(tmp_path / "v.pt"), "--sizes", "1", "2", "--shape", "3", "64",
                                      "96", "--cpu-threads", "1", "--cpu-reps", "1", "--out", str(out)])
    ET.main()
    r = json.load(open(out))
    assert r["input channels"] == 4 and r["valid channel"] and [x["M"] for x in r["rows"]] == [1, 2]
