"""The automatic switches: --context auto|off|on (the input pyramid from the size of the labeled
anomalies) and --input-map auto|rx|krx (kernel RX for more than 64 channels)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_gnrx as TG     # noqa: E402
import train_packed as TP   # noqa: E402


def parse(*opts):
    return TG.finish_args(TG.build_parser(sets_required=False).parse_args(TG.expand_presets(list(opts))))


def test_input_map_auto_follows_the_channel_count():
    TP.ARCH.update(width=8, d=4)
    for c, width in ((3, 3), (64, 64), (65, 130), (120, 240)):
        net = TG.build(c, parse("--final"), 0)
        assert net.rx_input(torch.randn(1, c, 8, 8)).shape[1] == width, c
    assert TG.build(3, parse("--final", "--input-map", "krx"), 0).rx_input(torch.randn(1, 3, 8, 8)).shape[1] == 6
    assert TG.build(120, parse("--final", "--input-map", "rx"), 0).rx_input(torch.randn(1, 120, 8, 8)).shape[1] == 120
    assert TG.build(120, parse("--final", "--rff-map", "480"), 0).rx_input(torch.randn(1, 120, 8, 8)).shape[1] == 480
    a = parse("--draft")
    assert a.input_map == "rx" and a.context == "off"
    assert parse("--final").input_map == "auto" and parse("--final").context == "auto"


def test_input_map_auto_counts_the_image_channels_only():
    """With a valid-pixel channel (KolektorSDD2: 3 + 1), the image channels decide."""
    TP.ARCH.update(width=8, d=4)
    a = parse("--final")
    a.valid_channel = True
    net = TG.build(65, a, 0)                             # 64 image channels + the valid channel: rx
    assert not getattr(net, "rff_only", False)


def _write(folder: Path, masks: dict[str, torch.Tensor]):
    folder.mkdir(parents=True, exist_ok=True)
    for split, Y in masks.items():
        n, H, W = Y.shape
        torch.save({"X": torch.zeros(n, 3, H, W), "Y": Y.to(torch.uint8), "K": torch.zeros(n, H, W, dtype=torch.uint8),
                    "train_mean": torch.zeros(3), "train_std": torch.ones(3)}, folder / f"{split}.pt")


def test_context_auto_from_the_validation_masks(tmp_path):
    big, small, none = torch.zeros(4, 96, 96), torch.zeros(4, 96, 96), torch.zeros(4, 96, 96)
    big[:, 10:20, 10:70] = 1                             # 60 px long: larger than the receptive field
    small[:, 10:16, 10:16] = 1                           # 6 px
    for name, Yv, on in (("A", big, True), ("B", small, False), ("C", none, False)):
        _write(tmp_path / name / "M", {"validation": Yv, "train": big, "test": big})
        a = parse("--final", "--fraction", "0.05")
        note = TG.decide_context(a, tmp_path / name, ["M"])
        assert (a.pyramid == TG.CONTEXT_PYRAMID == 4 and a.dilate) == on, (name, note)
        assert ("off" in note) != on


def test_context_auto_uses_training_masks_only_when_the_model_knows_them(tmp_path):
    big, none = torch.zeros(4, 96, 96), torch.zeros(4, 96, 96)
    big[:, 10:20, 10:70] = 1
    _write(tmp_path / "M", {"validation": none, "train": big, "test": big})
    a = parse("--final", "--fraction", "0.05")           # 5% labels: the training masks are not all known
    TG.decide_context(a, tmp_path, ["M"])
    assert a.pyramid == 1
    a = parse("--final", "--fraction", "1.0")
    TG.decide_context(a, tmp_path, ["M"])
    assert a.pyramid == TG.CONTEXT_PYRAMID and a.dilate
    a = parse("--final", "--sa")                         # simulated anomalies: their masks say nothing
    TG.decide_context(a, tmp_path, ["M"])
    assert a.pyramid == 1


def test_anomaly_sizes():
    Y = torch.zeros(1, 50, 50)
    Y[0, 5:8, 5:45] = 1                                  # 40 px long
    Y[0, 30:32, 30:33] = 1                               # 6 px: below the minimum area
    assert TG.anomaly_sizes(Y) == [40]


def test_frozen_preset_is_the_frozen_model():
    """--frozen (19 Nov): --final with the gated refinement and the top-256 image loss, 19,168 parameters."""
    a = parse("--frozen", "--mixed")
    assert a.refine == "headg" and a.img_topk == 256 and a.d == 4 and a.trim == 0.9 and a.head_mode == "center"
    TP.ARCH.update(width=a.width, d=a.d)
    assert TG.build(3, a, 0).n_parameters() == 19168
