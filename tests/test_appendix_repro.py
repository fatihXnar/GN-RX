"""make_appendix_tables.py --layout repro and eval_mvtec_metrics.py --flat (9 Dec 2026): the appendix tables from a
reproduce.py run and the DRAEM held-out metric from
the folders train_zero_baselines.py writes (the job found no weights)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "tests")]
import eval_mvtec_metrics as E      # noqa: E402
import make_appendix_tables as M    # noqa: E402
import reproduce as RP              # noqa: E402


def _run(tmp: Path) -> Path:
    r = tmp / "repro"
    rows = [{"pixel AUPRC": 0.5 + 0.01 * i, "image AUROC": 0.9} for i in range(10)]
    (r / "effad_mvtec").mkdir(parents=True)
    (r / "ens_mvtec_v1.json").write_text(json.dumps({"runs": {"-": {t: {"rows": {"1": rows}} for t in M.TEXTURES}}}))
    one = {"pixel AUPRC": 0.4, "image AUROC": 0.95}
    (r / "heldout_zero.json").write_text(json.dumps({n: {t: {"0": one, "1": one} for t in M.TEXTURES}
                                                       for n in ("PaDiM", "PatchCore")}))
    for t in M.TEXTURES:
        (r / "effad_mvtec" / t).mkdir()
        (r / "effad_mvtec" / t / "results_s0.json").write_text(
            json.dumps({"Baseline: EfficientAD-S 0%": {"AUPRC": 0.6, "image AUROC": 1.0}}))
    h = r / "hsi"; (h / "pretrained").mkdir(parents=True)
    au = lambda x: {"AUROC": x}
    (h / "kernel_rx.json").write_text(json.dumps({s: {"RX": au(0.9), "GN-RX untrained": au(0.95), "RRX": au(0.97),
                                                      "GN-RX untrained, m=2c": au(0.97)} for s in M.SCENES}))
    (h / "deeprx.json").write_text(json.dumps({"scenes": {s: au(0.94) for s in M.SCENES}}))
    for s in M.SCENES:
        (h / "pretrained" / f"{s.replace('/', '__')}.json").write_text(
            json.dumps({"padim s0": au(0.8), "patchcore s0": au(0.7), "effad s0": au(0.85)}))
    return r


def test_repro_layout_tables(tmp_path, monkeypatch):
    r = _run(tmp_path)
    tex, v = M.mvtec(r, "repro")
    assert abs(v["GN-RX"]["carpet"][0] - 0.52) < 1e-9          # single models of seeds 0-4
    assert v["DRAEM"]["carpet"] == (None, None) and tex.count("\\\\") == 5
    tex, v = M.hsi(r, "repro")
    assert abs(v["means"]["Input map"] - 0.97) < 1e-9 and "\\label{tab:hsi_scenes}" in tex
    out = tmp_path / "t"
    monkeypatch.setattr(sys, "argv", ["x", "--runs", str(r), "--layout", "repro", "--out", str(out)])
    M.main()
    assert sorted(p.name for p in out.iterdir()) == ["tab_hsi_scenes.tex", "tab_mvtec_textures.tex"]   # no tab_kinds


def test_flat_results_and_jobs(tmp_path):
    (tmp_path / "carpet").mkdir()
    (tmp_path / "carpet" / "results_s0.json").write_text(json.dumps({"Baseline: DRAEM 700ep 0%": {"weights": "w.pt"}}))
    try:
        assert E.stored(tmp_path, "zero", "carpet", 0, "Baseline: DRAEM 700ep 0%") is None
        E.FLAT[0] = True
        assert E.stored(tmp_path, "zero", "carpet", 0, "Baseline: DRAEM 700ep 0%") == {"weights": "w.pt"}
    finally:
        E.FLAT[0] = False
    from test_reproduce import args
    J = {j.name: j for j in RP.jobs(args("32gb", screens=False))}
    assert "--flat" in J["draem_metrics"].cmd and "repro" in J["appendix"].cmd
