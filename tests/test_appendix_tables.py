"""Appendix tables (scripts/make_appendix_tables.py): readers and LaTeX output on a small fake set of result files."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_appendix_tables as MA  # noqa: E402


def fake(root: Path):
    pk = {k: 0.5 for k in MA.KINDS}
    for frac in (5, 100):
        for m in range(12):
            for s in range(5):
                g = root / "pub12" / "gnrx" / f"ind{frac}" / f"M{m}"; g.mkdir(parents=True, exist_ok=True)
                (g / f"results_s{s}.json").write_text(json.dumps({f"GN-RX x {frac}%": {"AUPRC": 0.8, "per kind": pk}}))
                p = root / "pub12" / "supervised" / f"M{m}"; p.mkdir(parents=True, exist_ok=True)
                f = p / f"results_s{s}.json"
                d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
                d.update({f"Fair: {k} {frac}%": {"AUPRC": 0.7, "per kind": pk} for k in MA.PLAIN.values()})
                f.write_text(json.dumps(d))
    (root / "final_mvtec").mkdir()
    one = {"pixel AUPRC": 0.6, "image AUROC": 0.9}
    (root / "final_mvtec" / "metrics.json").write_text(json.dumps(
        {lab: {t: {"0": one} for t in MA.TEXTURES} for lab in ("GN-RX, sim. anomalies", "PaDiM", "PatchCore")}))
    (root / "effad_mvtec_32gb.jsonl").write_text("\n".join(json.dumps({"cat": t, "AUPRC": 0.7, "image AUROC": 0.99})
                                                           for t in MA.TEXTURES))
    (root / "draem_mvtec_12gb").mkdir()
    (root / "draem_mvtec_12gb" / "metrics.json").write_text(json.dumps({"DRAEM, 700 epochs": {"carpet": {"0": one}}}))
    k, dr, rows = {}, {}, []
    (root / "hsi_pretrained_12gb").mkdir()
    for s in MA.SCENES:
        k[s] = {n: {"AUROC": 0.95} for n in ("RX", "GN-RX untrained", "RRX")}
        dr[s] = {"AUROC": 0.94}
        rows.append(f"| {s.split('/')[1]} | 0.9 / 0.1 | 0.97 / 0.3 |")
        (root / "hsi_pretrained_12gb" / f"{s.replace('/', '__')}.json").write_text(json.dumps(
            {"padim s0": {"AUROC": 0.8}, "patchcore s0": {"AUROC": 0.7}, "effad s0": {"AUROC": 0.85}}))
    (root / "hsi_kernel_rx.json").write_text(json.dumps(k))
    (root / "hsi_deeprx.json").write_text(json.dumps({"scenes": dr}))
    (root / "hsi_rff_m.md").write_text("\n".join(["| Scene | m=c | m=2c |", "|---|---|---|", *rows]))


def test_tables(tmp_path, monkeypatch):
    fake(tmp_path / "runs")
    (tmp_path / "out").mkdir()
    monkeypatch.setattr(sys, "argv", ["make_appendix_tables.py", "--runs", str(tmp_path / "runs"),
                                      "--out", str(tmp_path / "out")])
    MA.main()
    k = (tmp_path / "out" / "tab_kinds.tex").read_text(encoding="utf-8")
    assert "\\label{tab:kinds}" in k and k.count("\\\\") >= 11 and "\\textbf{0.800}" in k
    m = (tmp_path / "out" / "tab_mvtec_textures.tex").read_text(encoding="utf-8")
    assert "Carpet" in m and m.count("--") == 4                       # DRAEM: carpet only
    h = (tmp_path / "out" / "tab_hsi_scenes.tex").read_text(encoding="utf-8")
    assert "San Diego" in h and "_" not in h.split("\\midrule")[1] and "Mean &" in h
