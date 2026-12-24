"""KolektorSDD statistics (scripts/ksdd_stats.py): readers of the three result formats, the stratified tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ksdd_stats as KS  # noqa: E402


def write_fake(root: Path, gap: float):
    for f in KS.FOLDS:
        d = root / "gnrx" / f"fold{f}"
        d.mkdir(parents=True)
        d.joinpath("table.json").write_text(json.dumps({"splits": {str(n): {
            "pixel AUPRC": [0.7 + 0.01 * s + 0.02 * f for s in range(5)],
            "image AP": [0.99] * 5} for n in KS.SPLITS}}))
        for n in (5, 33):
            for s in range(3):
                q = root / "pw" / f"fold{f}" / f"seg{n}" / "KSDD"
                q.mkdir(parents=True, exist_ok=True)
                q.joinpath(f"results_s{s}.json").write_text(json.dumps({
                    f"Baseline: PW S N={n}": {"AUPRC": 0.7 - gap + 0.01 * s + 0.02 * f, "image AP (top256)": 0.95},
                    f"Baseline: PW tiny N={n}": {"AUPRC": 0.6, "image AP (top256)": 0.9}}))
    ev = {f"N_{n}_r{k}": {f"fold {f}": {"pixel AUPRC": 0.5 + 0.01 * k, "image AP": 0.97} for f in KS.FOLDS}
          for n in KS.SPLITS for k in (1, 2, 3)}
    (root / "bozic.json").write_text(json.dumps(ev))


def test_readers_and_tests(tmp_path, monkeypatch):
    write_fake(tmp_path, gap=0.0)
    G = KS.gnrx(tmp_path / "gnrx")
    B = KS.bozic(tmp_path / "bozic.json")
    P = KS.plain(tmp_path / "pw", "PW S")
    assert len(G["pixel AUPRC"][5][2]) == 5 and len(B["pixel AUPRC"][33][1]) == 3 and len(P["image AP"][5][0]) == 3
    r = KS.compare(G["pixel AUPRC"][5], B["pixel AUPRC"][5])
    assert r["difference"] > 0.2 and r["ci95"][0] > 0.2 and r["folds GN-RX higher"] == 3
    assert abs(r["p"] - 1 / 56 ** 3) < 1e-12                        # only the observed labeling is as extreme
    same = KS.compare(G["pixel AUPRC"][5], P["pixel AUPRC"][5])     # GN-RX seeds 0-4 against PW seeds 0-2: overlap
    assert same["p"] > 0.05 and same["ci95"][0] <= same["difference"] <= same["ci95"][1]
    monkeypatch.setattr(sys, "argv", ["ksdd_stats.py", "--gnrx", str(tmp_path / "gnrx"), "--bozic",
                                      str(tmp_path / "bozic.json"), "--small", str(tmp_path / "none.json"),
                                      "--pw", str(tmp_path / "pw"), "--out", str(tmp_path / "st"),
                                      "--fig-json", str(tmp_path / "fig.json"), "--tex", str(tmp_path / "t.tex")])
    KS.main()
    fig = json.loads((tmp_path / "fig.json").read_text(encoding="utf-8"))
    assert fig["N"] == list(KS.SPLITS) and fig["models"]["PW S"][0] is None and len(fig["models"]["GN-RX"]) == 6
    tex = (tmp_path / "t.tex").read_text(encoding="utf-8")
    assert tex.startswith("\\begin{tabular}") and "\\label" not in tex and "table*" not in tex and tex.count("\\\\\n") >= 8 and "\\textbf{0.700}" not in tex.split("midrule")[0]
    row5 = next(line for line in tex.splitlines() if line.startswith("5 &"))
    assert row5.count("&") == 8 and "\\textbf" in row5

    # the two blur columns of the paper (postproc_eval.py apply results of the same models)
    pp = {"sigma*": 8, "summary": {str(n): {"0": {"single": {"pixel AUPRC": 0.5, "image AP": 0.9}},
                                            "8": {"single": {"pixel AUPRC": 0.4 + n / 1000, "image AP": 0.95}}}
                                   for n in KS.SPLITS}}
    (tmp_path / "pp.json").write_text(json.dumps(pp))
    monkeypatch.setattr(sys, "argv", sys.argv + ["--blur-json", str(tmp_path / "pp.json"), "--tex", str(tmp_path / "b.tex")])
    KS.main()
    btex = (tmp_path / "b.tex").read_text(encoding="utf-8")
    row5b = next(line for line in btex.splitlines() if line.startswith("5 &"))
    assert row5b.count("&") == 10 and "0.405 & 0.950" in row5b and "Blur $\\sigma=8$" in btex
    assert "\\cmidrule(lr){2-5}" in btex and "multicolumn{4}{c}{GN-RX}" in btex
    assert row5b.replace(" & 0.405 & 0.950", "") == row5                # the other cells unchanged
