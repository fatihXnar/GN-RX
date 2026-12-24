"""Appendix tables of the paper (24 Nov 2026): results per anomaly kind, per MVTec AD texture, and per hyperspectral scene.

Every value is read from the result files of the runs (no new training):
  tab_kinds   synthetic textures, pixel AUPRC per anomaly kind (each kind against the normal pixels), mean over the 12
              materials and five seeds, at 5% and 100% pixel labels: GN-RX (runs/pub12/gnrx/ind<f>) and the plain
              networks (runs/pub12/supervised); the column "All" is the AUPRC of all anomalous pixels, for GN-RX of its runs
              retrained beside the baselines (the paired means in the caption of Table tab_main)
  tab_mvtec_t MVTec AD textures without labels, pixel AUPRC / image AUROC per texture (the rows of Table tab:mvtec,
              which also holds the means): GN-RX, PaDiM, PatchCore
              (runs/final_mvtec/metrics.json, five seeds or fits), EfficientAD-S (runs/effad_mvtec_32gb.jsonl, three
              seeds), DRAEM with its 700 epochs (runs/draem_mvtec_12gb/metrics.json, carpet only, seed 0)
  tab_hsi     the 15 hyperspectral scenes, AUROC: RX, robust RX (the untrained GN-RX), RRX (runs/hsi_kernel_rx.json),
              the untrained GN-RX with the input map m = 2c (runs/hsi_rff_m.md), Deep-RX (runs/hsi_deeprx.json), and
              PaDiM, PatchCore, EfficientAD-S on the first three principal components (runs/hsi_pretrained_12gb)
Usage (from the Code folder): python scripts/make_appendix_tables.py --runs runs --out paper/tables
--layout repro (9 Dec 2026): the same MVTec AD and hyperspectral tables from a run of scripts/reproduce.py
(--runs runs/repro_<profile>): GN-RX from ens_mvtec_v1.json (held-out half, single models of seeds 0-4), PaDiM and
PatchCore from heldout_zero.json, EfficientAD-S from effad_mvtec/<texture>/results_s*.json, DRAEM from
draem_metrics.json (carpet, if present), the scenes from hsi/kernel_rx.json, hsi/deeprx.json and hsi/pretrained/; the
synthetic-texture table (tab_kinds) is not part of the paper and is skipped.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import statistics as st
from pathlib import Path

KINDS = ["foreign", "size", "color", "line", "smooth"]
PLAIN = {"PW tiny": "U-Net encoder + pointwise w4", "PW S": "U-Net encoder + pointwise w8",
         "PW L": "U-Net encoder + pointwise w28", "U-Net L": "Compact U-Net w22"}
TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
SCENES = ["ABU/abu-airport-1", "ABU/abu-airport-2", "ABU/abu-airport-3", "ABU/abu-airport-4", "ABU/abu-beach-1",
          "ABU/abu-beach-2", "ABU/abu-beach-3", "ABU/abu-beach-4", "ABU/abu-urban-1", "ABU/abu-urban-2",
          "ABU/abu-urban-3", "ABU/abu-urban-4", "ABU/abu-urban-5", "HYDICE_Urban/HYDICE-urban", "SanDiego/San_Diego"]


def f3(x) -> str:
    return "--" if x is None else f"{x:.3f}"


def bold_best(vals: list, higher=True) -> list[str]:
    real = [v for v in vals if v is not None]
    best = max(real) if higher else min(real)
    return [f"\\textbf{{{f3(v)}}}" if v is not None and round(v, 3) == round(best, 3) else f3(v) for v in vals]


def kinds(runs: Path) -> tuple[str, dict]:
    R = {}
    for frac in (5, 100):
        rows = {"GN-RX": [], **{k: [] for k in PLAIN}}
        for f in glob.glob(str(runs / "pub12" / "gnrx" / f"ind{frac}" / "*" / "results_s*.json")):
            d = json.loads(Path(f).read_text())
            rows["GN-RX"] += [v for k, v in d.items() if k.startswith("GN-RX") and k.endswith(f" {frac}%")]
        for f in glob.glob(str(runs / "pub12" / "supervised" / "*" / "results_s*.json")):
            d = json.loads(Path(f).read_text())
            for name, key in PLAIN.items():
                if f"Fair: {key} {frac}%" in d:
                    rows[name].append(d[f"Fair: {key} {frac}%"])
        for name, rs in rows.items():
            if len(rs) != 60:
                raise SystemExit(f"{name} {frac}%: {len(rs)} results, expected 60 (12 materials x 5 seeds)")
            R[(name, frac)] = [st.mean(r["per kind"][k] for r in rs) for k in KINDS] + [st.mean(r["AUPRC"] for r in rs)]
    L = ["\\begin{table}[!t]",
         "\\caption{Synthetic Textures: Pixel AUPRC per Anomaly Kind (Each Kind Against the Normal Pixels), Mean Over the "
         "12 Materials and Five Seeds, With 5\\% and 100\\% Pixel Labels. All: the AUPRC of All Anomalous Pixels; GN-RX: Retrained Beside the Baselines, as Paired in Table~\\ref{tab:main}. Best "
         "per Column and Fraction in Bold}", "\\vspace{-2ex}", "\\label{tab:kinds}", "\\centering", "\\footnotesize",
         "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}llcccccc@{}}", "\\toprule",
         "Labels & Model & Foreign & Size & Color & Line & Smooth & All \\\\", "\\midrule"]
    for frac in (5, 100):
        names = ["GN-RX", *PLAIN]
        cols = list(zip(*[R[(n, frac)] for n in names]))
        cells = [bold_best(list(c)) for c in cols]
        for i, n in enumerate(names):
            L.append(f"{frac}\\% & {n} & " + " & ".join(c[i] for c in cells) + " \\\\")
        L.append("\\midrule" if frac == 5 else "\\bottomrule")
    L += ["\\end{tabular}", "\\end{table}", ""]
    return "\n".join(L), {f"{k[0]} {k[1]}%": v for k, v in R.items()}


def mvtec_repro(runs: Path) -> dict:
    """{model: {texture: (pixel AUPRC, image AUROC)}} from a reproduce.py run (held-out half)."""
    R = {}
    e = json.loads((runs / "ens_mvtec_v1.json").read_text())["runs"]["-"]
    R["GN-RX"] = {t: (st.mean(r["pixel AUPRC"] for r in e[t]["rows"]["1"][:5]),
                      st.mean(r["image AUROC"] for r in e[t]["rows"]["1"][:5])) for t in TEXTURES}
    h = json.loads((runs / "heldout_zero.json").read_text())
    for name in ("PaDiM", "PatchCore"):
        R[name] = {t: (st.mean(v["pixel AUPRC"] for v in h[name][t].values()),
                       st.mean(v["image AUROC"] for v in h[name][t].values())) for t in TEXTURES}
    ea = {}
    for t in TEXTURES:
        rs = [json.loads(f.read_text())["Baseline: EfficientAD-S 0%"]
              for f in sorted((runs / "effad_mvtec" / t).glob("results_s*.json"))]
        ea[t] = (st.mean(r["AUPRC"] for r in rs), st.mean(r["image AUROC"] for r in rs))
    R["EfficientAD-S"] = ea
    p = runs / "draem_metrics.json"
    dm = (json.loads(p.read_text()) if p.exists() else {}).get("DRAEM, 700 epochs", {})
    R["DRAEM"] = {t: ((dm[t]["0"]["pixel AUPRC"], dm[t]["0"]["image AUROC"]) if t in dm else (None, None))
                  for t in TEXTURES}
    return R


def mvtec(runs: Path, layout: str = "separate") -> tuple[str, dict]:
    if layout == "repro":
        return mvtec_rows(mvtec_repro(runs))
    m = json.loads((runs / "final_mvtec" / "metrics.json").read_text())
    R = {}
    for label, name in (("GN-RX, sim. anomalies", "GN-RX"), ("PaDiM", "PaDiM"), ("PatchCore", "PatchCore")):
        R[name] = {t: (st.mean(v["pixel AUPRC"] for v in m[label][t].values()),
                       st.mean(v["image AUROC"] for v in m[label][t].values())) for t in TEXTURES}
    ea = {}
    for line in (runs / "effad_mvtec_32gb.jsonl").read_text().splitlines():
        j = json.loads(line)
        ea.setdefault(j["cat"], []).append((j["AUPRC"], j["image AUROC"]))
    R["EfficientAD-S"] = {t: (st.mean(x[0] for x in ea[t]), st.mean(x[1] for x in ea[t])) for t in TEXTURES}
    dm = json.loads((runs / "draem_mvtec_12gb" / "metrics.json").read_text())["DRAEM, 700 epochs"]
    R["DRAEM"] = {t: ((dm[t]["0"]["pixel AUPRC"], dm[t]["0"]["image AUROC"]) if t in dm else (None, None))
                  for t in TEXTURES}
    return mvtec_rows(R)


def mvtec_rows(R: dict) -> tuple[str, dict]:
    names = ["GN-RX", "PaDiM", "PatchCore", "EfficientAD-S", "DRAEM"]
    L = []                                       # 25 Nov: the per-texture rows of Table tab:mvtec (the table, its
    for t in TEXTURES:                           # header and the mean rows are in the paper)
        a = bold_best([R[n][t][0] for n in names])
        b = bold_best([R[n][t][1] for n in names])
        L.append(f"{t.capitalize()} & " + " & ".join(f"{x}\\,/\\,{y}" if x != "--" else "--" for x, y in zip(a, b))
                 + " \\\\")
    L.append("")
    return "\n".join(L), {n: R[n] for n in names}


def hsi_repro(runs: Path) -> dict:
    """{scene: {column: AUROC}} from a reproduce.py run."""
    k = json.loads((runs / "hsi" / "kernel_rx.json").read_text())
    dr = json.loads((runs / "hsi" / "deeprx.json").read_text())["scenes"]
    R = {}
    for s in SCENES:
        pre = json.loads((runs / "hsi" / "pretrained" / f"{s.replace('/', '__')}.json").read_text())
        mean_of = (lambda fam: st.mean(v["AUROC"] for kk, v in pre.items() if kk.startswith(fam + " ")))
        R[s.split("/")[1]] = {"RX": k[s]["RX"]["AUROC"], "Robust RX": k[s]["GN-RX untrained"]["AUROC"],
                              "RRX": k[s]["RRX"]["AUROC"], "Input map": k[s]["GN-RX untrained, m=2c"]["AUROC"],
                              "Deep-RX": dr[s]["AUROC"], "PaDiM": mean_of("padim"),
                              "PatchCore": mean_of("patchcore"), "EfficientAD-S": mean_of("effad")}
    return R


def hsi(runs: Path, layout: str = "separate") -> tuple[str, dict]:
    if layout == "repro":
        return hsi_rows(hsi_repro(runs))
    k = json.loads((runs / "hsi_kernel_rx.json").read_text())
    dr = json.loads((runs / "hsi_deeprx.json").read_text())["scenes"]
    m2c = {}
    for line in (runs / "hsi_rff_m.md").read_text().splitlines():
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) >= 3 and re.match(r"(abu|HYDICE|San)", c[0]):
            m2c[c[0]] = float(c[2].split("/")[0])
    R = {}
    for s in SCENES:
        short = s.split("/")[1]
        pre = json.loads((runs / "hsi_pretrained_12gb" / f"{s.replace('/', '__')}.json").read_text())
        mean_of = (lambda fam: st.mean(v["AUROC"] for kk, v in pre.items() if kk.startswith(fam + " ")))
        R[short] = {"RX": k[s]["RX"]["AUROC"], "Robust RX": k[s]["GN-RX untrained"]["AUROC"],
                    "RRX": k[s]["RRX"]["AUROC"], "Input map": m2c.get(short), "Deep-RX": dr[s]["AUROC"],
                    "PaDiM": mean_of("padim"), "PatchCore": mean_of("patchcore"), "EfficientAD-S": mean_of("effad")}
    return hsi_rows(R)


def hsi_rows(R: dict) -> tuple[str, dict]:
    names = ["RX", "Robust RX", "RRX", "Input map", "Deep-RX", "PaDiM", "PatchCore", "EfficientAD-S"]
    if any(R[s.split("/")[1]][n] is None for s in SCENES for n in names):
        raise SystemExit("a hyperspectral value is missing")
    L = ["\\begin{table}[!t]",
         "\\caption{Hyperspectral Scenes: AUROC per Scene, No Labels. Robust RX: the Untrained GN-RX; Input Map: the "
         "Untrained GN-RX With $m=2c$ Random Features (Robust Kernel RX); RRX: Bandwidth at the Median Distance; "
         "Deep-RX: Trained on Each Scene, Three Seeds; PaDiM, PatchCore, EfficientAD-S: ImageNet Backbones on the First "
         "Three Principal Components, Fitted on the Scene (Three, Three, One Seed); PatchC.: PatchCore, EffAD-S: EfficientAD-S. Best per Scene in Bold}",
         "\\vspace{-2ex}", "\\label{tab:hsi_scenes}", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{2pt}",
         "\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule",
         "Scene & RX & Robust & RRX & Map & Deep-RX & PaDiM & PatchC. & EffAD-S \\\\", "\\midrule"]
    for s in SCENES:
        short = s.split("/")[1]
        label = {"San_Diego": "San Diego", "HYDICE-urban": "HYDICE Urban"}.get(short, short)
        L.append(f"{label} & " + " & ".join(bold_best([R[short][n] for n in names])) + " \\\\")
    L.append("\\midrule")
    means = [st.mean(R[s.split("/")[1]][n] for s in SCENES) for n in names]
    L.append("Mean & " + " & ".join(bold_best(means)) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(L), {"scenes": R, "means": dict(zip(names, means))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="paper/tables")
    ap.add_argument("--json", default="", help="also write all values (for checks)")
    ap.add_argument("--layout", choices=["separate", "repro"], default="separate",
                    help="separate: one folder per experiment; repro: one reproduce.py run (runs/repro_<profile>)")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vals = {}
    tables = (("tab_mvtec_textures", lambda r: mvtec(r, a.layout)), ("tab_hsi_scenes", lambda r: hsi(r, a.layout)))
    if a.layout == "separate":
        tables = (("tab_kinds", kinds),) + tables
    for name, fn in tables:
        tex, v = fn(runs)
        (out / f"{name}.tex").write_text(tex, encoding="utf-8")
        vals[name] = v
        print(f"wrote {out / (name + '.tex')}")
    if a.json:
        Path(a.json).write_text(json.dumps(vals, indent=1, default=str))


if __name__ == "__main__":
    main()
