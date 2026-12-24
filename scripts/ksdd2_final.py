"""The final GN-RX runs on KolektorSDD2: the frozen model trained on the WHOLE official
training split (sets written by make_ksdd2_sets.py --val 0, e.g. ../Data/Suite/real_full) for every official split
N = 0, 16, 53, 126, 246, five seeds (0-4), the model at the end of training, weights saved; then one table of the test
results. The test split is read here once: run this only with frozen settings.

  python scripts/ksdd2_final.py --frozen "--mixed --refine headg --pyramid 3 --dilate --img-topk 256 --epochs 200 --pack 2" --out runs/final_ksdd2 --k 256
  python scripts/ksdd2_final.py --out runs/final_ksdd2 --table --k 256                             # table only
KolektorSDD (24 Nov, the second real data set; one call per fold of make_ksdd_sets.py, the frozen options unchanged):
  python scripts/ksdd2_final.py --frozen "<FROZEN>" --sets ../Data/Suite/real_ksdd/fold0 --material KSDD \
      --splits 0 5 10 15 20 33 --out runs/final_ksdd/fold0 --k 256

--frozen: the options of train_gnrx.py that the freeze chose, after --final (the defaults of the final model).
--k: the k of the image score (mean of the k largest logits) for the image AP, chosen on validation (256);
the results hold the test image AP for every k of train_gnrx.IMAGE_KS ("image AP by k").
Training goes through train_gnrx.py (one call per N; it skips models whose results exist), so a stopped run resumes.
Writes <out>/table.md and <out>/table.json: per N the mean, minimum and maximum over the seeds of the test pixel
AUPRC (all real test pixels, original resolution, original masks) and of the image AP.
"""
from __future__ import annotations

import argparse
import json
import shlex
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = (0, 16, 53, 126, 246)
SEEDS = (0, 1, 2, 3, 4)   # five seeds: on KSDD2 a rerun of one seed can move by 0.07


def commands(frozen: str, sets: str, out: str, dtd: str = "", splits=SPLITS, seeds=SEEDS, material: str = "KSDD2") -> list[list[str]]:
    """One train_gnrx.py call per split N (all seeds), with --save-weights. Refuses options that would not be the
    final runs (--seg-split, --seeds, --sets, --out, --steps 0, --sa, --crop: set here or not allowed)."""
    args = shlex.split(frozen)
    bad = [o for o in ("--seg-split", "--seeds", "--sets", "--out", "--sa", "--crop", "--materials") if o in args]
    if bad:
        raise SystemExit(f"--frozen must not contain {bad} (set by this script, or not part of the final runs)")
    if "--steps" in args and args[args.index("--steps") + 1] == "0":
        raise SystemExit("--frozen: --steps 0 is the untrained model")
    if "--mixed" not in args:
        raise SystemExit("--frozen: the KolektorSDD2 model trains with --mixed")
    cmds = []
    for n in splits:
        cmd = [sys.executable, "scripts/train_gnrx.py", "--final", *args, "--sets", sets, "--materials", material,
               "--seeds", *map(str, seeds), "--seg-split", str(n), "--out", f"{out}/seg{n}", "--save-weights",
               "--workers", "1"]
        if dtd:
            cmd += ["--dtd", dtd]
        cmds.append(cmd)
    return cmds


def table(out: str, k: int, splits=SPLITS, material: str = "KSDD2") -> tuple[str, dict]:
    """Test results per split: mean, min and max over the seeds found (pixel AUPRC, image AP with the image score k)."""
    R, L = {}, [f"# GN-RX on KolektorSDD2, final runs ({out})", "",
                f"Test split, read once. Pixel AUPRC: all real test pixels, original masks. Image AP: image score = "
                f"mean of the {k} largest logits. Mean (min - max) over the seeds.", "",
                "| N | Seeds | Pixel AUPRC | Image AP | Parameters | Gate passed |", "|---|---|---|---|---|---|"]
    for n in splits:
        rows = []
        for f in sorted((Path(out) / f"seg{n}" / material).glob("results_s*.json")):
            d = json.loads(f.read_text())
            name = next(x for x in d if x != "chance")
            rows.append(d[name])
        if not rows:
            L.append(f"| {n} | 0 | | | | |")
            continue
        if any("image AP by k" not in r or str(k) not in r["image AP by k"] for r in rows):
            raise SystemExit(f"seg{n}: a result has no test image AP for k = {k} (written before 2026-11-16?)")
        pix = [r["AUPRC"] for r in rows]
        img = [r["image AP by k"][str(k)] for r in rows]
        gate = sum(bool(r.get("numeric", {}).get("gate", False)) for r in rows)
        R[n] = {"seeds": len(rows), "pixel AUPRC": pix, "image AP": img, "parameters": rows[0]["parameters"],
                "gate passed": gate}
        f3 = lambda v: f"{st.mean(v):.3f} ({min(v):.3f} - {max(v):.3f})"
        L.append(f"| {n} | {len(rows)} | {f3(pix)} | {f3(img)} | {rows[0]['parameters']:,} | {gate}/{len(rows)} |")
    return "\n".join(L) + "\n", R


def finished(cmd: list[str]) -> bool:
    """True when the train_gnrx.py command cmd has already written the result of every seed (out/material/results_s*.json),
    so that a stopped run resumes without training (and reading the test split) twice."""
    def opt(name):
        i = cmd.index(name)
        vals = []
        for v in cmd[i + 1:]:
            if v.startswith("--"):
                break
            vals.append(v)
        return vals
    try:
        out, mats, seeds = opt("--out")[0], opt("--materials"), opt("--seeds")
    except (ValueError, IndexError):
        return False
    return all((ROOT / out / m / f"results_s{s}.json").exists() for m in mats for s in seeds)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frozen", default="", help="train_gnrx.py options of the frozen model (after --final)")
    ap.add_argument("--sets", default="../Data/Suite/real_full")
    ap.add_argument("--out", default="runs/final_ksdd2")
    ap.add_argument("--dtd", default="")
    ap.add_argument("--material", default="KSDD2", help="the set folder: KSDD2, or KSDD (one fold of make_ksdd_sets.py)")
    ap.add_argument("--splits", type=int, nargs="+", default=list(SPLITS), help="the splits N (KSDD: 0 5 10 15 20 33)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--k", type=int, default=256, help="k of the image score for the image AP (chosen on validation: 256)")
    ap.add_argument("--table", action="store_true", help="only the table of the results found")
    ap.add_argument("--list", action="store_true", help="only print the commands")
    a = ap.parse_args()
    if not a.table:
        if not a.frozen:
            raise SystemExit("give --frozen (the options the freeze chose) or --table")
        for cmd in commands(a.frozen, a.sets, a.out, a.dtd, tuple(a.splits), tuple(a.seeds), a.material):
            print(" ".join(cmd[1:]), flush=True)
            if a.list:
                continue
            if finished(cmd):                            # a rerun after a stop: splits with every result are kept
                print("  already done (every seed has its result): skipped", flush=True)
                continue
            if subprocess.call(cmd, cwd=ROOT):
                raise SystemExit(f"failed: {' '.join(cmd[1:])}")
        if a.list:
            return
    txt, R = table(a.out, a.k, tuple(a.splits), a.material)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "table.md").write_text(txt, encoding="utf-8")
    (Path(a.out) / "table.json").write_text(json.dumps({"k": a.k, "frozen": a.frozen, "splits": R}, indent=1))
    print(txt, flush=True)


if __name__ == "__main__":
    main()
