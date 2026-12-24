"""A validation screen of one GN-RX change against the frozen development models. Reads the validation pixel AUPRC of two runs of train_gnrx.py on the KolektorSDD2 80% split
(<dir>/seg<N>/KSDD2/results_s<seed>.json, the first result of each file) and applies a rule fixed before the runs:
  adopt the change if the mean over the groups of (mean new - mean base) is at least --min-gain and no group is lower
  by more than --max-loss.
Writes <out>.md and <out>.json; exit code 0 = adopted, 3 = not adopted (a batch file can branch on it).
  python scripts/screen_select.py --base runs/pp_dev --new runs/ctx_dev/pyr4 --groups 0 53 246 \\
      --out runs/ctx_select
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
import sys
from pathlib import Path


def values(folder: str, n: str, key: str = "validation AUPRC") -> list[float]:
    out = []
    for f in sorted(glob.glob(str(Path(folder) / f"seg{n}" / "KSDD2" / "results_s*.json"))):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        r = next(v for k, v in d.items() if k != "chance" and isinstance(v, dict))
        out.append(float(r[key]))
    return out


def values_any(folder: str, key: str = "validation AUPRC") -> list[float]:
    """--extra-base/--extra-new (27 Nov 2026): every result under <folder>/<material>/results_s*.json (e.g. the
    five MVTec AD textures), the first result of each file; the extra group is their mean."""
    out = []
    for f in sorted(glob.glob(str(Path(folder) / "*" / "results_s*.json"))):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        r = next(v for k, v in d.items() if k != "chance" and isinstance(v, dict))
        out.append(float(r[key]))
    return out


def decide(base: dict, new: dict, min_gain: float, max_loss: float) -> tuple[bool, dict]:
    diffs = {n: st.mean(new[n]) - st.mean(base[n]) for n in base}
    mean = st.mean(diffs.values())
    return mean >= min_gain and min(diffs.values()) >= -max_loss, {"differences": diffs, "mean difference": mean}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--groups", nargs="+", default=["0", "53", "246"])
    ap.add_argument("--min-gain", type=float, default=0.005)
    ap.add_argument("--max-loss", type=float, default=0.01)
    ap.add_argument("--label", default="change")
    ap.add_argument("--metric", default="validation AUPRC", help='the result key screened (26 Nov: also '
                    '"validation image AP")')
    ap.add_argument("--guard-metric", default="", help="a second key that must not drop: no group below "
                    "-guard-loss (e.g. the pixel AUPRC when the image AP is screened)")
    ap.add_argument("--guard-loss", type=float, default=0.01)
    ap.add_argument("--extra-base", default="", help="one more group: all results under this folder (any material)")
    ap.add_argument("--extra-new", default="")
    ap.add_argument("--extra-label", default="extra")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = {n: values(a.base, n, a.metric) for n in a.groups}
    new = {n: values(a.new, n, a.metric) for n in a.groups}
    if a.extra_base:
        base[a.extra_label] = values_any(a.extra_base, a.metric)
        new[a.extra_label] = values_any(a.extra_new, a.metric)
    missing = [n for n in base if not base[n] or not new[n]]
    if missing:
        print(f"missing results for groups {missing}", flush=True)
        sys.exit(2)
    ok, info = decide(base, new, a.min_gain, a.max_loss)
    guard = None
    if a.guard_metric:
        gb = {n: values(a.base, n, a.guard_metric) for n in a.groups}
        gn = {n: values(a.new, n, a.guard_metric) for n in a.groups}
        gd = {n: st.mean(gn[n]) - st.mean(gb[n]) for n in a.groups}
        guard = {"metric": a.guard_metric, "base": gb, "new": gn, "differences": gd,
                 "passed": min(gd.values()) >= -a.guard_loss}
        ok = ok and guard["passed"]
    lines = [f"# Validation screen: {a.label} (KolektorSDD2 80% split; {a.metric}, mean over seeds)", "",
             "| N | base | new | difference | seeds |", "|---|---|---|---|---|"]
    for n in base:
        lines.append(f"| {n} | {st.mean(base[n]):.3f} | {st.mean(new[n]):.3f} | {info['differences'][n]:+.3f} | "
                     f"{len(base[n])} / {len(new[n])} |")
    if guard:
        lines += ["", f"Guard {a.guard_metric}: " + ", ".join(f"N {n} {d:+.3f}" for n, d in guard["differences"].items())
                  + f" (none below {-a.guard_loss:+.3f}: {'passed' if guard['passed'] else 'FAILED'})"]
    lines += ["", f"Mean difference {info['mean difference']:+.3f}. Rule: adopt if >= {a.min_gain:+.3f} and no group "
              f"below {-a.max_loss:+.3f}{' and the guard passes' if guard else ''}: {'ADOPTED' if ok else 'NOT adopted'}."]
    Path(a.out + ".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump({"base": base, "new": new, **info, "guard": guard, "adopted": ok, "args": vars(a)},
              open(a.out + ".json", "w", encoding="utf-8"), indent=1)
    print("\n".join(lines), flush=True)
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
