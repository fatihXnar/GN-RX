"""Flip averaging at inference. The logit map
of a model is the mean of its maps on the image and its flipped copies (flipped back): 1 view (the model as it is),
2 views (+ left-right), 4 views (+ up-down, + both). No training, no parameters; inference costs 2 or 4 passes, like
an ensemble of 2 or 4 models. Rule (fixed before the run): adopt 4 views if the mean over the groups of the mean
single-model pixel-AUPRC gain is >= --min-gain, no group is lower by more than --max-loss, and the image AP of no
group is lower by more than --max-loss. Groups: KolektorSDD2 split N (template {n}) and, optionally, one extra group
over several targets (e.g. the MVTec AD textures, template {t}; the group value is the mean over the targets).
Writes <out>.md and <out>.json; exit 0 adopted, 3 not, 2 missing.

  python scripts/flip_select.py --target-dir ../Data/Suite/real/KSDD2 --weights "runs/b/seg{n}/KSDD2/weights/*.pt" \\
      --groups 0 53 246 --extra-target-dir ../Data/Suite/real/MVTec_256_dev/{t} --extra-targets carpet grid leather \\
      tile wood --extra-weights "runs/mvb/{t}/weights/*.pt" --out runs/flip_select
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse  # noqa: E402
import json  # noqa: E402
import statistics as st  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

VIEWS = {1: [()], 2: [(), (-1,)], 4: [(), (-1,), (-2,), (-2, -1)]}


def view_maps(net_fn, X: torch.Tensor, m: int) -> dict[int, torch.Tensor]:
    """{1: map, 2: mean of 2 views, 4: mean of 4 views} for one model; net_fn(X) -> maps (n, H, W)."""
    out, total = {}, None
    for i, dims in enumerate(VIEWS[4], 1):
        s = net_fn(X.flip(dims) if dims else X)
        s = s.flip(dims) if dims else s
        total = s.clone() if total is None else total.add_(s)
        if i in (1, 2, 4) and i <= m:
            out[i] = total / i
    return out


def group_scores(paths, Xs_Ts, device) -> dict[int, list[dict]]:
    """{views: [metrics per model, averaged over the targets]} for the models `paths` (one list per target)."""
    import train_gnrx as TG
    from postproc_eval import logit_maps, score
    per = {v: [] for v in VIEWS}
    for j in range(len(paths[0])):
        rows = {v: [] for v in VIEWS}
        for (T, ps) in zip(Xs_Ts, paths):
            net = TG.load_weights(ps[j], device)
            maps = view_maps(lambda X, m=net: logit_maps(m, X, device), T["X"], 4)
            for v, s in maps.items():
                rows[v].append(score(s, T))
            del net, maps
        for v in VIEWS:
            per[v].append({k: st.mean(r[k] for r in rows[v]) for k in ("pixel AUPRC", "image AP")})
    return per


def decide(res: dict, min_gain: float, max_loss: float) -> tuple[bool, dict]:
    d = {g: st.mean(r["pixel AUPRC"] for r in v[4]) - st.mean(r["pixel AUPRC"] for r in v[1]) for g, v in res.items()}
    di = {g: st.mean(r["image AP"] for r in v[4]) - st.mean(r["image AP"] for r in v[1]) for g, v in res.items()}
    ok = st.mean(d.values()) >= min_gain and min(d.values()) >= -max_loss and min(di.values()) >= -max_loss
    return ok, {"pixel AUPRC differences": d, "image AP differences": di, "mean difference": st.mean(d.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target-dir", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--weights", required=True, help="template with {n}")
    ap.add_argument("--groups", nargs="+", required=True)
    ap.add_argument("--extra-target-dir", default="", help="template with {t}")
    ap.add_argument("--extra-targets", nargs="*", default=[])
    ap.add_argument("--extra-weights", default="", help="template with {t}")
    ap.add_argument("--extra-label", default="mvtec_dev")
    ap.add_argument("--min-gain", type=float, default=0.005)
    ap.add_argument("--max-loss", type=float, default=0.01)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    from postproc_eval import files_of, load_split
    res = {}
    T = load_split(a.target_dir, a.split)
    for n in a.groups:
        ps = files_of(a.weights, n, "-")
        if not ps:
            print(f"no weights for group {n}", flush=True)
            return 2
        res[n] = group_scores([ps], [T], a.device)
    del T
    if a.extra_target_dir:
        Ts = [load_split(a.extra_target_dir.format(t=t), a.split) for t in a.extra_targets]
        ps = [files_of(a.extra_weights, "-", t) for t in a.extra_targets]
        if not all(ps) or len({len(p) for p in ps}) != 1:
            print("extra group: missing or unequal weights per target", flush=True)
            return 2
        res[a.extra_label] = group_scores(ps, Ts, a.device)
    ok, info = decide(res, a.min_gain, a.max_loss)
    lines = [f"# Flip averaging at inference ({a.split}; single models, mean over the models)", "",
             "| group | models | pixel AUPRC 1 / 2 / 4 views | image AP 1 / 2 / 4 views |", "|---|---|---|---|"]
    for g, v in res.items():
        pa = " / ".join(f"{st.mean(r['pixel AUPRC'] for r in v[k]):.3f}" for k in VIEWS)
        ia = " / ".join(f"{st.mean(r['image AP'] for r in v[k]):.3f}" for k in VIEWS)
        lines.append(f"| {g} | {len(v[1])} | {pa} | {ia} |")
    lines += ["", f"4 views vs 1: pixel AUPRC mean {info['mean difference']:+.3f} ("
              + ", ".join(f"{g} {d:+.3f}" for g, d in info["pixel AUPRC differences"].items()) + "); image AP "
              + ", ".join(f"{g} {d:+.3f}" for g, d in info["image AP differences"].items())
              + f". Rule: mean >= {a.min_gain:+.3f}, no group below {-a.max_loss:+.3f} in either: "
              + ("ADOPTED" if ok else "NOT adopted") + "."]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump({"results": {g: {str(k): r for k, r in v.items()} for g, v in res.items()}, **info, "adopted": ok,
               "args": vars(a)}, open(a.out + ".json", "w", encoding="utf-8"), indent=1)
    print("\n".join(lines), flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
