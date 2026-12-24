"""How much to trim on the RGB data. Step 1, inference only: the trained development models (trained with 10% trimming) scored
with other trimmed shares and with the per-image fence (--trim-fence k), on the validation images.

Arms: fixed shares 2%, 5%, 10% (the models), 20%; fences k = 1.5 and 3 (share per image from its own pass-1 distances,
in [0.5%, 20%]); KolektorSDD2 only: the mask rule, 1.5 x the 90th percentile of the defect share of the defective
training images with a mask, clipped to [2%, 20%].
Groups: KolektorSDD2 N 0 / 53 / 246 (the adopted method, seeds 0-2) on the development validation images;
MVTec AD development models on the development half. Measures: pixel AUPRC; KolektorSDD2 image
AP (mean of the 256 largest logits), MVTec AD image AUROC (maximum after a Gaussian blur, sigma 4).
Decision for step 2 (retraining with --trim-fence 1.5; fixed now): go if fence 1.5's mean pixel AUPRC over the four
groups is >= that of 10% - 0.005, no group lower by more than 0.02, and the mean image measure >= that of 10% - 0.005.
The models were trained with 10%, so this step favours 10%; the retraining is the real test.
"""
from __future__ import annotations

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import statistics as st  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

import train_gnrx as TG  # noqa: E402
from cnrx.evaluate import auprc, auroc  # noqa: E402

CATS = ["carpet", "grid", "leather", "tile", "wood"]


def arms(mask_rule: float | None) -> dict:
    a = {f"trim {t:.0%}": ("fixed", t) for t in (0.02, 0.05, 0.10, 0.20)}
    a.update({f"fence {k:g}": ("fence", k) for k in (1.5, 3.0)})
    if mask_rule is not None:
        a[f"mask rule ({mask_rule:.1%})"] = ("fixed", mask_rule)
    return a


def mask_rule_share(train_pt: str) -> tuple[float, dict]:
    d = torch.load(train_pt, weights_only=False)
    Y = d["Y"].bool()
    vc = bool(d.get("valid_channel", False))
    V = d["X"][:, -1].bool() if vc else torch.ones_like(Y)
    sh = (Y & V).flatten(1).sum(1).double() / V.flatten(1).sum(1).double()
    sh = sh[sh > 0]
    q90 = float(torch.quantile(sh, 0.9))
    return min(0.20, max(0.02, 1.5 * q90)), {"defective images": int(len(sh)), "median share": float(sh.median()),
                                             "q90 share": q90, "max share": float(sh.max())}


@torch.no_grad()
def maps(net, X, device, kind, val, bs=4):
    TG.TRIM_FENCE[0] = val if kind == "fence" else 0.0
    net.trim = 1.0 - val if kind == "fixed" else net.trim
    H, W = X.shape[2:]
    return torch.cat([net(X[i:i + bs].to(device)).view(-1, H, W).float().cpu() for i in range(0, len(X), bs)])


def ksdd2_group(weights, ksdd2, device, A):
    from postproc_eval import load_split
    from cnrx.image_metrics import average_precision as ap, topk_score
    va = load_split(ksdd2, "validation")
    X, Y, V = va["X"], va["Y"], va["V"]
    ydef = Y.flatten(1).any(1)
    out = []
    for p in sorted(glob.glob(weights)):
        net = TG.load_weights(p, device)
        r = {"model": Path(p).name, "pixel": {}, "image": {}}
        for name, (kind, val) in A.items():
            s = maps(net, X, device, kind, val)
            r["pixel"][name] = auprc(s[V].double(), Y[V])
            r["image"][name] = ap(topk_score(s, V), ydef)
        TG.TRIM_FENCE[0] = 0.0
        out.append(r)
        print("KSDD2", Path(p).name, {k: round(v, 4) for k, v in r["pixel"].items()}, flush=True)
    return out


def mvtec_group(weights, mvtec_dev, device, A, cats):
    from cnrx.data.textures import load_set
    from eval_mvtec_metrics import image_scores
    per = []
    for t in cats:
        X, Y, _ = load_set(Path(mvtec_dev) / t, "Validation")
        Y = Y.bool()
        ydef = torch.as_tensor(Y.flatten(1).any(1))
        for p in sorted(glob.glob(weights.format(t=t))):
            net = TG.load_weights(p, device)
            r = {"texture": t, "model": Path(p).name, "pixel": {}, "image": {}}
            for name, (kind, val) in A.items():
                s = maps(net, X, device, kind, val)
                r["pixel"][name] = auprc(s.flatten().double(), Y.flatten())
                r["image"][name] = auroc(torch.as_tensor(image_scores(s), dtype=torch.float64), ydef)
            TG.TRIM_FENCE[0] = 0.0
            per.append(r)
            print("MVTec", t, Path(p).name, {k: round(v, 4) for k, v in r["pixel"].items()}, flush=True)
    return per


def summarize(G):
    S = {}
    for g, rows in G.items():
        if g == "MVTec dev":
            by = {}
            for r in rows:
                by.setdefault(r["texture"], []).append(r)
            rows = [{m: {k: st.mean(x[m][k] for x in rs) for k in rs[0][m]} for m in ("pixel", "image")}
                    for rs in by.values()]
        S[g] = {m: {k: st.mean(r[m][k] for r in rows) for k in rows[0][m]} for m in ("pixel", "image")}
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ksdd2", required=True)
    ap.add_argument("--ksdd2-train", required=True, help="train.pt of the development split (mask rule)")
    ap.add_argument("--ksdd2-weights", nargs="+", required=True, help="N=glob, one per group")
    ap.add_argument("--mvtec-dev", required=True)
    ap.add_argument("--mvtec-weights", required=True)
    ap.add_argument("--categories", nargs="+", default=CATS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rule, info = mask_rule_share(a.ksdd2_train)
    print("mask rule:", rule, info, flush=True)
    G = {}
    for pat in a.ksdd2_weights:
        n, w = pat.split("=", 1)
        G[f"KSDD2 N {n}"] = ksdd2_group(w, a.ksdd2, a.device, arms(rule))
    G["MVTec dev"] = mvtec_group(a.mvtec_weights, a.mvtec_dev, a.device, arms(None), a.categories)
    S = summarize(G)
    names = list(arms(None))
    L = ["# Trimmed share on the RGB development models (inference only; models trained with 10%)", "",
         f"KolektorSDD2 mask rule: {rule:.1%} ({info})", "",
         "| Group | measure | " + " | ".join(names) + " | mask rule |", "|---|---|" + "---|" * (len(names) + 1)]
    for g, v in S.items():
        for m in ("pixel", "image"):
            mr = [k for k in v[m] if k.startswith("mask rule")]
            L.append(f"| {g} | {m} | " + " | ".join(f"{v[m][k]:.4f}" for k in names)
                     + f" | {v[m][mr[0]]:.4f} |" if mr else f"| {g} | {m} | " + " | ".join(f"{v[m][k]:.4f}" for k in names) + " | - |")
    dp = [S[g]["pixel"]["fence 1.5"] - S[g]["pixel"]["trim 10%"] for g in S]
    di = [S[g]["image"]["fence 1.5"] - S[g]["image"]["trim 10%"] for g in S]
    go = st.mean(dp) >= -0.005 and min(dp) >= -0.02 and st.mean(di) >= -0.005
    L += ["", f"fence 1.5 vs 10%: mean pixel {st.mean(dp):+.4f} (worst {min(dp):+.4f}), mean image {st.mean(di):+.4f}; "
          f"step 2 (retraining with --trim-fence 1.5): {'GO' if go else 'NO'}"]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"groups": G, "summary": S, "mask rule": [rule, info], "go": go},
                                                   indent=1, default=float))
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(0 if go else 3)


if __name__ == "__main__":
    main()
