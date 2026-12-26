"""Reproduce every experiment of the paper with the frozen GN-RX, the competitors' own code, and the current datasets. One job list for all machines; a profile sets the GPU-dependent options (models per pack, the
SuperSimpleNet micro-batch, the speed factors of the time estimate). Each job is one command; a finished job leaves a
marker file, so a stopped run resumes where it stopped. The test splits are read once per model, as in the paper; the
second readings (ensembles, flipped views, binary masks) are the evaluation stage, run after the models exist.

  python scripts/setup_competitors.py                            # once: the code of the two trained competitors
  python scripts/reproduce.py --profile 12gb --check             # is everything there? (seconds; no run)
  python scripts/reproduce.py --profile 12gb --smoke             # a short rehearsal of every kind of job (about 1 h)
  python scripts/reproduce.py --profile 12gb --estimate          # hours per stage on this profile, no run
  python scripts/reproduce.py --profile 12gb --list              # every command, no run
  python scripts/reproduce.py --profile 12gb                     # run everything (resumes)
  python scripts/reproduce.py --profile 32gb --stages gnrx eval  # selected stages only
  python scripts/reproduce.py --profile h100 --with-screens      # also the validation studies cited in the text
  python scripts/reproduce.py --profile 8gb --practical          # GN-RX only on a small GPU (peak memory, cost)

Profiles: 8gb (e.g. RTX 4060 Ti 8 GB, RTX 3070), 12gb (RTX 3080 Ti, the paper's second workstation), 32gb (RTX 5090,
the paper's first workstation), h100 (NVIDIA H100 80 GB). The wrappers reproduce_<profile>.bat / .sh call this script.

A run of several days (23 Dec 2026; scripts/repro_safety.py). To go on after any stop - a power failure, a restart of
the system, Ctrl+C, a closed terminal - give the same command again: finished jobs are skipped, and the training
scripts skip their finished models. The runner
  checks packages, GPU, data, competitor code and disk space before the first job, and stops there if something is missing;
  allows one run per output folder, and blocks the automatic sleep of the machine while it runs;
  renames files that a power failure cut off (*.broken) and computes them again;
  retries a failed job once, and stops one that takes much longer than estimated (--time-limit);
  goes on after a failed job, but holds back the evaluations that need its results, so no number comes from a part of
  the models; the next start repeats only what is missing;
  stops with a message if the GPU no longer answers or the disk is almost full, instead of failing job after job.
Messages also go to <runs>/run.log, the state of every job to <runs>/summary.txt, the versions to <runs>/environment.json.

External code and data (paths relative to the Code folder; override with the options below):
  ../Data/Real          KolektorSDD2, KolektorSDD, MVTecAD, ABU, SanDiego, HYDICE_Urban (.mat)
  ../Data/External      DTD (simulated anomalies), efficientad (the EfficientAD-S teacher weights)
  --bozic-repo          mixed-segdec-net-comind2021 (Bozic et al., their code; its splits/KSDD are the KolektorSDD folds),
                        its venv python: --bozic-python
  --bozic-small-repo    the same with every channel count x 0.0375 (size-matched; scripts/ssn_shim is not needed)
  --ssn-repo            SuperSimpleNet (its code), its venv python: --ssn-python (anomalib replaced by scripts/ssn_shim)

Memory: on 8 and 12 GB the training images stay in CPU memory (GNRX_POOL_CPU=1, as the paper's 12 GB runs), and GN-RX
on KolektorSDD (180 models; 504 x 1288 images) does not fit even one model at a time (measured on the RTX 3080 Ti), so
those profiles skip it and the evaluations that need it (ens_ksdd_*, stats_ksdd): run it on a 32 GB or larger GPU,
e.g. --profile 32gb --only ksdd "ksdd_fold*" "ens_ksdd_*". Of the 510 competitor models and fits, SuperSimpleNet's
published batch of 32 fits only the H100 (it needs more than 32 GB), so the other profiles accumulate micro-batches
(8 GB: 4 x 8; 12 and 32 GB: 8 x 4, as in the paper; same number and size of updates, batch norms see the
micro-batch; on the RTX 5090, 16 x 2 filled 31.6 GB and ran 3.7 times slower, 153 against 41 s per epoch); DRAEM's recipe (batch 8 at
256 x 256, 97M parameters) is borderline on 8 GB and is skipped there unless --force-draem (a smaller batch would change
its recipe). Experiment counts (trained models or fits): GN-RX 388 (KolektorSDD2 50, KolektorSDD 180, MVTec AD 50,
ablations 63 (105 on the H100: five seeds), hyperspectral 45); competitors 510 (real defects 360, hyperspectral 150), plus untrained RX and kernel RX.

Time estimate: minutes per job on the RTX 5090 (measured on the paper's workstations where available, otherwise
scaled from the RTX 3080 Ti), times a factor per job kind and profile (FACTORS). The 8 GB and H100 factors are
estimates, not measurements. CPU jobs (statistics, timing on one core, tables) take the same time everywhere.
Run end to end on 12 and 32 GB, 2-9 Dec 2026.
"""
from __future__ import annotations

import argparse
import contextlib
import fnmatch
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repro_safety as safe  # noqa: E402
import setup_competitors as competitors  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

PROFILES = {
    #        GN-RX models per pack: KolektorSDD2, KolektorSDD, MVTec AD; SuperSimpleNet micro-batch x accumulation
    # pool_cpu: GNRX_POOL_CPU=1 (training images in CPU memory, as the paper's 12 GB runs); ksdd: GN-RX on KolektorSDD
    # (its 504 x 1288 images do not fit 12 GB even one model at a time; the paper trained them on the 32 GB machine)
    "8gb":  {"pack_k2": 1, "pack_k": 1, "pack_mv": 1, "ssn_batch": 4, "ssn_accum": 8, "pool_cpu": True, "ksdd": False, "gpu": "8 GB GPU"},
    "12gb": {"pack_k2": 2, "pack_k": 1, "pack_mv": 2, "ssn_batch": 8, "ssn_accum": 4, "pool_cpu": True, "ksdd": False, "gpu": "RTX 3080 Ti 12 GB"},
    "32gb": {"pack_k2": 2, "pack_k": 1, "pack_mv": 2, "ssn_batch": 8, "ssn_accum": 4, "pool_cpu": False, "ksdd": True, "gpu": "RTX 5090 32 GB"},
    "h100": {"pack_k2": 8, "pack_k": 4, "pack_mv": 8, "ssn_batch": 32, "ssn_accum": 1, "pool_cpu": False, "ksdd": True, "gpu": "H100 80 GB",
             "abl_seeds": 5},
}
# time factor against the RTX 5090 per job kind (gnrx: packed GN-RX training; cnn: baselines with their own code;
# ssn: SuperSimpleNet; infer: evaluation and second readings on the GPU; cpu: CPU only)
FACTORS = {
    "8gb":  {"gnrx": 3.8, "cnn": 2.2, "ssn": 2.5, "infer": 2.0, "cpu": 1.0},
    "12gb": {"gnrx": 1.9, "cnn": 1.7, "ssn": 1.7, "infer": 1.6, "cpu": 1.0},
    "32gb": {"gnrx": 1.0, "cnn": 1.0, "ssn": 1.0, "infer": 1.0, "cpu": 1.0},
    "h100": {"gnrx": 0.6, "cnn": 0.7, "ssn": 0.6, "infer": 0.8, "cpu": 1.0},
}
STAGES = ["data", "gnrx", "ablations", "hsi", "baselines", "ssn", "eval", "cost", "tables", "screens", "practical"]
STAGE_TITLES = {"data": "Data sets", "gnrx": "GN-RX final models", "ablations": "Ablations (KolektorSDD2 validation)",
                "hsi": "Hyperspectral scenes", "baselines": "Baselines (own code)", "ssn": "SuperSimpleNet retrained",
                "eval": "Evaluation, ensembles, binary masks, statistics", "cost": "Cost and timing (idle machine)",
                "tables": "Tables and figures", "screens": "Validation studies cited in the text (optional)",
                "practical": "GN-RX on a small GPU (--practical)"}
MVT = ["carpet", "grid", "leather", "tile", "wood"]
K2 = ["0", "16", "53", "126", "246"]
KS = ["0", "5", "10", "15", "20", "33"]


# every job: unbuffered output, and UTF-8 for files and the redirected console (on Windows the default code page
# cp1252 cannot write names such as "Bozic" with its diacritics: stats_ksdd2 and stats_ksdd failed on the 32 GB run, 8 Dec)
JOB_ENV = {"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
FILE_SUFFIXES = (".pdf", ".png", ".json", ".jsonl", ".md", ".tex", ".npz", ".csv")


OUT_OPTIONS = ("--out", "--tex", "--json", "--md", "--png")


def out_dir(j) -> None:
    """Create the folder of every file given after an output option (--out, --tex, --json, --md, --png): the figure
    scripts and ksdd_stats.py --tex write into it and do not create it (the tables/fig_* jobs and stats_ksdd failed on
    the 32 GB run, 8-9 Dec)."""
    for i, v in enumerate(j.cmd[:-1]):
        if v in OUT_OPTIONS:
            o = Path(j.cmd[i + 1])
            if o.suffix.lower() in FILE_SUFFIXES:
                (Path(j.cwd or ROOT) / o).parent.mkdir(parents=True, exist_ok=True)


@dataclass
class Job:
    stage: str
    name: str
    cmd: list
    minutes: float          # on the RTX 5090
    kind: str               # gnrx | cnn | ssn | infer | cpu
    note: str = ""
    cwd: str = ""
    env: dict = field(default_factory=dict)


def jobs(a) -> list[Job]:
    P, py, R, S = PROFILES[a.profile], [sys.executable], a.runs, "../Data/Suite"
    W = ["--mixed", "--pyramid", "4", "--dilate", "--img-topk", "256", "--epochs", "200"]
    WM = ["--refine", "headg", "--pyramid", "4", "--dilate", "--img-topk", "256", "--sa", "--epochs", "420"]
    J: list[Job] = []

    def add(stage, name, cmd, minutes, kind, note="", cwd="", env=None):
        env = dict(env or {})
        if P["pool_cpu"] and kind in ("gnrx", "infer"):
            env["GNRX_POOL_CPU"] = "1"
        J.append(Job(stage, name, [str(c) for c in cmd], minutes, kind, note, cwd, env))

    # ---- data (README "Reproducing the paper"); first everything that needs the internet
    add("data", "downloads", py + ["scripts/prepare_downloads.py"], 10, "cpu", "DTD, ImageNet weights, EfficientAD-S teacher")
    add("data", "ksdd2_dev", py + ["scripts/make_ksdd2_sets.py", "--src", "../Data/Real/KolektorSDD2", "--out", f"{S}/real"], 5, "cpu")
    add("data", "ksdd2_full", py + ["scripts/make_ksdd2_sets.py", "--src", "../Data/Real/KolektorSDD2", "--out", f"{S}/real_full", "--val", "0"], 5, "cpu")
    add("data", "ksdd", py + ["scripts/make_ksdd_sets.py", "--src", "../Data/Real/KolektorSDD", "--splits", f"{a.bozic_repo}/splits/KSDD", "--out", f"{S}/real_ksdd"], 3, "cpu")
    add("data", "mvtec", py + ["scripts/make_mvtec_sets.py", "--src", "../Data/Real/MVTecAD", "--out", f"{S}/real/MVTec_256"], 5, "cpu")
    add("data", "mvtec_dev", py + ["scripts/make_dev_split.py", "--src", f"{S}/real/MVTec_256", "--out", f"{S}/real/MVTec_256_dev"], 2, "cpu")

    # ---- GN-RX finals: seeds 0-4 (main tables) and 5-9 (ten-seed ensembles); refinement only below 50 masks
    for n in K2:
        ref = "headg" if int(n) < 50 else "none"
        for seeds, tag in ((["0", "1", "2", "3", "4"], "a"), (["5", "6", "7", "8", "9"], "b")):
            add("gnrx", f"ksdd2_N{n}_{tag}", py + ["scripts/train_gnrx.py", "--final", *W, "--refine", ref, "--pack", P["pack_k2"],
                "--sets", f"{S}/real_full", "--materials", "KSDD2", "--seeds", *seeds, "--seg-split", n,
                "--out", f"{R}/gnrx/ksdd2/seg{n}", "--save-weights", "--workers", "1"], 5 * 6.5, "gnrx", "")
    for f in ("0", "1", "2"):
        for seeds, tag in ((["0", "1", "2", "3", "4"], "a"), (["5", "6", "7", "8", "9"], "b")):
            add("gnrx", f"ksdd_fold{f}_{tag}", py + ["scripts/ksdd2_final.py", "--frozen", " ".join(W + ["--refine", "headg", "--pack", str(P["pack_k"])]),
                "--sets", f"{S}/real_ksdd/fold{f}", "--material", "KSDD", "--splits", *KS, "--seeds", *seeds,
                "--out", f"{R}/gnrx/ksdd/fold{f}", "--k", "256"], 6 * 5 * 5.6, "gnrx", "")
    for seeds, tag in ((["0", "1", "2", "3", "4"], "a"), (["5", "6", "7", "8", "9"], "b")):
        add("gnrx", f"mvtec_{tag}", py + ["scripts/train_gnrx.py", "--final", *WM, "--pack", P["pack_mv"],
            "--sets", f"{S}/real/MVTec_256", "--materials", *MVT, "--seeds", *seeds, "--save-weights",
            "--out", f"{R}/gnrx/mvtec", "--workers", "1"], 25 * 6, "gnrx", "")

    # ---- ablations (tab:ablation; three seeds on the development split as in the paper; on the H100 five seeds:
    # the 3-seed reruns differed from the paper by up to 0.04 at N = 0; with packs of 8 the five
    # seeds still train in one pass; seeds 0-2 are those of the paper)
    abl = [str(s) for s in range(P.get("abl_seeds", 3))]
    variants = {"refine_on": ["--refine", "headg"], "refine_off": ["--refine", "none"],
                "nohead": ["--model", "nohead", "--refine", "none", "--head-mode", "linear"],
                "nohead_noem": ["--model", "nohead", "--rx", "robust", "--refine", "none", "--head-mode", "linear"],
                "three_scales": ["--refine", "headg", "--pyramid", "3"], "context_off": ["--refine", "headg", "--context", "off"],
                # the adopted model without the EM step (Section V-C): trimmed background only, the
                # refinement below 50 masks as adopted; compare with refine_on at N = 0 and refine_off at N = 53, 246
                "noem": ["--rx", "robust", "--refine"]}
    W0 = [c for c in W if c not in ("--pyramid", "4", "--dilate")]   # no context: these runs had neither option
    for v, opts in variants.items():                    # (--context off does not undo an explicit --pyramid 4 --dilate)
        for n in ("0", "53", "246"):
            opts_n = opts + ["headg" if int(n) < 50 else "none"] if v == "noem" else opts
            add("ablations", f"{v}_N{n}", py + ["scripts/train_gnrx.py", "--final", *(W0 if v == "context_off" else W),
                *opts_n, "--pack", P["pack_k2"],
                "--sets", f"{S}/real", "--materials", "KSDD2", "--seeds", *abl, "--seg-split", n,
                "--out", f"{R}/ablations/{v}/seg{n}", "--save-weights", "--workers", "1"], len(abl) * 5.5, "gnrx", "")

    # ---- hyperspectral scenes (tab:hsi_scenes, tab:ladder, trimmed share)
    add("hsi", "kernel_rx", py + ["scripts/hsi_kernel_rx.py", "--data", "../Data/Real", "--out", f"{R}/hsi/kernel_rx", "--seeds", "0", "1", "2", "3", "4"], 40, "infer")
    add("hsi", "gnrx_untrained", py + ["scripts/hsi_gnrx0.py", "--data", "../Data/Real", "--out", f"{R}/hsi/gnrx0"], 20, "infer")
    add("hsi", "trim_fence", py + ["scripts/trim_sweep_hsi.py", "--data", "../Data/Real", "--out", f"{R}/hsi/trim_sweep", "--seeds", *map(str, range(10))], 40, "infer")
    add("hsi", "deeprx", py + ["scripts/hsi_deeprx.py", "--data", "../Data/Real", "--out", f"{R}/hsi/deeprx", "--seeds", "0", "1", "2"], 60, "cnn")
    add("hsi", "pretrained", py + ["scripts/hsi_pretrained.py", "--data", "../Data/Real", "--out", f"{R}/hsi/pretrained", "--seeds", "0", "1", "2", "--methods", "padim", "patchcore"], 40, "cnn")
    add("hsi", "effad", py + ["scripts/hsi_pretrained.py", "--data", "../Data/Real", "--out", f"{R}/hsi/pretrained", "--seeds", "0", "--methods", "effad", "--effad-steps", "10000"], 120, "cnn")
    add("hsi", "gnrx_trained", py + ["scripts/hsi_gnrx_train.py", "--data", "../Data/Real", "--hsi-out", f"{R}/hsi/trained", "--part", "all", "--seeds", "0", "1", "2", "--frozen", "--tag", "frozen"], 150, "gnrx", "Limitations")

    # ---- baselines with their own code
    bz, bzs, bpy = a.bozic_repo, a.bozic_small_repo, a.bozic_python
    # size-matched copy: every channel count x 0.0375 via SEGDEC_ALPHA (segdec_small/models.py; 1 = the original network);
    # their evaluation scripts read images with cv2, which is in their venv, so they run with the same Python
    for repo, out, tag, alpha in ((bz, "RESULTS", "bozic", "1"), (bzs, "RESULTS_small", "bozic_small", "0.0375")):
        ea = {"SEGDEC_ALPHA": alpha}
        # their train_net.py writes its settings as "key:value" lines and splits them at ":", so a Windows drive letter
        # ("D:\\...") in a path breaks it: the paths are given relative to their repository (the job's cwd)
        rel = lambda p: os.path.relpath(str(p), str(repo)) + os.sep
        res = rel(ROOT / R / "bozic" / out)
        for r in ("1", "2", "3"):
            for n in K2:
                add("baselines", f"{tag}_ksdd2_N{n}_r{r}", [bpy, "-u", "train_net.py", "--GPU=0", "--DATASET=KSDD2",
                    f"--DATASET_PATH={rel(ROOT.parent / 'Data/Real/KolektorSDD2')}", f"--RUN_NAME=N_{n}" + ("" if r == "1" else f"_r{r}"),
                    f"--RESULTS_PATH={res}", "--DILATE=15", "--TRAIN_NUM=-1", f"--NUM_SEGMENTED={n}",
                    "--EPOCHS=50", "--LEARNING_RATE=0.01", "--DELTA_CLS_LOSS=1", "--BATCH_SIZE=1", "--WEIGHTED_SEG_LOSS=True",
                    "--WEIGHTED_SEG_LOSS_P=2", "--WEIGHTED_SEG_LOSS_MAX=3", f"--DYN_BALANCED_LOSS={n != '0'}",
                    "--GRADIENT_ADJUSTMENT=True", "--FREQUENCY_SAMPLING=True"], 7, "cnn", "their code, bozic_ksdd2.bat", cwd=repo, env=ea)
            for n in KS:
                for f in ("0", "1", "2"):
                    lr, dl, dyn = ("0.01", "1", "False") if n == "0" else ("1", "0.01", "True")
                    add("baselines", f"{tag}_ksdd_N{n}_r{r}_f{f}", [bpy, "-u", "train_net.py", "--GPU=0", "--DATASET=KSDD",
                        f"--DATASET_PATH={rel(ROOT.parent / 'Data/Real/KolektorSDD')}", f"--RUN_NAME=N_{n}_r{r}",
                        f"--RESULTS_PATH={res}", "--DILATE=7", "--TRAIN_NUM=33", f"--NUM_SEGMENTED={n}",
                        f"--FOLD={f}", "--EPOCHS=50", f"--LEARNING_RATE={lr}", f"--DELTA_CLS_LOSS={dl}", "--BATCH_SIZE=1",
                        "--WEIGHTED_SEG_LOSS=True", "--WEIGHTED_SEG_LOSS_P=2", "--WEIGHTED_SEG_LOSS_MAX=1",
                        f"--DYN_BALANCED_LOSS={dyn}", "--GRADIENT_ADJUSTMENT=True", "--FREQUENCY_SAMPLING=True",
                        "--VALIDATE=True", "--VALIDATE_ON_TEST=True"], 4.5, "cnn", "their code, s73-s76", cwd=repo, env=ea)
        runs2 = [f"N_{n}" + ("" if r == "1" else f"_r{r}") for r in ("1", "2", "3") for n in K2]
        add("baselines", f"{tag}_ksdd2_eval", [bpy, "scripts/eval_bozic_ksdd2.py", "--repo", repo, "--results", f"{R}/bozic/{out}/KSDD2",
            "--data", "../Data/Real/KolektorSDD2", "--runs", *runs2, "--out", f"{R}/{tag}_ksdd2_eval3.json", "--require-all"], 15, "infer", env=ea)
        runsk = [f"N_{n}_r{r}" for r in ("1", "2", "3") for n in KS]
        add("baselines", f"{tag}_ksdd_eval", [bpy, "scripts/eval_bozic_ksdd.py", "--repo", repo, "--results", f"{R}/bozic/{out}/KSDD",
            "--data", "../Data/Real/KolektorSDD", "--splits", f"{repo}/splits/KSDD", "--runs", *runsk, "--out", f"{R}/{tag}_ksdd_eval.json", "--require-all"], 15, "infer", env=ea)
    add("baselines", "pw_ksdd2", py + ["scripts/pw_ksdd2.py", "--sets", f"{S}/real_full", "--out", f"{R}/pw_ksdd2", "--splits", "246", "16", "--seeds", "0", "1", "2", "3", "4"], 60, "cnn", "PW S, PW tiny")
    add("baselines", "pw_ksdd2_large", py + ["scripts/pw_ksdd2.py", "--sets", f"{S}/real_full", "--out", f"{R}/pw_ksdd2", "--splits", "246", "16", "--seeds", "0", "1", "2", "--models", "PW L", "U-Net L"], 90, "cnn", "PW L, U-Net L")
    for f in ("0", "1", "2"):
        add("baselines", f"pw_ksdd_fold{f}", py + ["scripts/pw_ksdd2.py", "--sets", f"{S}/real_ksdd/fold{f}", "--material", "KSDD", "--out", f"{R}/pw_ksdd/fold{f}",
            "--splits", "5", "10", "20", "33", "--seeds", "0", "1", "2"], 40, "cnn", "PW S, PW tiny")
        add("baselines", f"zero_ksdd_fold{f}", py + ["scripts/ksdd2_zero.py", "--sets", f"{S}/real_ksdd/fold{f}", "--material", "KSDD", "--out", f"{R}/ksdd_zero/fold{f}",
            "--seeds", "0", "1", "2", "--net-size", "560", "224"], 30, "cnn", "PaDiM, PatchCore")
        # KolektorSDD: EfficientAD-S in square tiles, one seed per fold, as in the paper (Section IV-B)
        add("baselines", f"effad_ksdd_fold{f}", py + ["scripts/efficientad.py", "--data", "ksdd2", "--material", "KSDD", "--tiles", "--sets", f"{S}/real_ksdd/fold{f}",
            "--seeds", "0", "--out", f"{R}/effad_ksdd/fold{f}"], 50, "cnn")
    add("baselines", "zero_ksdd2", py + ["scripts/ksdd2_zero.py", "--sets", f"{S}/real_full", "--out", f"{R}/ksdd2_zero", "--seeds", "0", "1", "2"], 40, "cnn", "PaDiM, PatchCore")
    add("baselines", "effad_ksdd2", py + ["scripts/efficientad.py", "--data", "ksdd2", "--sets", f"{S}/real_full", "--seeds", "0", "1", "2", "--out", f"{R}/effad_ksdd2"], 3 * 60, "cnn")
    # KolektorSDD2 in three square tiles (shape kept), three seeds, as in the paper's results text
    add("baselines", "effad_ksdd2_tiles", py + ["scripts/efficientad.py", "--data", "ksdd2", "--tiles", "--sets", f"{S}/real_full", "--seeds", "0", "1", "2",
        "--out", f"{R}/effad_ksdd2_tiles"], 3 * 60, "cnn")
    add("baselines", "zero_mvtec", py + ["scripts/train_zero_baselines.py", "--sets", f"{S}/real/MVTec_256", "--materials", *MVT, "--methods", "padim", "patchcore",
        "--seeds", "0", "1", "2", "3", "4", "--out", f"{R}/heldout_none"], 60, "cnn", "")
    for s in "01234":
        add("baselines", f"effad_mvtec_s{s}", py + ["scripts/efficientad.py", "--data", "mvtec", "--sets", f"{S}/real/MVTec_256_dev", "--categories", *MVT,
            "--seeds", s, "--cal-sets", f"{S}/real/MVTec_256", "--out", f"{R}/effad_mvtec"], 95, "cnn", "")
    add("baselines", "draem_carpet", py + ["scripts/train_zero_baselines.py", "--sets", f"{S}/real/MVTec_256", "--materials", "carpet", "--methods", "draem",
        "--seeds", "0", "--draem-epochs", "700", "--out", f"{R}/draem_mvtec"], 290, "cnn", "")

    # ---- SuperSimpleNet retrained (its code; three runs at N = 0 and 246)
    for r in ("1", "2", "3"):
        for n in ("0", "246"):
            add("ssn", f"ssn_N{n}_r{r}", [a.ssn_python, "scripts/train_ssn_ksdd2.py", "--repo", a.ssn_repo, "--data", "../Data/Real", "--n", n, "--run", r,
                "--batch", P["ssn_batch"], "--accum", P["ssn_accum"], "--out", f"{R}/ssn"], 210, "ssn", "")
    add("ssn", "ssn_eval", [a.ssn_python, "scripts/eval_ssn_ksdd2.py", "--repo", a.ssn_repo, "--results", f"{R}/ssn", "--data", "../Data/Real/KolektorSDD2",
        "--out", f"{R}/ssn_ksdd2_eval.json"], 10, "infer")

    # ---- evaluation: ensembles and flipped views (second readings), operating points, maps, binary masks, statistics
    kw = f"{R}/gnrx/ksdd2/seg{{n}}/KSDD2/weights/*.pt"
    for v in ("1", "4"):
        add("eval", f"ens_ksdd2_v{v}", py + ["scripts/ensemble_curve.py", "--target-dir", f"{S}/real_full/KSDD2", "--weights", kw, "--groups", *K2,
            "--sizes", "1", "4", "8", "--max-subsets", "10", "--views", v, "--out", f"{R}/ens_ksdd2_v{v}.json"], 25, "infer", "tab:ensemble")
        add("eval", f"ens_ksdd_v{v}", py + ["scripts/ensemble_curve.py", "--target-dir", f"{S}/real_ksdd/fold{{t}}/KSDD", "--targets", "0", "1", "2",
            "--weights", f"{R}/gnrx/ksdd/fold{{t}}/seg{{n}}/KSDD/weights/*.pt", "--groups", *KS, "--sizes", "1", "4", "8", "10", "--max-subsets", "10",
            "--views", v, "--out", f"{R}/ens_ksdd_v{v}.json"], 30, "infer")
        add("eval", f"ens_mvtec_v{v}", py + ["scripts/ensemble_curve.py", "--target-dir", f"{S}/real/MVTec_256_dev/{{t}}", "--targets", *MVT, "--split", "test", "--mvtec",
            "--weights", f"{R}/gnrx/mvtec/{{t}}/weights/*.pt", "--sizes", "1", "4", "8", "--max-subsets", "10", "--views", v, "--out", f"{R}/ens_mvtec_v{v}.json"], 25, "infer", "tab:mvtec")
    add("eval", "operating_points", py + ["scripts/postproc_eval.py", "apply", "--sigma", "0", "--ens-size", "4", "--target-dir", f"{S}/real_full/KSDD2",
        "--weights", kw, "--groups", "0", "16", "246", "--out", f"{R}/operating_points.json"], 20, "infer")
    add("eval", "maps", py + ["scripts/export_maps.py", "--ksdd2-runs", f"{R}/gnrx/ksdd2", "--ksdd2-sets", f"{S}/real_full", "--ksdd2-splits", "0", "246",
        "--out", f"{R}/maps_fin", "--device", "cpu"], 10, "cpu")
    add("eval", "mvtec_zero_metrics", py + ["scripts/eval_mvtec_metrics.py", "--sets", f"{S}/real/MVTec_256_dev", "--runs", f"{R}/heldout_none",
        "--models", "PaDiM", "PatchCore", "--seeds", "0", "1", "2", "3", "4", "--out", f"{R}/heldout_zero"], 20, "infer")
    add("eval", "draem_metrics", py + ["scripts/eval_mvtec_metrics.py", "--sets", f"{S}/real/MVTec_256_dev", "--runs", f"{R}/draem_mvtec",
        "--models", "DRAEM, 700 epochs", "--categories", "carpet", "--seeds", "0", "--flat", "--out", f"{R}/draem_metrics", "--device", "cpu"], 10, "cpu")
    add("eval", "cfar_mvtec", py + ["scripts/cfar_eval.py", "mvtec", "--test-sets", f"{S}/real/MVTec_256_dev", "--cal-sets", f"{S}/real/MVTec_256",
        "--gnrx", f"{R}/gnrx/mvtec/{{t}}/weights/*.pt", "--baselines", "PaDiM", "PatchCore", "--seeds", "0", "1", "2",
        "--effad-maps", f"{R}/effad_mvtec", "--out", f"{R}/cfar_mvtec"], 60, "infer", "tab:cfar")
    add("eval", "cfar_ksdd2", py + ["scripts/cfar_eval.py", "ksdd2", "--target-dir", f"{S}/real_full/KSDD2", "--weights", kw,
        "--groups", "0", "53", "246", "--out", f"{R}/cfar_ksdd2"], 30, "infer", "the paper calibrates on the development models")
    add("eval", "cfar_hsi", py + ["scripts/cfar_eval.py", "hsi", "--data", "../Data/Real", "--out", f"{R}/cfar_hsi", "--device", "cpu"], 20, "cpu")
    add("eval", "stats_ksdd2", py + ["scripts/ksdd2_stats.py", "--root", R, "--gnrx", *[f"{n}=gnrx/ksdd2/seg{n}/KSDD2/results_s[0-4].json" for n in K2],
        "--bozic", f"{R}/bozic_ksdd2_eval3.json", "--small", f"{R}/bozic_small_ksdd2_eval3.json", "--ssn", f"{R}/ssn_ksdd2_eval.json",
        "--out", f"{R}/ksdd2_stats"], 2, "cpu")
    add("eval", "stats_ksdd", py + ["scripts/ksdd_stats.py", "--gnrx", f"{R}/gnrx/ksdd", "--bozic", f"{R}/bozic_ksdd_eval.json",
        "--small", f"{R}/bozic_small_ksdd_eval.json", "--pw", f"{R}/pw_ksdd", "--out", f"{R}/ksdd_stats", "--tex", f"{R}/tables/tab_ksdd.tex"], 2, "cpu")

    # ---- cost and timing (idle machine; tab:ksdd2_cost, Section Cost)
    WK = " ".join(W + ["--refine", "headg", "--pack", "2"])
    add("cost", "gnrx_cost", py + ["scripts/gnrx_cost.py", "--frozen", WK, "--sizes", "128", "256", "384", "768", "--step-size", "128", "--out", f"{R}/cost_wide"], 20, "infer")
    add("cost", "time_ksdd2", py + ["scripts/time_ksdd2.py", "--frozen", WK, "--out", f"{R}/cost_time_ksdd2"], 10, "infer")
    add("cost", "time_ksdd2_cpu", py + ["scripts/time_ksdd2_cpu.py", "--frozen", WK, "--bozic-repo", bz, "--ssn-repo", a.ssn_repo, "--threads", "1", "0",
        "--out", f"{R}/cost_time_cpu"], 30, "cpu")
    add("cost", "time_baselines", py + ["scripts/time_baselines.py", "--gnrx-256", " ".join(WM), "--gnrx-ksdd2", WK, "--out", f"{R}/cost_baselines"], 15, "infer")

    # ---- tables and figures
    add("tables", "appendix", py + ["scripts/make_appendix_tables.py", "--runs", R, "--layout", "repro", "--out", f"{R}/tables",
        "--json", f"{R}/tables/appendix.json"], 2, "cpu")
    add("tables", "fig_labels", py + ["scripts/fig_labels.py", "--out", f"{R}/figures/labels.pdf"], 1, "cpu")
    add("tables", "fig_size", py + ["scripts/fig_size.py", "--out", f"{R}/figures/size_accuracy.pdf"], 1, "cpu")
    add("tables", "fig_scale", py + ["scripts/fig_scale.py", "--out", f"{R}/figures/scale.pdf"], 1, "cpu")
    add("tables", "fig_maps", py + ["scripts/fig_maps.py", "--maps", f"{R}/maps_fin", "--no-synthetic", "--out", f"{R}/figures/maps.pdf"], 1, "cpu")

    # ---- optional: the validation studies the text cites
    if a.with_screens:
        for n in ("53", "126", "246"):
            for ref in ("headg", "none"):
                add("screens", f"refine_rule_N{n}_{ref}", py + ["scripts/train_gnrx.py", "--final", *W, "--refine", ref, "--pack", P["pack_k2"],
                    "--sets", f"{S}/real", "--materials", "KSDD2", "--seeds", "3", "4", "5", "--seg-split", n,
                    "--out", f"{R}/screens/refine_{ref}/seg{n}", "--workers", "1"], 3 * 5.5, "gnrx", "")
        for n in ("0", "53", "246"):
            add("screens", f"width16_N{n}", py + ["scripts/train_gnrx.py", "--final", *W, "--width", "16", "--refine", "headg" if n == "0" else "none",
                "--pack", "1", "--sets", f"{S}/real", "--materials", "KSDD2", "--seeds", "0", "1", "2", "--seg-split", n,
                "--out", f"{R}/screens/w16/seg{n}", "--workers", "1"], 3 * 8.5, "gnrx", "")
        add("screens", "trim_rgb", py + ["scripts/trim_sweep_rgb.py", "--ksdd2", f"{S}/real/KSDD2", "--ksdd2-train", f"{S}/real/KSDD2/train.pt",
            "--ksdd2-weights", f"0={R}/ablations/refine_on/seg0/KSDD2/weights/*.pt",
            *(f"{n}={R}/ablations/refine_off/seg{n}/KSDD2/weights/*.pt" for n in ("53", "246")),
            "--mvtec-dev", f"{S}/real/MVTec_256_dev", "--mvtec-weights", f"{R}/gnrx/mvtec/{{t}}/weights/*.pt",
            "--out", f"{R}/screens/trim_rgb"], 60, "infer", "")

    # ---- optional (--practical, for an 8 GB GPU): GN-RX only. Seeds 0-2 of the final KolektorSDD2 models with 0, 53 and 246 masks and seed 0 of
    # the MVTec AD textures (the settings and seeds of the final models, so the 12 and 32 GB runs give the comparison
    # seed by seed), the untrained model on the hyperspectral scenes, binary masks, and the cost. Each job runs under
    # scripts/peak_gpu.py, which records its peak GPU memory and wall time in <runs>/gpu_peak/<job>.json.
    if getattr(a, "practical", False):
        def pk(name, cmd):
            return py + ["scripts/peak_gpu.py", "--fast", "--out", f"{R}/gpu_peak/{name}.json", "--"] + cmd
        for n in ("0", "53", "246"):
            ref = "headg" if int(n) < 50 else "none"
            add("practical", f"p_ksdd2_N{n}", pk(f"ksdd2_N{n}", py + ["scripts/train_gnrx.py", "--final", *W, "--refine", ref,
                "--pack", P["pack_k2"], "--sets", f"{S}/real_full", "--materials", "KSDD2", "--seeds", "0", "1", "2", "--seg-split", n,
                "--out", f"{R}/gnrx/ksdd2/seg{n}", "--save-weights", "--workers", "1"]), 3 * 6.5, "gnrx", "seeds 0-2 of ksdd2_N*_a")
        add("practical", "p_mvtec", pk("mvtec", py + ["scripts/train_gnrx.py", "--final", *WM, "--pack", P["pack_mv"],
            "--sets", f"{S}/real/MVTec_256", "--materials", *MVT, "--seeds", "0", "--save-weights", "--out", f"{R}/gnrx/mvtec",
            "--workers", "1"]), 5 * 6, "gnrx", "seed 0 of mvtec_a")
        add("practical", "p_hsi_untrained", pk("hsi_untrained", py + ["scripts/hsi_gnrx0.py", "--data", "../Data/Real",
            "--out", f"{R}/hsi/gnrx0"]), 20, "infer")
        add("practical", "p_cfar_ksdd2", pk("cfar_ksdd2", py + ["scripts/cfar_eval.py", "ksdd2", "--target-dir", f"{S}/real_full/KSDD2",
            "--weights", kw, "--groups", "0", "53", "246", "--out", f"{R}/cfar_ksdd2"]), 30, "infer")
        add("practical", "p_gnrx_cost", pk("gnrx_cost", py + ["scripts/gnrx_cost.py", "--frozen", WK, "--sizes", "128", "256", "384", "768",
            "--step-size", "128", "--out", f"{R}/cost_wide"]), 20, "infer")
        add("practical", "p_time_ksdd2", pk("time_ksdd2", py + ["scripts/time_ksdd2.py", "--frozen", WK, "--out", f"{R}/cost_time_ksdd2"]),
            10, "infer")
    return J


def estimate(J: list[Job], profile: str) -> dict:
    f = FACTORS[profile]
    out = {}
    for j in J:
        out[j.stage] = out.get(j.stage, 0.0) + j.minutes * f[j.kind] / 60
    return out


def select(J: list[Job], a) -> tuple[list[Job], list[str]]:
    """The jobs of this run and the names left out for memory: the stage filter, what the profile cannot hold (DRAEM on
    8 GB unless --force-draem; GN-RX on KolektorSDD and the evaluations that need it below 32 GB), then --only."""
    J = [j for j in J if a.stages is None or j.stage in a.stages]
    if getattr(a, "practical", False):                          # --practical: its jobs and the data sets they read
        J = [j for j in J if j.stage == "practical" or j.name in ("downloads", "ksdd2_full", "mvtec", "mvtec_dev")]
    out = set()
    if a.profile == "8gb" and not a.force_draem:                 # DRAEM's batch of 8 at 256 x 256 may not fit 8 GB
        out |= {"draem_carpet", "draem_metrics"}
    if not PROFILES[a.profile]["ksdd"]:                          # GN-RX on KolektorSDD needs more than 12 GB
        out |= {j.name for j in J if fnmatch.fnmatch(j.name, "ksdd_fold*") or fnmatch.fnmatch(j.name, "ens_ksdd_*")
                or j.name == "stats_ksdd"}
    skipped = [j.name for j in J if j.name in out]
    J = [j for j in J if j.name not in out]
    if a.only:
        J = [j for j in J if any(fnmatch.fnmatch(j.name, p) for p in a.only)]
    return J, skipped


# ---- what a job reads and writes inside the output folder (for the evaluations that wait, and for broken files)

def _norm(s: str) -> str:
    return s.replace("\\", "/").rstrip("/")


def outputs(j: Job, R: str) -> list[str]:
    """The paths below the output folder that this job writes: a folder, a file, or a name without its extension."""
    R, out = _norm(R), []
    if "train_net.py" in j.cmd:                           # Bozic et al.: RESULTS_PATH/DATASET/RUN_NAME(/FOLD_f)
        o = dict(c[2:].split("=", 1) for c in j.cmd if c.startswith("--") and "=" in c)
        res = _norm(o["RESULTS_PATH"]).split("/")
        p = f"{R}/bozic/{res[-1]}/{o['DATASET']}/{o['RUN_NAME']}"
        return [p + (f"/FOLD_{o['FOLD']}" if "FOLD" in o else "")]
    for i, v in enumerate(j.cmd[:-1]):
        if v in OUT_OPTIONS + ("--hsi-out",):
            out.append(_norm(j.cmd[i + 1]))
    if any(c.endswith("train_ssn_ksdd2.py") for c in j.cmd):
        o = lambda k: j.cmd[j.cmd.index(k) + 1]
        out = [f"{_norm(o('--out'))}/N_{o('--n')}_r{o('--run')}"]
    return [p for p in out if p.startswith(R + "/")]


def inputs(j: Job, R: str) -> list[str]:
    """The paths below the output folder that this job reads; templates ({n}, *) as written."""
    R, out = _norm(R), []
    root = "--root" in j.cmd                              # ksdd2_stats.py: its --gnrx N=<path> are relative to --root
    for prev, v in zip([""] + j.cmd[:-1], j.cmd):
        if prev in OUT_OPTIONS + ("--hsi-out", "--root") or v.startswith("--"):
            continue
        m = re.match(r"[A-Za-z0-9]+=(.+)$", v)
        if m:
            v = m.group(1)
            if root and not _norm(v).startswith(R):
                v = f"{R}/{v}"
        if _norm(v) == R or _norm(v).startswith(R + "/"):
            out.append(_norm(v))
    return out


def owns(out: str, path: str) -> bool:
    """Whether path is the output out, lies in it, or is it with an extension."""
    return path == out or path.startswith((out + "/", out + "."))


def feeds(p: Job, j: Job, R: str) -> bool:
    """Whether job j reads something that job p writes."""
    for i in inputs(j, R):
        k = re.search(r"[{*\[]", i)
        fixed = i[:k.start()] if k else i
        for o in outputs(p, R):
            if owns(o, fixed) or (o.startswith(fixed) if k else owns(fixed, o)):
                return True
    return False


# ---- a short rehearsal (--smoke): one job of every kind, with few steps, one seed and one split

SMOKE = ["ksdd2_N0_a", "ksdd2_N246_a", "ksdd_fold0_a", "mvtec_a", "noem_N0", "nohead_N246", "context_off_N246", "kernel_rx",
         "gnrx_untrained", "trim_fence", "deeprx", "pretrained", "effad", "gnrx_trained", "bozic_ksdd2_N246_r1",
         "bozic_small_ksdd2_N246_r1", "bozic_ksdd_N5_r1_f?", "bozic_small_ksdd_N5_r1_f?", "bozic*_eval", "pw_ksdd2",
         "pw_ksdd2_large", "pw_ksdd_fold0", "zero_ksdd_fold0", "effad_ksdd_fold0", "zero_ksdd2", "effad_ksdd2",
         "effad_ksdd2_tiles", "zero_mvtec", "effad_mvtec_s0", "draem_carpet", "ssn_N246_r1", "ssn_eval", "ens_ksdd2_v?",
         "ens_ksdd_v1", "ens_mvtec_v1", "operating_points", "maps", "mvtec_zero_metrics", "cfar_*",
         "gnrx_cost", "time_*", "fig_*"]


def values(cmd: list, option: str, new: list) -> list:
    """cmd with the values after option replaced (no change if the option is not there)."""
    if option not in cmd:
        return cmd
    i = cmd.index(option) + 1
    k = i
    while k < len(cmd) and not cmd[k].startswith("--"):
        k += 1
    return cmd[:i] + new + cmd[k:]


def rehearsal(J: list[Job]) -> list[Job]:
    out = []
    for j in J:
        if j.stage != "data" and not any(fnmatch.fnmatch(j.name, p) for p in SMOKE):
            continue
        c, script = list(j.cmd), next((Path(x).stem for x in j.cmd if x.startswith("scripts/")), "")
        if j.stage != "data":
            c = values(c, "--seeds", ["0"])
            c = [x.replace("--epochs 200", "--epochs 1") if x.startswith("--mixed") else x for x in c]      # --frozen "..."
            c = [re.sub(r"^--EPOCHS=\d+$", "--EPOCHS=1", x) for x in c]
            c = values(values(c, "--epochs", ["1"]), "--draem-epochs", ["1"])
            c = values(values(values(c, "--effad-steps", ["20"]), "--max-subsets", ["1"]), "--ens-size", ["1"])
            c = values(c, "--groups", ["5"] if script == "ensemble_curve" and "ens_ksdd_" in j.name else
                       ["0", "246"] if script == "cfar_eval" or "ens_ksdd2" in j.name or script == "postproc_eval" else ["246"])
            if script == "ensemble_curve":
                c = values(c, "--sizes", ["1"])
                if "ens_ksdd_" in j.name:
                    c = values(c, "--targets", ["0"])
            if script in ("ksdd2_final", "pw_ksdd2"):
                c = values(c, "--splits", ["5"] if "ksdd_" in j.name else ["246"])
            if script.startswith("eval_bozic"):
                c = values(c, "--runs", ["N_246"] if script.endswith("ksdd2") else ["N_5_r1"])
            c += {"efficientad": ["--steps", "20"], "pw_ksdd2": ["--steps", "10"], "train_ssn_ksdd2": ["--epochs", "1"],
                  "hsi_deeprx": ["--epochs", "2"], "hsi_gnrx_train": ["--steps", "10", "--bank", "50"],
                  "eval_ssn_ksdd2": ["--limit", "50"], "time_ksdd2_cpu": ["--n", "2", "--warm", "1"]}.get(script, [])
        out.append(Job(j.stage, j.name, c, j.minutes if j.stage == "data" else 1.0, j.kind, j.note, j.cwd, j.env))
    return out


# ---- the check before a run

PACKAGES = {"torch": "torch", "torchvision": "torchvision", "numpy": "numpy", "scipy": "scipy", "matplotlib": "matplotlib",
            "PIL": "pillow", "skimage": "scikit-image", "sklearn": "scikit-learn"}
VRAM_GB = {"8gb": 7.0, "12gb": 11.0, "32gb": 30.0, "h100": 70.0}      # the smallest total memory that fits the profile
DISK_GB = 90                                                          # a full run: data sets 15, the checkpoints of Bozic et al. 55
STOP_GB = 3


PROBE = """
import importlib, json, sys
from importlib.metadata import version
d = {"packages": {}, "errors": {}}
for mod, pip in json.loads(sys.argv[1]).items():
    try:
        importlib.import_module(mod)
        d["packages"][pip] = version(pip)
    except Exception as e:                      # also a broken binary, not only a missing package
        d["errors"][pip] = str(e)
try:
    import torch
    d["cuda"] = torch.version.cuda
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        d.update(gpu=torch.cuda.get_device_name(0), total=total / 1e9, used=(total - free) / 1e9)
except Exception as e:
    d["errors"].setdefault("torch", str(e))
print("PROBE" + json.dumps(d))
"""
_MACHINE = {}


def machine() -> dict:
    """Packages and GPU, asked once in a process of its own: PyTorch loaded here would keep about 1 GB of memory and a
    part of the GPU for the days of the run."""
    if not _MACHINE:
        r = subprocess.run([sys.executable, "-c", PROBE, json.dumps(PACKAGES)], capture_output=True, text=True)
        line = next((x for x in r.stdout.splitlines() if x.startswith("PROBE")), None)
        _MACHINE.update(json.loads(line[5:]) if line else
                        {"packages": {}, "errors": {"torch": (r.stderr.strip().splitlines() or ["does not start"])[-1]}})
    return _MACHINE


def data_problems(J: list[Job], root: Path) -> list[str]:
    """The data sets that the jobs J read from ../Data/Real and that are missing or incomplete."""
    real, bad = root.parent / "Data/Real", []
    text = " ".join(" ".join(map(_norm, j.cmd)) + " " for j in J)
    ssn = any("train_ssn" in " ".join(j.cmd) for j in J)

    def count(folder, pattern, want, what):
        n = len(list((real / folder).glob(pattern))) if (real / folder).is_dir() else 0
        if n < want:
            bad.append(f"{what}: {n} of {want} files {pattern} in {real / folder}")
    if re.search(r"Real/KolektorSDD2\b", text) or ssn:
        count("KolektorSDD2/train", "*.png", 4664, "KolektorSDD2")
        count("KolektorSDD2/test", "*.png", 2008, "KolektorSDD2")
        count("KolektorSDD2", "split_weakly_*.pyb", 5, "KolektorSDD2 (label splits)")
    if re.search(r"Real/KolektorSDD(?!2)", text):
        count("KolektorSDD", "kos*/*.jpg", 399, "KolektorSDD")
        count("KolektorSDD", "kos*/*_label.bmp", 399, "KolektorSDD")
    if "Real/MVTecAD" in text:
        for c, n in (("carpet", 280), ("grid", 264), ("leather", 245), ("tile", 230), ("wood", 247)):
            count(f"MVTecAD/{c}/train/good", "*.png", n, f"MVTec AD {c}")
    if any("hsi" in j.name or j.stage == "hsi" for j in J):
        count("ABU", "*.mat", 13, "ABU")
        count("SanDiego", "*.mat", 1, "San Diego")
        count("HYDICE_Urban", "*.mat", 1, "HYDICE Urban")
    return bad


def competitor_problems(J: list[Job], a) -> list[str]:
    """Missing competitor code or packages, for the jobs J that need them. {} if none of them does."""
    text, bad, setup = [" ".join(map(_norm, j.cmd)) + " " + _norm(j.cwd) for j in J], [], " (python scripts/setup_competitors.py)"
    for repo, py, which, need in ((a.bozic_repo, a.bozic_python, "bozic", "train_net.py"),
                                  (a.bozic_small_repo, a.bozic_python, "bozic", "train_net.py"),
                                  (a.ssn_repo, a.ssn_python, "ssn", "train.py")):
        users = [t for t in text if _norm(repo) in t]
        if not users:
            continue
        if not (Path(repo) / need).is_file():
            bad.append(f"competitor code: no {need} in {repo}{setup}")
            continue
        if repo == a.bozic_small_repo and "SEGDEC_ALPHA" not in (Path(repo) / "models.py").read_text(encoding="utf-8"):
            bad.append(f"competitor code: {repo} has no width factor SEGDEC_ALPHA{setup}")
        if which == "bozic" and "np.bool)" in (Path(repo) / "utils.py").read_text(encoding="utf-8"):
            bad.append(f"competitor code: {repo} still uses np.bool, which NumPy removed{setup}")
        if any(_norm(py) in t for t in users):
            err = competitors.imports_work(py, which)
            if err and f"{py}: {err}{setup}" not in bad:
                bad.append(f"{py}: {err}{setup}")
    return bad


def check(a, J: list[Job]) -> tuple[list[str], list[str]]:
    """(what stops the run, what the user should know) for the jobs J that are still to do."""
    bad, warn = [], []
    m = machine()
    for pip, err in m["errors"].items():
        bad.append(f"Python package {pip}: {err} (python -m pip install {pip})")
    if any(j.kind != "cpu" for j in J) and "torch" not in m["errors"]:
        if not m.get("gpu"):
            bad.append(f"PyTorch {m['packages'].get('torch')} finds no CUDA GPU (driver, or a PyTorch build without CUDA)")
        else:
            if m["total"] < VRAM_GB[a.profile]:
                bad.append(f"GPU memory {m['total']:.0f} GB: too small for --profile {a.profile}")
            if m["used"] > 2:
                warn.append(f"{m['used']:.1f} GB of the GPU memory are already in use by other programs")
    bad += data_problems(J, ROOT) + competitor_problems(J, a)
    free = safe.free_gb(ROOT)
    if free < (15 if a.smoke else DISK_GB) and len(J) > 20:
        warn.append(f"{free:.0f} GB free on the disk of this folder; a full run needs about {DISK_GB} GB")
    if free < STOP_GB:
        bad.append(f"only {free:.1f} GB free on the disk of this folder")
    return bad, warn


def environment() -> dict:
    d = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "system": platform.platform(), "python": sys.version.split()[0], **machine()}
    with contextlib.suppress(Exception):
        d["commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return d


# ---- the run

class Runner:
    def __init__(self, a, J: list[Job], every: list[Job]):
        self.a, self.J, self.every = a, J, every          # every: also the jobs this call did not select
        self.dir = ROOT / a.runs
        self.done, self.logs = self.dir / "done", self.dir / "logs"
        self.failed, self.held = {}, {}                   # name -> reason
        self.spent = self.planned = 0.0                   # minutes of this session, for the remaining time

    def say(self, text: str) -> None:
        with contextlib.suppress(OSError, ValueError):    # the terminal may be gone; the run goes on
            print(text, flush=True)
        with contextlib.suppress(OSError), open(self.dir / "run.log", "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")

    def mark(self, j: Job) -> Path:
        return self.done / f"{j.stage}__{j.name}"

    def est(self, j: Job) -> float:
        return j.minutes * FACTORS[self.a.profile][j.kind]

    def missing(self, j: Job) -> list[str]:
        """The jobs whose results j reads and that are not finished. A job outside this call counts only if its
        output is not there (results copied from another folder have no marker)."""
        names = {x.name for x in self.J}
        return [p.name for p in self.every if p.name != j.name and STAGES.index(p.stage) <= STAGES.index(j.stage)
                and p.stage != "data" and not self.mark(p).exists() and feeds(p, j, self.a.runs)
                and (p.name in names or not any(self.there(o) for o in outputs(p, self.a.runs)))]

    @staticmethod
    def there(out: str) -> bool:
        p = ROOT / out
        return p.exists() or (p.parent.is_dir() and any(p.parent.glob(p.name + ".*")))

    def repair(self) -> None:
        """Broken files of an earlier stop: set aside, and the jobs that wrote them lose their marker."""
        broken = safe.set_aside_broken(self.dir) + safe.set_aside_broken(ROOT.parent / "Data/Suite")
        for p in broken:
            self.say(f"cut off by an earlier stop, will be computed again: {p}")
            q = _norm(os.path.relpath(p, ROOT))
            for j in self.every:
                outs = outputs(j, self.a.runs) or ([_norm(j.cmd[j.cmd.index("--out") + 1])] if "--out" in j.cmd else [])
                if any(owns(o, q) for o in outs):
                    self.mark(j).unlink(missing_ok=True)

    def one(self, j: Job, lock) -> int:
        limit = max(180.0, self.a.time_limit * self.est(j)) * 60 if self.a.time_limit else 0
        log = self.logs / f"{j.stage}__{j.name}.log"
        out_dir(j)                                        # the folder of a file the job writes (--out x/y.pdf)
        rc = 0
        for attempt in (1, 2):                            # one retry: a crash of the interpreter itself (seen once, an
            with open(log, "a", encoding="utf-8") as fh:  # access violation at start-up) is not a result; jobs resume
                fh.write(f"\n== {time.strftime('%Y-%m-%d %H:%M:%S')}  attempt {attempt}: {shlex.join(j.cmd)}\n")
                fh.flush()                                # their finished parts, so nothing is read twice
                rc = safe.run_job(j.cmd, j.cwd or ROOT, {**os.environ, **JOB_ENV, **j.env}, fh, limit, lock)
            if rc in (0, 127) or attempt == 2:
                break
            for o in outputs(j, self.a.runs):             # a crash can leave a file cut off
                safe.set_aside_broken(ROOT / o)
            if j.kind != "cpu" and not safe.gpu_answers():
                break
            self.say(f"  {j.name}: exit code {rc} ({safe.last_error(log)}), retrying once")
        return rc

    def summary(self) -> str:
        L = [f"{'done':8s} {j.stage}/{j.name}" if self.mark(j).exists() else
             f"{'FAILED':8s} {j.stage}/{j.name}: {self.failed[j.name]}" if j.name in self.failed else
             f"{'waiting':8s} {j.stage}/{j.name}: needs {self.held[j.name]}" if j.name in self.held else
             f"{'to do':8s} {j.stage}/{j.name}" for j in self.J]
        safe.write_atomic(self.dir / "summary.txt", "\n".join(L) + "\n")
        n = sum(self.mark(j).exists() for j in self.J)
        return f"{n} of {len(self.J)} jobs done, {len(self.failed)} failed, {len(self.held)} waiting for a failed job"

    def run(self, lock) -> int:
        self.done.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        self.repair()
        for k, j in enumerate(self.J, 1):
            if self.mark(j).exists():
                continue
            head = f"[{k}/{len(self.J)}] {j.stage}/{j.name}"
            if safe.free_gb(self.dir) < STOP_GB:
                self.say(f"STOPPED before {head}: less than {STOP_GB} GB free on the disk. Free some space and give the same command again.")
                return self.end(3)
            miss = self.missing(j)
            if miss and _norm(self.a.runs) not in inputs(j, self.a.runs):
                self.held[j.name] = ", ".join(miss[:6]) + (f" and {len(miss) - 6} more" if len(miss) > 6 else "")
                self.say(f"{head}: waits for {self.held[j.name]}")
                continue
            self.say(f"{head}: started (about {self.est(j):.0f} min)")
            t0 = time.time()
            rc = self.one(j, lock)
            m = (time.time() - t0) / 60
            if rc == 0:
                self.spent, self.planned = self.spent + m, self.planned + self.est(j)
                if miss:                                  # the overview tables over all results: useful now, repeated
                    self.held[j.name] = f"{len(miss)} jobs (made from the results so far)"       # when complete
                else:
                    safe.write_atomic(self.mark(j), time.strftime("%Y-%m-%d %H:%M:%S"))
                left = sum(self.est(x) for x in self.J[k:] if not self.mark(x).exists()) / 60
                pace = self.spent / self.planned if self.planned > 30 else 1.0
                self.say(f"{head}: done in {m:.1f} min; about {left * pace:.1f} h left")
                self.summary()
                continue
            why = safe.last_error(self.logs / f"{j.stage}__{j.name}.log")
            if rc in (-9, 137):                           # Linux ends the largest process when the memory is full
                why = "ended by the system, most often because the main memory (RAM) was full; " + why
            self.failed[j.name] = f"exit code {rc}: {why}"
            self.say(f"{head}: FAILED after {m:.1f} min, {self.failed[j.name]}")
            if "out of memory" in self.failed[j.name].lower():
                self.say("  GPU memory: close other programs that use the GPU, or take the profile of a smaller GPU")
            self.summary()
            if j.stage == "data" and j.name != "downloads":
                self.say("STOPPED: every experiment needs the data sets. See the log, then give the same command again.")
                return self.end(1)
            if j.kind != "cpu" and not safe.gpu_answers(1):
                self.say("STOPPED: the GPU does not answer any more (driver crash or update). Restart the machine and give the same command again.")
                return self.end(4)
        return self.end(1 if self.failed or self.held else 0)

    def end(self, rc: int) -> int:
        self.say(self.summary() + f" (list: {self.dir / 'summary.txt'})")
        for n, why in self.failed.items():
            self.say(f"  failed: {n}: {why}")
        if self.failed or self.held:
            self.say(f"The logs are in {self.logs}. The same command repeats only what is not done.")
        return rc


def default_python(folder: str) -> str:
    """The Python of the environment that setup_competitors.py made, else this one."""
    p = competitors.venv_python(ROOT.parent / folder)
    return str(p) if p.exists() else sys.executable


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=list(PROFILES), required=True)
    ap.add_argument("--runs", default="", help="output folder (default runs/repro_<profile>)")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=None)
    ap.add_argument("--with-screens", action="store_true")
    ap.add_argument("--practical", action="store_true", help="GN-RX only on a small GPU (seeds 0-2, cost, peak memory); "
                    "runs/practical_<profile>")
    ap.add_argument("--smoke", action="store_true", help="a short rehearsal before the long run: one job of every kind with "
                    "a few steps; its numbers mean nothing; runs/smoke_<profile>")
    ap.add_argument("--check", action="store_true", help="only check packages, GPU, data, competitor code and disk")
    ap.add_argument("--skip-check", action="store_true", help="start although the check finds a problem")
    ap.add_argument("--time-limit", type=float, default=8, help="stop a job after this many times its estimated time, at "
                    "least 3 hours (default 8; 0: no limit)")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--force-draem", action="store_true", help="8gb: run DRAEM although its recipe may not fit 8 GB")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="only the jobs whose names match these patterns (fnmatch)")
    ap.add_argument("--bozic-repo", default=str(ROOT.parent / "ref_bozic/mixed-segdec-net-comind2021-master"))
    ap.add_argument("--bozic-small-repo", default=str(ROOT.parent / "ref_bozic/segdec_small"))
    ap.add_argument("--bozic-python", default=default_python("ref_bozic/venv"))
    ap.add_argument("--ssn-repo", default=str(ROOT.parent / "ref_ssn/SuperSimpleNet-main"))
    ap.add_argument("--ssn-python", default=default_python("ref_ssn/venv"))
    a = ap.parse_args()
    if a.smoke and a.practical:
        raise SystemExit("--smoke rehearses the full run: not with --practical")
    a.runs = a.runs or f"runs/{'smoke' if a.smoke else 'practical' if a.practical else 'repro'}_{a.profile}"
    J, skipped = select(jobs(a), a)
    if a.smoke:
        J = rehearsal(J)
    if a.estimate:
        E = estimate(J, a.profile)
        print(f"Estimated hours on the {PROFILES[a.profile]['gpu']} profile:")
        for s in STAGES:
            if s in E:
                print(f"  {STAGE_TITLES[s]:52s} {E[s]:7.1f} h")
        tot = sum(E.values())
        print(f"  {'Total':52s} {tot:7.1f} h = {tot / 24:.1f} days ({len(J)} jobs)")
        if skipped:
            print(f"  Left out on this profile (GPU memory): {', '.join(skipped)}")
        return
    if a.list:
        for j in J:
            print(f"[{j.stage}] {j.name}  ({j.minutes * FACTORS[a.profile][j.kind]:.0f} min)  {shlex.join(j.cmd)}"
                  + (f"   (cwd {j.cwd})" if j.cwd else ""))
        return
    every = J if a.smoke or a.practical else [j for j in jobs(a) if j.name not in skipped]
    r = Runner(a, J, every)
    todo = [j for j in J if not r.mark(j).exists()]
    competitors.ksdd2_splits(Path(a.bozic_repo), ROOT.parent / "Data/Real/KolektorSDD2")
    bad, warn = check(a, todo)
    for w in warn:
        print(f"note: {w}")
    for b in bad:
        print(f"MISSING: {b}")
    if a.check or (bad and not a.skip_check):
        print(f"{len(todo)} of {len(J)} jobs to do; " + ("ready to run" if not bad else
              f"{len(bad)} problems to solve first" + ("" if a.check else " (--skip-check starts anyway)")))
        raise SystemExit(2 if bad else 0)
    lock = safe.RunLock(r.dir)
    if not lock.acquire():
        raise SystemExit(f"another run is using {r.dir} ({lock.note()}); one run per output folder")
    safe.stop_signals_as_ctrl_c()
    rc = 130
    try:
        with safe.no_quick_edit(), safe.keep_awake() as msg:
            r.say(f"== start: {len(todo)} of {len(J)} jobs to do; {msg}")
            safe.write_atomic(r.dir / "environment.json", json.dumps(environment(), indent=1))
            rc = r.run(lock)
    except KeyboardInterrupt:
        r.say("STOPPED by the user or the system. The same command goes on from here.")
        r.summary()
    except OSError as e:                                  # e.g. the disk of the output folder is full or gone
        r.say(f"STOPPED: {e}. Solve this and give the same command again.")
        rc = 5
    finally:
        lock.release()
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
