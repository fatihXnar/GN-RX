"""reproduce.py: every profile builds a job list whose scripts exist and whose options those scripts
define; the refinement rule and the SuperSimpleNet batch follow the paper; the estimate is positive per stage."""
import argparse
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import reproduce as R  # noqa: E402


def args(profile, screens=True, **kw):
    return argparse.Namespace(**{**dict(profile=profile, runs=f"runs/repro_{profile}", with_screens=screens, practical=screens, stages=None,
                                        only=None, force_draem=False, bozic_repo="B", bozic_small_repo="BS",
                                        bozic_python="bpy", ssn_repo="S", ssn_python="spy"), **kw})


def total(profile):
    a = args(profile, screens=False)
    return sum(R.estimate(R.select(R.jobs(a), a)[0], profile).values())


@pytest.mark.parametrize("profile", list(R.PROFILES))
def test_jobs_scripts_and_options_exist(profile):
    J = R.jobs(args(profile))
    assert {j.stage for j in J} == set(R.STAGES)
    names = [f"{j.stage}/{j.name}" for j in J]
    assert len(names) == len(set(names))
    for j in J:
        s = next((c for c in j.cmd if c.startswith("scripts/") and c != "scripts/peak_gpu.py"), None)
        if s is None:                           # the competitors' own train_net.py
            assert j.cwd in ("B", "BS") and "train_net.py" in j.cmd
            continue
        src = (ROOT / s).read_text(encoding="utf-8")
        if s.endswith("hsi_gnrx_train.py"):          # takes the options of train_gnrx.py (build_parser)
            src += (ROOT / "scripts/train_gnrx.py").read_text(encoding="utf-8")
        cmd = j.cmd[j.cmd.index("--") + 1:] if "scripts/peak_gpu.py" in j.cmd else j.cmd   # the wrapped command
        for opt in (c for c in cmd if re.fullmatch(r"--[a-z][a-z0-9-]*", c)):
            assert f'"{opt}"' in src or opt == "--frozen" and "PRESETS" in src or opt in ("--final", "--draft"), (j.name, opt)


def test_rules_of_the_paper():
    J = {j.name: j for j in R.jobs(args("12gb"))}
    for n in R.K2:
        c = J[f"ksdd2_N{n}_a"].cmd
        assert c[c.index("--refine") + 1] == ("headg" if int(n) < 50 else "none")
    for p, cfg in R.PROFILES.items():
        assert cfg["ssn_batch"] * cfg["ssn_accum"] == 32
    c = J["ssn_N246_r3"].cmd
    assert c[c.index("--batch") + 1] == "8" and c[c.index("--accum") + 1] == "4"
    for n in ("0", "53", "246"):                         # the no-context ablation of the paper: no pyramid,
        c = J[f"context_off_N{n}"].cmd                    # no dilation (an explicit --pyramid 4 wins over --context off)
        assert "--pyramid" not in c and "--dilate" not in c and c[c.index("--context") + 1] == "off"
        c = J[f"three_scales_N{n}"].cmd
        assert c[len(c) - 1 - c[::-1].index("--pyramid") + 1] == "3" and "--dilate" in c


@pytest.mark.parametrize("profile", list(R.PROFILES))
def test_estimate_positive_and_ordered(profile):
    E = R.estimate(R.jobs(args(profile, screens=False)), profile)
    assert all(v > 0 for v in E.values())
    tot = {p: total(p) for p in R.PROFILES}
    assert tot["h100"] < tot["32gb"] < tot["12gb"] < tot["8gb"]


def test_memory_limits_of_the_profiles():
    """Measured on the RTX 3080 Ti (2 Dec): GN-RX on KolektorSDD does not fit 12 GB, the other GN-RX jobs do with the
    training images in CPU memory. The 8 and 12 GB profiles leave those jobs and their evaluations out, set
    GNRX_POOL_CPU=1 on the GPU jobs of this project, and keep every competitor but DRAEM on 8 GB."""
    n = {}
    for p in R.PROFILES:
        a = args(p, screens=False)
        J, skipped = R.select(R.jobs(a), a)
        n[p] = len(J)
        small = p in ("8gb", "12gb")
        assert any(s.startswith("ksdd_fold") for s in skipped) == small
        assert ("draem_carpet" in skipped) == (p == "8gb")
        assert all((j.env.get("GNRX_POOL_CPU") == "1") == (small and j.kind in ("gnrx", "infer")) for j in J)
        assert sum(j.name.startswith(("bozic_", "pw_", "zero_", "effad_", "ssn_N")) for j in J) == \
            sum(j.name.startswith(("bozic_", "pw_", "zero_", "effad_", "ssn_N")) for j in R.jobs(a))
    assert n == {"8gb": 235, "12gb": 237, "32gb": 246, "h100": 246}
    a = args("8gb", screens=False, force_draem=True)
    assert "draem_carpet" in {j.name for j in R.select(R.jobs(a), a)[0]}


def test_only_and_stages_select_jobs():
    a = args("32gb", screens=False, only=["ksdd_fold*", "ens_ksdd_*", "stats_ksdd"])
    J, _ = R.select(R.jobs(a), a)
    assert len(J) == 9 and {j.stage for j in J} == {"gnrx", "eval"}
    a = args("12gb", screens=False, stages=["ssn"])
    assert [j.name for j in R.select(R.jobs(a), a)[0]][-1] == "ssn_eval"


def test_ksdd_folds_come_from_the_bozic_repository():
    c = next(j for j in R.jobs(args("12gb")) if j.name == "ksdd").cmd
    assert c[c.index("--splits") + 1] == "B/splits/KSDD"


def test_practical_selection():
    """--practical (8 Dec 2026): GN-RX only (no competitor), the seeds and settings of the finals, every GPU job under
    peak_gpu.py, and only the data sets those jobs read; not part of the default run."""
    a = args("8gb", screens=False, practical=True, runs="runs/practical_8gb")
    J, _ = R.select(R.jobs(a), a)
    names = [j.name for j in J]
    assert names[:4] == ["downloads", "ksdd2_full", "mvtec", "mvtec_dev"] and all(j.stage == "practical" for j in J[4:])
    for j in J[4:]:
        assert j.cmd[1:3] == ["scripts/peak_gpu.py", "--fast"] and j.cmd[j.cmd.index("--out") + 1].startswith("runs/practical_8gb/gpu_peak/")
        assert not any(k in " ".join(j.cmd) for k in ("bozic", "ssn", "efficientad", "padim", "PatchCore"))
    F = {j.name: j for j in R.jobs(args("8gb", screens=False))}
    for n in ("0", "53", "246"):
        c, f = J[names.index(f"p_ksdd2_N{n}")].cmd, F[f"ksdd2_N{n}_a"].cmd
        assert c[c.index("--seeds") + 1:c.index("--seg-split")] == ["0", "1", "2"]
        inner = c[c.index("--", c.index("--out") + 2) + 1:]
        assert inner[inner.index("--final"):inner.index("--seeds")] == f[f.index("--final"):f.index("--seeds")]
    assert not [j for j in R.jobs(args("8gb", screens=False)) if j.stage == "practical"]


def test_ablation_seeds():
    """Ablations: seeds 0-2 as in the paper; five seeds (0-4) on the H100, still one pack of 8."""
    for p in R.PROFILES:
        for j in R.jobs(args(p, screens=False)):
            if j.stage == "ablations":
                c = j.cmd
                assert c[c.index("--seeds") + 1:c.index("--seg-split")] == (["0", "1", "2", "3", "4"] if p == "h100" else ["0", "1", "2"])
                assert p != "h100" or int(c[c.index("--pack") + 1]) >= 5


def test_noem_ablation_is_the_adopted_model_without_the_em_step():
    """23 Dec 2026: the ablation noem differs from its reference (refine_on at N = 0, refine_off at N = 53 and 246: the
    adopted model) only in --rx robust (the trimmed background, no EM step) and the output folder."""
    J = {j.name: j.cmd for j in R.jobs(args("32gb", screens=False)) if j.stage == "ablations"}
    for n in ("0", "53", "246"):
        c, r = list(J[f"noem_N{n}"]), list(J[f"refine_{'on' if n == '0' else 'off'}_N{n}"])
        i = c.index("--rx")
        assert c[i + 1] == "robust" and "--rx" not in r and "--model" not in c     # em is the default of train_gnrx.py
        del c[i:i + 2]
        for x in (c, r):
            o = x.index("--out")
            del x[o:o + 2]
        assert c == r


def test_job_env_and_output_folders(tmp_path):
    """8 Dec 2026 (32 GB run): stats_ksdd2 / stats_ksdd failed on cp1252 (a name with diacritics), the figure jobs on
    a missing folder. Every job now runs in UTF-8 mode, and the folder of a file given after --out is created."""
    assert R.JOB_ENV["PYTHONUTF8"] == "1" and R.JOB_ENV["PYTHONIOENCODING"] == "utf-8"
    j = R.Job("tables", "fig_x", ["py", "scripts/fig.py", "--out", "runs/r/figures/x.pdf"], 1, "cpu", "", str(tmp_path), {})
    R.out_dir(j)
    assert (tmp_path / "runs/r/figures").is_dir() and not (tmp_path / "runs/r/figures/x.pdf").exists()
    k = R.Job("gnrx", "g", ["py", "scripts/t.py", "--out", "runs/r/gnrx/seg0"], 1, "gnrx", "", str(tmp_path), {})
    R.out_dir(k)                                          # a folder argument: left to the script
    assert not (tmp_path / "runs/r/gnrx").exists()
    t = R.Job("eval", "stats", ["py", "scripts/s.py", "--json", "runs/r/a.json", "--tex", "runs/r/tables/t.tex"], 1, "cpu",
              "", str(tmp_path), {})
    R.out_dir(t)                                          # ksdd_stats.py --tex (failed on the 32 GB run, 9 Dec)
    assert (tmp_path / "runs/r/tables").is_dir()


@pytest.mark.parametrize("smoke", [False, True])
def test_no_job_misses_a_required_option(smoke):
    """The required options of each script, read from its source, are in the command of every job."""
    import ast
    required = {}
    for p in R.PROFILES:
        J = R.jobs(args(p))
        for j in R.rehearsal(J) if smoke else J:
            k = max((i for i, c in enumerate(j.cmd) if c.startswith("scripts/") and c.endswith(".py")), default=None)
            if k is None or "cfar_eval" in j.cmd[k]:         # code of a compared method; sub-commands with their own options
                continue
            if j.cmd[k] not in required:
                calls = [c for c in ast.walk(ast.parse((ROOT / j.cmd[k]).read_text(encoding="utf-8")))
                         if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "add_argument"]
                required[j.cmd[k]] = {c.args[0].value for c in calls if isinstance(c.args[0], ast.Constant) and any(
                    w.arg == "required" and getattr(w.value, "value", False) is True for w in c.keywords)}
            assert required[j.cmd[k]] <= set(j.cmd), (j.name, required[j.cmd[k]] - set(j.cmd))
    assert sum(map(len, required.values())) > 20
