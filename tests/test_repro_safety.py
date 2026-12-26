"""The runner of reproduce.py over several days (23 Dec 2026): crash, hang, power failure, two starts at once, incomplete
inputs, a dead GPU, a full disk. The jobs are small Python commands; no GPU and no data set is needed."""
import argparse
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import repro_safety as S  # noqa: E402
import reproduce as R  # noqa: E402
import setup_competitors as C  # noqa: E402


def job(name, code, stage="gnrx", kind="cpu", extra=(), minutes=1.0):
    return R.Job(stage, name, [sys.executable, "-c", textwrap.dedent(code), *extra], minutes, kind)


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "ROOT", tmp_path / "Code")
    (tmp_path / "Code").mkdir()

    def make(J, every=None, **kw):
        a = argparse.Namespace(**{**dict(profile="32gb", runs="runs/r", time_limit=8), **kw})
        return R.Runner(a, J, every or J)
    return make


WRITE = "import sys, pathlib; p = pathlib.Path(sys.argv[2]); p.mkdir(parents=True, exist_ok=True); (p / 'results_s0.json').write_text('{}')"


def test_resume_repeats_only_what_failed(runner, tmp_path):
    ok, flag = job("a", WRITE, extra=("--out", "runs/r/a")), tmp_path / "fixed"
    bad = job("b", f"import pathlib, sys; sys.exit(0 if pathlib.Path({str(flag)!r}).exists() else 'ValueError: broken')")
    r = runner([ok, bad])
    assert r.run(None) == 1 and list(r.failed) == ["b"] and "ValueError: broken" in r.failed["b"]
    log = (r.logs / "gnrx__b.log").read_text(encoding="utf-8")
    assert log.count("attempt ") == 2                     # one retry
    assert "FAILED" in (r.dir / "summary.txt").read_text(encoding="utf-8")
    flag.touch()
    r2 = runner([ok, bad])
    assert r2.run(None) == 0
    assert (r2.logs / "gnrx__a.log").read_text(encoding="utf-8").count("attempt ") == 1       # a was not repeated


def test_an_evaluation_waits_for_all_its_models(runner):
    """No result may come from a part of the models: with a failed training the evaluation is held back, not marked."""
    J = [job("t0", WRITE, extra=("--out", "runs/r/m/seg0")), job("t1", "raise SystemExit(3)", extra=("--out", "runs/r/m/seg1")),
         job("e", "pass", "eval", extra=("--weights", "runs/r/m/seg{n}/*.pt", "--out", "runs/r/e.json")),
         job("f", "pass", "eval", extra=("--weights", "runs/r/m/seg0/*.pt", "--out", "runs/r/f.json")),
         job("g", "pass", "tables", extra=("--maps", "runs/r/e", "--out", "runs/r/g.pdf")),
         job("all", "pass", "tables", extra=("--runs", "runs/r", "--out", "runs/r/tables"))]
    r = runner(J)
    assert r.run(None) == 1
    assert list(r.failed) == ["t1"] and r.held["e"] == "t1" and r.held["g"] == "e" and "f" not in r.held
    assert r.mark(J[3]).exists() and not r.mark(J[2]).exists() and not r.mark(J[4]).exists()
    assert not r.mark(J[5]).exists() and (r.logs / "tables__all.log").exists()       # the overview is made, and repeated
    J[1] = job("t1", WRITE, extra=("--out", "runs/r/m/seg1"))
    r = runner(J)
    assert r.run(None) == 0 and all(r.mark(j).exists() for j in J)


def test_the_data_sets_stop_the_run_and_the_downloads_do_not(runner):
    J = [job("downloads", "raise SystemExit(1)", "data"), job("a", "pass")]
    r = runner(J)
    assert r.run(None) == 1 and r.mark(J[1]).exists()
    J = [job("ksdd2_full", "raise SystemExit(1)", "data"), job("b", "pass")]
    r = runner(J)
    assert r.run(None) == 1 and not r.mark(J[1]).exists()


def test_a_dead_gpu_and_a_full_disk_stop_the_run(runner, monkeypatch):
    J = [job("a", "raise SystemExit(1)", kind="gnrx"), job("b", "pass", kind="gnrx")]
    monkeypatch.setattr(S, "gpu_answers", lambda *x, **k: False)
    r = runner(J)
    assert r.run(None) == 4 and not r.mark(J[1]).exists()
    monkeypatch.setattr(S, "free_gb", lambda p: 1.0)
    r = runner(J)
    assert r.run(None) == 3 and not r.failed


def test_files_cut_off_by_a_power_failure_are_computed_again(runner):
    J = [job("t", "pass", extra=("--out", "runs/r/g/seg0")), job("u", "pass", extra=("--out", "runs/r/g/seg1")),
         job("s", "pass", "eval", extra=("--out", "runs/r/stats"))]
    r = runner(J)
    assert r.run(None) == 0
    w = r.dir / "g/seg0/K/weights/m_s3.pt"
    w.parent.mkdir(parents=True)
    with zipfile.ZipFile(w, "w") as z:
        z.writestr("data.pkl", b"x" * 5000)
    good = r.dir / "g/seg0/K/results_s2.json"
    good.write_text("{}")
    (r.dir / "g/seg0/K/results_s3.json").write_text("{}")
    assert S.set_aside_broken(r.dir) == []
    w.write_bytes(w.read_bytes()[:3000])                  # the weights are cut off: the result of that model goes too
    (r.dir / "stats.json").write_bytes(b"\0" * 100)       # NTFS after a power failure: the length, but only zeros
    r = runner(J)
    r.repair()
    assert not w.exists() and w.with_name("m_s3.pt.broken").exists() and good.exists()
    assert not (r.dir / "g/seg0/K/results_s3.json").exists() and not (r.dir / "stats.json").exists()
    assert [r.mark(j).exists() for j in J] == [False, True, False]


def test_a_job_that_hangs_is_stopped_with_its_children(tmp_path):
    pid = tmp_path / "pid"
    code = (f"import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pid)!r}, 'w').write(str(p.pid)); time.sleep(60)")
    t0 = time.time()
    with open(tmp_path / "log", "w") as fh:
        assert S.run_job([sys.executable, "-c", code], tmp_path, dict(os.environ), fh, 3) == S.TIMEOUT_RC
    assert time.time() - t0 < 40
    assert "== stopped" in S.last_error(tmp_path / "log")
    time.sleep(0.5)
    assert not alive(int(pid.read_text(encoding="utf-8")))


def alive(pid):
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def test_could_not_start_is_reported(tmp_path):
    with open(tmp_path / "log", "w") as fh:
        assert S.run_job([str(tmp_path / "no_python")], tmp_path, dict(os.environ), fh) == 127
    assert "could not start" in S.last_error(tmp_path / "log")


HOLD = """
import sys, time; sys.path.insert(0, {scripts!r})
import repro_safety as S
S.stop_signals_as_ctrl_c()
lock = S.RunLock({folder!r})
assert lock.acquire()
with open({log!r}, "w") as fh:
    S.run_job([sys.executable, "-c", "import os, time; open({pid!r}, 'w').write(str(os.getpid())); time.sleep(60)"], None, None, fh, 0, lock)
"""


@pytest.mark.parametrize("how", ["terminate", "kill"])
def test_one_run_per_folder_and_no_orphan(tmp_path, how):
    """A second start is refused; after kill nothing goes on using the GPU unnoticed, and the folder is free again."""
    pid = tmp_path / "pid"
    code = HOLD.format(scripts=(ROOT / "scripts").as_posix(), folder=tmp_path.as_posix(), log=(tmp_path / "log").as_posix(),
                       pid=pid.as_posix())
    p = subprocess.Popen([sys.executable, "-c", code])
    try:
        for _ in range(100):
            if pid.exists() and pid.read_text(encoding="utf-8"):
                break
            time.sleep(0.1)
        child = int(pid.read_text(encoding="utf-8"))
        L = S.RunLock(tmp_path)
        assert not L.acquire() and f"process {p.pid}" in L.note()
        getattr(p, how)()
        p.wait(30)
        time.sleep(1)
        if how == "kill" and os.name != "nt":             # Linux: the orphan holds the lock, so a second run cannot
            assert alive(child) and not L.acquire()       # share the GPU with it
            os.kill(child, signal.SIGKILL)
            time.sleep(0.5)
        assert not alive(child)
        assert L.acquire()
        L.release()
    finally:
        p.kill()


def test_every_evaluation_knows_the_jobs_it_reads():
    """The wait rule follows from the commands: spot checks, and no evaluation without a producer by accident."""
    a = argparse.Namespace(profile="32gb", runs="runs/repro_32gb", with_screens=True, practical=False, stages=None, only=None,
                           force_draem=False, bozic_repo="/x/B", bozic_small_repo="/x/BS", bozic_python="bpy", ssn_repo="/x/S", ssn_python="spy")
    J = R.jobs(a)
    P = {j.name: {p.name for p in J if p is not j and feeds_order(p, j) and R.feeds(p, j, a.runs)} for j in J}
    fin = {f"ksdd2_N{n}_{t}" for n in R.K2 for t in "ab"}
    folds = {f"ksdd_fold{f}_{t}" for f in "012" for t in "ab"}
    assert P["ens_ksdd2_v1"] == P["operating_points"] == P["cfar_ksdd2"] == P["maps"] == fin
    assert P["ens_ksdd_v4"] == folds and P["ens_mvtec_v1"] == {"mvtec_a", "mvtec_b"}
    assert P["stats_ksdd2"] == fin | {"bozic_ksdd2_eval", "bozic_small_ksdd2_eval", "ssn_eval"}
    assert P["stats_ksdd"] == folds | {"bozic_ksdd_eval", "bozic_small_ksdd_eval"} | {f"pw_ksdd_fold{f}" for f in "012"}
    assert P["bozic_ksdd2_eval"] == {f"bozic_ksdd2_N{n}_r{r}" for n in R.K2 for r in "123"}
    assert len(P["bozic_small_ksdd_eval"]) == 54 and all(p.startswith("bozic_small_ksdd_N") for p in P["bozic_small_ksdd_eval"])
    assert P["ssn_eval"] == {f"ssn_N{n}_r{r}" for n in ("0", "246") for r in "123"}
    assert P["cfar_mvtec"] == {"mvtec_a", "mvtec_b"} | {f"effad_mvtec_s{s}" for s in "01234"}
    assert P["draem_metrics"] == {"draem_carpet"} and P["mvtec_zero_metrics"] == {"zero_mvtec"}
    assert P["fig_maps"] == {"maps"}
    assert P["trim_rgb"] == {"refine_on_N0", "refine_off_N53", "refine_off_N246", "mvtec_a", "mvtec_b"}
    assert len(P["appendix"]) > 200
    for j in J:                                           # training, data and timing read nothing of another job
        if j.stage in ("data", "gnrx", "ablations", "hsi", "cost"):
            assert not P[j.name], j.name
        if j.stage in ("gnrx", "ablations", "baselines", "ssn", "hsi", "eval"):
            assert R.outputs(j, a.runs), j.name


def feeds_order(p, j):
    return R.STAGES.index(p.stage) <= R.STAGES.index(j.stage) and p.stage != "data"


def test_the_rehearsal_has_every_script_and_only_known_options():
    a = argparse.Namespace(profile="32gb", runs="runs/smoke_32gb", with_screens=False, practical=False, stages=None, only=None,
                           force_draem=False, bozic_repo="B", bozic_small_repo="BS", bozic_python="bpy", ssn_repo="S", ssn_python="spy")
    full, small = R.jobs(a), R.rehearsal(R.jobs(a))
    script = lambda j: next((c for c in j.cmd if c.startswith("scripts/")), "train_net.py")
    left_out = {script(j) for j in full} - {script(j) for j in small}
    assert left_out == {"scripts/ksdd2_stats.py", "scripts/ksdd_stats.py", "scripts/make_appendix_tables.py"}    # need all runs
    assert sum(j.minutes for j in small) < 120
    for j in small:
        if script(j) == "train_net.py":
            assert "--EPOCHS=1" in j.cmd
            continue
        src = (ROOT / script(j)).read_text(encoding="utf-8") + (ROOT / "scripts/train_gnrx.py").read_text(encoding="utf-8")
        for o in (c for c in j.cmd if c.startswith("--") and " " not in c and c != "--"):
            assert f'"{o}"' in src or o in ("--final", "--frozen"), (j.name, o)
        assert "200" not in j.cmd and "420" not in j.cmd and "700" not in j.cmd, j.name


def test_check_names_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "ROOT", tmp_path / "Code")
    a = argparse.Namespace(profile="32gb", runs="runs/r", with_screens=False, practical=False, stages=None, only=None, force_draem=False,
                           smoke=False, bozic_repo=str(tmp_path / "B"), bozic_small_repo=str(tmp_path / "BS"), bozic_python="bpy",
                           ssn_repo=str(tmp_path / "S"), ssn_python="spy")
    J = R.jobs(a)
    text = "\n".join(R.data_problems(J, tmp_path / "Code") + R.competitor_problems(J, a))
    for word in ("KolektorSDD2: 0 of 4664", "KolektorSDD: 0 of 399", "MVTec AD wood", "ABU", "San Diego", "HYDICE", "setup_competitors.py"):
        assert word in text
    g = [j for j in J if j.name == "ksdd2_N0_a"]          # a selection needs only its own data and code
    assert R.data_problems(g, tmp_path / "Code") == [] and R.competitor_problems(g, a) == []
    m = [j for j in J if j.name == "mvtec"]
    assert all("MVTec" in x for x in R.data_problems(m, tmp_path / "Code"))


def test_patches_of_the_competitor_code(tmp_path):
    f = tmp_path / "utils.py"
    f.write_bytes(b"FP = (Y.astype(np.bool) == False)\r\nFN = (Y.astype(np.bool) == True)\r\n")
    C.replace_all(f, C.NUMPY_FIXES["utils.py"])
    assert f.read_bytes() == b"FP = (Y.astype(bool) == False)\r\nFN = (Y.astype(bool) == True)\r\n"
    with pytest.raises(SystemExit):                       # another version of their code: said, not patched by half
        C.replace_all(f, C.NUMPY_FIXES["utils.py"])


def test_atomic_marker(tmp_path):
    S.write_atomic(tmp_path / "done/x", "1")
    S.write_atomic(tmp_path / "done/x", json.dumps({"a": 2}))
    assert [p.name for p in (tmp_path / "done").iterdir()] == ["x"] and json.loads((tmp_path / "done/x").read_text(encoding="utf-8")) == {"a": 2}


def test_practical_run_knows_its_inputs_too():
    a = argparse.Namespace(profile="8gb", runs="runs/practical_8gb", with_screens=False, practical=True, stages=None, only=None,
                           force_draem=False, bozic_repo="/x/B", bozic_small_repo="/x/BS", bozic_python="bpy", ssn_repo="/x/S", ssn_python="spy")
    J = R.select(R.jobs(a), a)[0]
    c = next(j for j in J if j.name == "p_cfar_ksdd2")
    assert {p.name for p in J if p is not c and p.stage != "data" and R.feeds(p, c, a.runs)} == {f"p_ksdd2_N{n}" for n in ("0", "53", "246")}
    assert R.competitor_problems(J, a) == []              # GN-RX only: no competitor code is asked for


def test_wrappers_and_line_endings():
    for p in R.PROFILES:
        bat, sh = (ROOT / f"reproduce_{p}.bat").read_bytes(), (ROOT / f"reproduce_{p}.sh").read_bytes()
        assert bat.count(b"\n") == bat.count(b"\r\n") and b"\r" not in sh and sh.startswith(b"#!/usr/bin/env bash\n")
        for t in (bat, sh):
            assert f"--profile {p} ".encode() in t and b"DRAFT" not in t


@pytest.mark.skipif(os.name == "nt", reason="Linux: the kernel ends a process when the memory is full")
def test_out_of_main_memory_is_named(runner):
    r = runner([job("a", "import os; os.kill(os.getpid(), 9)")])
    assert r.run(None) == 1 and "main memory" in r.failed["a"] and "attempt" not in r.failed["a"]


def test_missing_label_splits_are_copied_and_existing_ones_kept(tmp_path):
    repo, data = tmp_path / "repo", tmp_path / "data"
    (repo / "splits/KSDD2").mkdir(parents=True)
    data.mkdir()
    for n in ("0", "16", "53", "126", "246"):
        (repo / f"splits/KSDD2/split_{n}.pyb").write_bytes(b"new")
    (data / "split_weakly_16.pyb").write_bytes(b"own")
    C.ksdd2_splits(repo, data)
    assert (data / "split_weakly_16.pyb").read_bytes() == b"own" and (data / "split_weakly_246.pyb").read_bytes() == b"new"
    C.ksdd2_splits(tmp_path / "none", tmp_path / "none")
