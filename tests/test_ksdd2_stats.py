"""ksdd2_stats.py: exact permutation and sign-flip tests, readers."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ksdd2_stats as K  # noqa: E402


def test_perm_p_full_separation():
    g, b = [0.80, 0.81, 0.82, 0.83, 0.84], [0.60, 0.61, 0.62]
    assert K.perm_p(g, b) == pytest.approx(1 / 56)
    r = K.compare(g, b)
    assert r["GN-RX runs above every baseline run"] == 5 and r["min p"] == pytest.approx(1 / 56)
    assert r["ci95"][0] > 0


def test_perm_p_identical_is_one():
    assert K.perm_p([0.5] * 5, [0.5] * 3) == pytest.approx(1.0)


def test_signflip():
    assert K.signflip_p([0.82, 0.83, 0.84, 0.85, 0.86], 0.80) == pytest.approx(2 / 32)
    assert K.signflip_p([0.79, 0.81], 0.80) == pytest.approx(1.0)
    r = K.compare_published([0.79, 0.81, 0.82, 0.80, 0.83], 0.813)
    assert r["runs"] == [5, 0] and r["GN-RX runs above every baseline run"] == 2


def test_readers(tmp_path):
    for n in (0, 246):
        d = tmp_path / f"seg{n}"
        d.mkdir()
        for s in range(2):
            (d / f"results_s{s}.json").write_text(json.dumps(
                {"chance": 0.1, "GN-RX x": {"AUPRC": 0.5 + s / 10, "image AP": 0.9}}))
    G = K.gnrx(tmp_path, {0: "seg0/results_s*.json", 246: "seg246/results_s*.json"})
    assert G["pixel AUPRC"][0] == pytest.approx([0.5, 0.6]) and G["image AP"][246] == [0.9, 0.9]
    bz = tmp_path / "b.json"
    bz.write_text(json.dumps({"N_0": {"pixel AUPRC": 0.01, "image AP": 0.7},
                              "N_0_r2": {"pixel AUPRC": 0.02, "image AP": 0.8}}))
    B = K.bozic(bz)
    assert B["pixel AUPRC"][0] == [0.01, 0.02]
    R, L = K.run(G, {"Božič et al.": B})
    assert 0 in R["pixel AUPRC"]["Božič et al."] and 246 in R["pixel AUPRC"]["SuperSimpleNet (published)"]


def test_model_entry_rejects_two():
    with pytest.raises(ValueError):
        K.model_entry({"a": {"AUPRC": 1}, "b": {"AUPRC": 2}})


def test_ssn_pooled_files(tmp_path):
    """--ssn (1 Dec): runs of several eval_ssn_ksdd2.py files are pooled per N; a repeated run counts once."""
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"N_0_r1": {"pixel AUPRC": 0.506, "image AP": 0.976},
                             "N_246_r1": {"pixel AUPRC": 0.804, "image AP": 0.980}}))
    b.write_text(json.dumps({"N_0_r1": {"pixel AUPRC": 0.9, "image AP": 0.9},
                             "N_0_r2": {"pixel AUPRC": 0.52, "image AP": 0.97},
                             "N_0_r3": {"pixel AUPRC": 0.49, "image AP": 0.975}}))
    B = K.bozic([str(a), str(b), str(tmp_path / "missing.json")])
    assert B["pixel AUPRC"][0] == [0.506, 0.52, 0.49] and B["pixel AUPRC"][246] == [0.804]
    r = K.compare([0.55, 0.58, 0.60, 0.61, 0.62], B["pixel AUPRC"][0])
    assert r["min p"] == pytest.approx(1 / 56) and r["p"] == pytest.approx(1 / 56)
