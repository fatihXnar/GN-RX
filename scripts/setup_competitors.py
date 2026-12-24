"""The code of the two competitors that reproduce.py trains, ready to run (23 Dec 2026): downloads each repository at the
commit the paper used, applies our two small changes, and builds one Python environment per repository. Run it once,
from the Code folder, before reproduce.py:

  python scripts/setup_competitors.py            # both; needs git and the internet
  python scripts/setup_competitors.py --only ssn
  python scripts/setup_competitors.py --no-venv  # the code only (the environments made by hand)

  ../ref_bozic/mixed-segdec-net-comind2021-master   Bozic, Tabernik, Skocaj (Computers in Industry 2021), CC BY-NC-SA 4.0
  ../ref_bozic/segdec_small                         the same code; the variable SEGDEC_ALPHA scales every channel count
                                                    (0.0375: the size-matched network of the paper)
  ../ref_ssn/SuperSimpleNet-main                    SuperSimpleNet (Rolih, Fucka, Skocaj), used unchanged
  ../ref_bozic/venv, ../ref_ssn/venv                their environments; PyTorch comes from the Python that runs this file

Changes to the code of Bozic et al.: np.bool and np.object, which NumPy removed, become bool and object; SEGDEC_ALPHA in
the copy segdec_small. Their code stays under its own license and is not part of this repository. What is already
there is kept, so the script can be run again after a failed download.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PARENT = Path(__file__).resolve().parents[2]
BOZIC_URL, BOZIC_COMMIT = "https://github.com/vicoslab/mixed-segdec-net-comind2021", "21583eb22e719a70fee388ce45f0f7f27f529926"
SSN_URL, SSN_COMMIT = "https://github.com/blaz-r/SuperSimpleNet", "98ab4d5fbdcdef528fafbc42e4b5ee15f08f5a7d"
# the packages the two codes import beyond PyTorch, NumPy, SciPy, scikit-learn and Matplotlib; albumentations as in the
# paper's runs (its version 2 changed the transforms)
PACKAGES = {"bozic": ["opencv-python", "pandas", "tensorboard"],
            "ssn": ["albumentations==1.4.24", "opencv-python-headless", "pandas", "pytorch-lightning>=2.4", "torchmetrics", "tqdm"]}
IMPORTS = {"bozic": "torch, torchvision, numpy, scipy, sklearn, matplotlib, cv2, pandas, tensorboard",
           "ssn": "torch, torchvision, numpy, scipy, matplotlib, cv2, pandas, albumentations, pytorch_lightning, torchmetrics, tqdm"}

NUMPY_FIXES = {"utils.py": [("astype(np.bool)", "astype(bool)")], "data/input_steel.py": [("dtype=np.object)", "dtype=object)")]}
ALPHA_INIT = "        self.input_channels = input_channels\n"
ALPHA_FIXES = [
    ("import math\n", "import math\nimport os\n"),
    (ALPHA_INIT, ALPHA_INIT + "        alpha = float(os.environ.get(\"SEGDEC_ALPHA\", \"1\"))        # GN-RX paper: width factor\n"
     "        c = (lambda n: n) if alpha == 1 else (lambda n: max(1, round(alpha * n)))\n        self.alpha = alpha\n"),
    ("_conv_block(self.input_channels, 32, 5, 2)", "_conv_block(self.input_channels, c(32), 5, 2)"),
    ("_conv_block(32, 64, 5, 2)", "_conv_block(c(32), c(64), 5, 2)"),
    ("_conv_block(64, 64, 5, 2)", "_conv_block(c(64), c(64), 5, 2)"),
    ("_conv_block(64, 1024, 15, 7)", "_conv_block(c(64), c(1024), 15, 7)"),
    ("Conv2d_init(in_channels=1024, out_channels=1,", "Conv2d_init(in_channels=c(1024), out_channels=1,"),
    ("_conv_block(in_chanels=1025, out_chanels=8,", "_conv_block(in_chanels=c(1024) + 1, out_chanels=c(8),"),
    ("_conv_block(in_chanels=8, out_chanels=16,", "_conv_block(in_chanels=c(8), out_chanels=c(16),"),
    ("_conv_block(in_chanels=16, out_chanels=32,", "_conv_block(in_chanels=c(16), out_chanels=c(32),"),
    ("nn.Linear(in_features=66, out_features=1)", "nn.Linear(in_features=2 * c(32) + 2, out_features=1)")]


def replace_all(path: Path, fixes) -> None:
    s = path.read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in s else "\n"
    s = s.replace("\r\n", "\n")
    for old, new in fixes:
        if old not in s:
            raise SystemExit(f"{path}: '{old.strip()}' not found; is this the commit named in {Path(__file__).name}?")
        s = s.replace(old, new, 1 if old == "import math\n" else -1)
    path.write_bytes(s.replace("\n", nl).encode("utf-8"))


def remove(folder: Path) -> None:
    """rmtree that also removes the write-protected files of .git (Windows)."""
    def writable(func, path, _):
        os.chmod(path, 0o700)
        func(path)
    if folder.exists():
        shutil.rmtree(folder, **({"onexc": writable} if sys.version_info >= (3, 12) else {"onerror": writable}))


def clone(url: str, commit: str, dst: Path) -> bool:
    """False if dst is already there. The folder appears under its final name only when it is complete."""
    if dst.exists():
        print(f"  {dst}: already there, kept")
        return False
    tmp = dst.with_name(dst.name + ".part")
    remove(tmp)
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--quiet", "-c", "core.autocrlf=false", url, str(tmp)], check=True)
    subprocess.run(["git", "-C", str(tmp), "checkout", "--quiet", commit], check=True)
    return True


def bozic(root: Path) -> None:
    full, small = root / "ref_bozic/mixed-segdec-net-comind2021-master", root / "ref_bozic/segdec_small"
    if clone(BOZIC_URL, BOZIC_COMMIT, full):
        tmp = full.with_name(full.name + ".part")
        for f, fixes in NUMPY_FIXES.items():
            replace_all(tmp / f, fixes)
        os.replace(tmp, full)
        print(f"  {full}: ready")
    if small.exists():
        print(f"  {small}: already there, kept")
    else:
        tmp = small.with_name("segdec_small.part")
        remove(tmp)
        shutil.copytree(full, tmp, ignore=shutil.ignore_patterns(".git"))
        replace_all(tmp / "models.py", ALPHA_FIXES)
        os.replace(tmp, small)
        print(f"  {small}: ready")


def ksdd2_splits(repo: Path, data: Path) -> None:
    """The official label splits split_weakly_<N>.pyb beside the KolektorSDD2 images, if the download lacks them (the
    repository of Bozic et al. has the same files as splits/KSDD2/split_<N>.pyb)."""
    for n in ("0", "16", "53", "126", "246"):
        src, dst = repo / f"splits/KSDD2/split_{n}.pyb", data / f"split_weakly_{n}.pyb"
        if data.is_dir() and src.is_file() and not dst.exists():
            shutil.copyfile(src, dst)
            print(f"  {dst}: copied from {repo.name}")


def ssn(root: Path) -> None:
    dst = root / "ref_ssn/SuperSimpleNet-main"
    if clone(SSN_URL, SSN_COMMIT, dst):
        os.replace(dst.with_name(dst.name + ".part"), dst)
        print(f"  {dst}: ready")


def venv_python(folder: Path) -> Path:
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def imports_work(py, which: str) -> str:
    """'' if the Python py can import what this competitor needs, else the last line of the error."""
    try:
        r = subprocess.run([str(py), "-c", f"import {IMPORTS[which]}"], capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e)
    return "" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["failed"])[-1]


def environment(folder: Path, which: str) -> None:
    """A venv that sees the packages of this Python (PyTorch with CUDA is not installed twice) plus PACKAGES."""
    py = venv_python(folder)
    if py.exists() and not imports_work(py, which):
        print(f"  {folder}: already there, kept")
        return
    if sys.prefix != sys.base_prefix:                    # a venv made from a venv does not see the packages of the first
        import site                                      # one: a .pth file adds them
        extra = [p for p in site.getsitepackages() if Path(p).is_dir()]
    else:
        extra = []
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(folder)], check=True)
    if extra:
        purelib = subprocess.run([str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                                 capture_output=True, text=True, check=True).stdout.strip()
        (Path(purelib) / "gnrx_base.pth").write_text("\n".join(extra) + "\n", encoding="utf-8")
    subprocess.run([str(py), "-m", "pip", "install", "--quiet", *PACKAGES[which]], check=True)
    err = imports_work(py, which)
    if err:
        raise SystemExit(f"{folder}: {err}")
    print(f"  {folder}: ready")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["bozic", "ssn"], default=None)
    ap.add_argument("--no-venv", action="store_true")
    ap.add_argument("--root", type=Path, default=PARENT, help="the folder that holds Code, Data, ref_bozic and ref_ssn")
    a = ap.parse_args()
    for which, code in (("bozic", bozic), ("ssn", ssn)):
        if a.only in (None, which):
            print(which)
            code(a.root)
            if which == "bozic":
                ksdd2_splits(a.root / "ref_bozic/mixed-segdec-net-comind2021-master", a.root / "Data/Real/KolektorSDD2")
            if not a.no_venv:
                environment(a.root / f"ref_{which}/venv", which)
    print("ready: python scripts/reproduce.py --profile <profile> --check")


if __name__ == "__main__":
    main()
