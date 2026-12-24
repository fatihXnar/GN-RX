"""Shared test setup: the encoder size of scripts/train_packed.py (ARCH) is a module-level setting that the main()
functions change from the command line; it is restored after every test, so the order of the tests does not matter."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]


@pytest.fixture(autouse=True)
def restore_arch():
    import train_packed as TP
    saved = dict(TP.ARCH)
    yield
    TP.ARCH.clear()
    TP.ARCH.update(saved)
