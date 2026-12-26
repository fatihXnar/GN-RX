"""Safe updates of the per-material results files that several jobs write at the same time."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


def write_result(path: Path, name: str, r: dict, chance: float):
    """Read-modify-write of one results file under a lock file (several processes write the same files)."""
    lock = path.with_suffix(".lock")
    for _ in range(600):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 60:      # a stale lock of a killed process
                    lock.unlink(missing_ok=True)
            except FileNotFoundError:
                pass
            time.sleep(0.1)
    else:
        raise TimeoutError(f"lock {lock}")
    try:
        res = json.loads(path.read_text()) if path.exists() else {}
        res["chance"] = chance
        res[name] = r
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1))
        for k in range(50):                          # Windows: a reader may hold the file open for a moment
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if k == 49:
                    raise
                time.sleep(0.2)
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)
