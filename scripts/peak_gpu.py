"""Run one command and record the GPU memory it needs and its wall time (8 GB practicality runs, 8 Dec 2026).

nvidia-smi is polled every 0.5 s during the run; the peak of memory.used minus the value before the start is the
memory of the job as a user would see it (CUDA context, caching allocator and all), not only torch's allocated tensors.
  python scripts/peak_gpu.py --out runs/practical_8gb/gpu_peak/ksdd2_N0.json -- python scripts/train_gnrx.py ...
Writes the JSON (command, exit code, wall seconds, baseline / peak / job MiB, GPU name and total memory) and returns the
command's exit code.

--fast (Windows): the command runs at high priority with Windows power throttling (EcoQoS) switched off for it. A job
started without a window (here: over SSH) is treated as background work, and on a laptop with performance and efficiency
cores it then ran 3.2 times slower (RTX 5050 laptop, 8 Dec 2026: 10 MVTec AD epochs in 175 s against 54 s). The results
do not depend on it.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path


def used_mib(index: int) -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


def gpu_info(index: int) -> dict:
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip()
        name, total, driver = [s.strip() for s in out.splitlines()[0].split(",")]
        return {"gpu": name, "total MiB": int(total), "driver": driver}
    except Exception:
        return {}


def fast_windows(proc) -> None:
    """High priority and no power throttling (EcoQoS) for a child process on Windows; no-op elsewhere."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    h = wintypes.HANDLE(int(proc._handle))
    k32.SetPriorityClass(h, 0x00000080)                          # HIGH_PRIORITY_CLASS

    class PPTS(ctypes.Structure):                                # PROCESS_POWER_THROTTLING_STATE
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
    s = PPTS(1, 0x1, 0x0)                                        # EXECUTION_SPEED controlled, not throttled
    k32.SetProcessInformation(h, 4, ctypes.byref(s), ctypes.sizeof(s))   # ProcessPowerThrottling = 4


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--fast", action="store_true", help="Windows: high priority, no power throttling for the command")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command after --")
    base = used_mib(a.gpu)
    peak = [base or 0]
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            u = used_mib(a.gpu)
            if u is not None and u > peak[0]:
                peak[0] = u
            stop.wait(a.interval)

    th = threading.Thread(target=poll, daemon=True)
    t0 = time.time()
    th.start()
    proc = subprocess.Popen(cmd)
    if a.fast:
        fast_windows(proc)
    rc = proc.wait()
    stop.set()
    th.join()
    rec = {"command": cmd, "exit code": rc, "fast": a.fast, "wall seconds": round(time.time() - t0, 1), "baseline MiB": base,
           "peak MiB": peak[0], "job MiB": (peak[0] - base) if base is not None else None, **gpu_info(a.gpu),
           "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
