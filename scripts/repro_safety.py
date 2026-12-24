"""What keeps a run of scripts/reproduce.py that lasts several days from breaking. Standard library only; every function works on Windows and Linux.

  RunLock            one run per output folder; freed by the system when the run ends or crashes
  keep_awake         no sleep or standby while the run is alive (nothing in the system settings is changed)
  no_quick_edit      Windows: a click into the console window no longer pauses the run
  run_job            one job in its own process group with a time limit; on Ctrl+C, a closed terminal or the limit, the
                     job and everything it started are ended, so no orphan goes on using the GPU
  set_aside_broken   result and weight files cut off by a power failure are renamed to *.broken, so that the scripts
                     compute them again instead of failing on them at every restart
  write_atomic       a file is there completely or not at all
  gpu_answers, free_gb, last_error   the state of the machine after a failed job
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

WINDOWS = os.name == "nt"
TIMEOUT_RC = 124                                          # exit code of a job stopped at its time limit


def write_atomic(path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class RunLock:
    """An operating-system lock on <folder>/run.lock. It ends with the process, so a crash leaves nothing to clean up.
    On Linux the running job holds it too: if only the runner was killed, a new run waits for that job to be ended."""

    def __init__(self, folder):
        self.path, self.fd = Path(folder) / "run.lock", None
        self.info = self.path.with_name("run.lock.txt")       # who holds it (a locked file cannot be read on Windows)

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT)
        try:
            if WINDOWS:
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        self.fd = fd
        write_atomic(self.info, f"process {os.getpid()}, started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        return True

    def note(self) -> str:
        try:
            return self.info.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def release(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


@contextlib.contextmanager
def no_quick_edit():
    """Windows: a click into the console window selects text and halts the program at its next message until a key is
    pressed; a run of days could stand still unnoticed. Switched off for this console until the run ends."""
    k = h = old = None
    if WINDOWS:
        with contextlib.suppress(Exception):
            import ctypes
            from ctypes import wintypes
            k = ctypes.WinDLL("kernel32")
            k.GetStdHandle.restype = wintypes.HANDLE
            k.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            k.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            h, mode = k.GetStdHandle(-10 & 0xFFFFFFFF), wintypes.DWORD()
            if k.GetConsoleMode(h, ctypes.byref(mode)):
                old = mode.value
                k.SetConsoleMode(h, (old & ~0x0040) | 0x0080)       # without QUICK_EDIT, with EXTENDED_FLAGS
    try:
        yield
    finally:
        if old is not None:
            k.SetConsoleMode(h, old)


@contextlib.contextmanager
def keep_awake():
    """Yields a sentence on what was done. Windows: SetThreadExecutionState (this process only). Linux: a
    systemd-inhibit lock that ends with this process; machines without systemd are left as they are."""
    msg, proc = "sleep not blocked: switch off the automatic sleep of this machine for the time of the run", None
    if WINDOWS:
        with contextlib.suppress(Exception):
            import ctypes
            if ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001):   # CONTINUOUS | SYSTEM_REQUIRED
                msg = "automatic sleep is blocked while this run is alive (closing a laptop lid can still suspend it)"
    elif shutil.which("systemd-inhibit") and shutil.which("tail"):
        with contextlib.suppress(OSError):
            proc = subprocess.Popen(["systemd-inhibit", "--what=idle:sleep", "--who=GN-RX", "--why=reproduce.py is running",
                                     "tail", f"--pid={os.getpid()}", "-f", "/dev/null"], stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            time.sleep(0.5)
            if proc.poll() is None:
                msg = "automatic sleep is blocked while this run is alive (systemd-inhibit)"
    try:
        yield msg
    finally:
        if WINDOWS:
            with contextlib.suppress(Exception):
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        elif proc is not None and proc.poll() is None:
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(5)


_JOB = None                                               # Windows: the job object that ends the jobs with the runner


def _windows_job(proc) -> None:
    """Assigns proc to a job object with KILL_ON_JOB_CLOSE: Windows ends it if the runner is killed."""
    global _JOB
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    if _JOB is None:
        h = k.CreateJobObjectW(None, None)
        info = Extended()
        info.Basic.LimitFlags = 0x2000                    # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not h or not k.SetInformationJobObject(h, 9, ctypes.byref(info), ctypes.sizeof(info)):
            return
        _JOB = h
    k.AssignProcessToJobObject(_JOB, int(proc._handle))


def kill_tree(proc) -> None:
    if proc.poll() is not None:
        return
    if WINDOWS:
        subprocess.call(["taskkill", "/T", "/F", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 10)):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, sig)
            try:
                proc.wait(wait)
                break
            except subprocess.TimeoutExpired:
                pass
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)           # workers that outlived their parent
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(30)


def run_job(cmd, cwd, env, fh, limit_s: float = 0, lock: RunLock | None = None) -> int:
    """Exit code of the job; 127: it could not be started; TIMEOUT_RC: stopped after limit_s seconds (0: no limit)."""
    kw = {}
    if not WINDOWS:
        kw["start_new_session"] = True
        if lock is not None and lock.fd is not None:
            kw["pass_fds"] = (lock.fd,)
    try:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, **kw)
    except OSError as e:                                  # e.g. a competitor's Python or folder is not there
        fh.write(f"could not start: {e}\n")
        fh.flush()
        return 127
    if WINDOWS:
        with contextlib.suppress(Exception):
            _windows_job(proc)
    try:
        return proc.wait(limit_s or None)
    except subprocess.TimeoutExpired:
        kill_tree(proc)
        fh.write(f"\n== stopped: longer than the time limit of {limit_s / 3600:.1f} h\n")
        fh.flush()
        return TIMEOUT_RC
    except BaseException:                                 # Ctrl+C, a closed terminal, kill
        kill_tree(proc)
        raise


def stop_signals_as_ctrl_c() -> None:
    """kill and a closed terminal end the run like Ctrl+C (a run under nohup keeps ignoring the closed terminal)."""
    def stop(num, frame):
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        num = getattr(signal, name, None)
        if num is not None and signal.getsignal(num) != signal.SIG_IGN:
            with contextlib.suppress(ValueError, OSError):
                signal.signal(num, stop)


def is_broken(path: Path) -> bool:
    """True for a result or weight file that is empty, zero-filled or cut off (.json, .pt, .pth, .npz)."""
    try:
        if path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8", errors="replace"))
            return False
        with open(path, "rb") as fh:
            head = fh.read(64)
        if not head.strip(b"\0"):
            return True
        if head[:2] == b"PK":                             # torch.save and numpy write zip files: the index is at the end
            with zipfile.ZipFile(path) as z:
                z.infolist()
        return False
    except (ValueError, zipfile.BadZipFile, EOFError):
        return True
    except OSError:
        return False                                      # not readable now (in use): left alone


def set_aside_broken(folder) -> list[Path]:
    """Renames the broken files below folder to *.broken and returns their old paths. A model whose weights are broken
    loses its result file too (<material>/weights/*_s<seed>.pt with <material>/results_s<seed>.json): the training
    scripts skip a model whose result exists, and the evaluations would miss the weights."""
    out = []
    folder = Path(folder)
    if not folder.is_dir():
        return out
    for p in sorted(folder.rglob("*")):
        if p.suffix not in (".json", ".pt", ".pth", ".npz") or not p.is_file() or not is_broken(p):
            continue
        out.append(p)
        os.replace(p, p.with_name(p.name + ".broken"))
        m = re.search(r"_s(\d+)\.pt$", p.name)
        if m and p.parent.name == "weights":
            r = p.parent.parent / f"results_s{m.group(1)}.json"
            if r.exists():
                out.append(r)
                os.replace(r, r.with_name(r.name + ".broken"))
    return out


def free_gb(path) -> float:
    path = Path(path).resolve()
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free / 1e9


def gpu_answers(tries: int = 3, pause: float = 60) -> bool:
    """Whether a new process can compute on the GPU (not the case after a driver crash or a driver update)."""
    code = "import torch; x = torch.ones(8, device='cuda'); raise SystemExit(0 if float(x.sum()) == 8 else 1)"
    for i in range(tries):
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            if subprocess.run([sys.executable, "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=180).returncode == 0:
                return True
        if i + 1 < tries:
            time.sleep(pause)
    return False


def last_error(log) -> str:
    """The last line of a log that says what went wrong, shortened."""
    try:
        with open(log, "rb") as fh:
            fh.seek(max(0, os.path.getsize(log) - 20000))
            lines = [ln.strip() for ln in fh.read().decode("utf-8", "replace").splitlines()
                     if ln.strip() and not re.match(r"== \d{4}-", ln)]           # without the header of each attempt
    except OSError:
        return ""
    for ln in reversed(lines):
        if re.search(r"error|exception|out of memory|== stopped|could not start|no such file|killed", ln, re.I):
            return ln[:200]
    return lines[-1][:200] if lines else ""
