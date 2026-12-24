"""CN-RX: conditional neural RX for pixel-level anomaly detection (the modules are imported directly, e.g.
from cnrx.fastmath import schur_map). Importing the package sets the deterministic GPU kernels (CNRX_DETERMINISTIC=1)
and the GPU memory cap (CNRX_GPU_FRACTION) ."""
import os as _os

if _os.environ.get("CNRX_DETERMINISTIC") == "1":     # repeatable GPU training (slower): deterministic kernels only
    _os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch as _torch
    _torch.use_deterministic_algorithms(True, warn_only=True)   # ops without a deterministic kernel only warn
    _torch.backends.cudnn.benchmark = False
    _torch.backends.cudnn.deterministic = True
if _os.environ.get("CNRX_GPU_FRACTION"):            # cap the GPU memory of this process (a fraction of the card): on
    import torch as _torch                           # Windows a full GPU spills into system memory and gets very slow;
    if _torch.cuda.is_available():                   # with the cap, PyTorch raises out-of-memory instead
        _torch.cuda.set_per_process_memory_fraction(float(_os.environ["CNRX_GPU_FRACTION"]))
__version__ = "1.0.0"
