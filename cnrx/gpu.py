"""GPU memory limit per process, so concurrent jobs never overfill the GPU.

On Windows, a CUDA process that needs more memory than the GPU has does not fail by default: the driver moves part
of it to "shared GPU memory" in system RAM, and the job runs many times slower without any error (NVIDIA's
"CUDA - Sysmem Fallback Policy"). A caller can set the environment variable CNRX_GPU_FRACTION (the GPU
memory minus 2 GB) for every job, and each training script calls limit_gpu_memory() at start. PyTorch then raises an
out-of-memory error at that limit instead of spilling into system memory. Without the variable (a script started by hand) nothing is limited.
"""
from __future__ import annotations

import os

import torch


def limit_gpu_memory(device: str | torch.device = "cuda") -> float | None:
    frac = os.environ.get("CNRX_GPU_FRACTION")
    if not frac or not torch.cuda.is_available() or torch.device(device).type != "cuda":
        return None
    f = min(max(float(frac), 0.05), 0.95)
    torch.cuda.set_per_process_memory_fraction(f)
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    print(f"GPU memory limit of this job: {f:.2f} of {total:.1f} GB = {f * total:.1f} GB", flush=True)
    return f
