"""Packed training: G independent copies of one small network trained in one pass.

The models are tiny (19k to 0.9M parameters) and the batches are small (8 crops of 64 x 64), so one training job
leaves the GPU mostly idle: the time goes into kernel launches, Python overhead, and process start-up. Packing G
models (for example 12 materials x 3 seeds) into one process runs each layer once for all G models
(torch.func.vmap turns every convolution into one grouped convolution).

Each model keeps its own initialization, its own data, its own batch sequence, its own gradient clipping, and its
own Adam state, so packed training gives the same models as separate training up to floating-point rounding.
"""
from __future__ import annotations

import copy

import torch
from torch.func import functional_call, stack_module_state, vmap


class Packed:
    """Stacked parameters (G, ...) of G modules with the same architecture.

    call(fn_name, x) applies module.<fn_name> of every model to its own input x[g] (x has a leading G axis).
    """

    def __init__(self, modules: list[torch.nn.Module]):
        params, buffers = stack_module_state(modules)
        self.params = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
        self.buffers = {k: v.detach().clone() for k, v in buffers.items()}
        self.base = copy.deepcopy(modules[0])
        self.G = len(modules)
        self._fns = {}

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.params[name]

    def call(self, fn_name: str, x: torch.Tensor, keys=None) -> torch.Tensor:
        p = self.params if keys is None else {k: self.params[k] for k in keys}
        if fn_name not in self._fns:
            base = self.base

            def f(p_, b_, x_):
                return functional_call(base, (p_, b_), (x_,), strict=False) if fn_name == "forward" else \
                    _call_method(base, fn_name, p_, b_, x_)
            self._fns[fn_name] = vmap(f)
        return self._fns[fn_name](p, self.buffers, x)

    def param_list(self, keys=None) -> list[torch.Tensor]:
        return [v for k, v in self.params.items() if keys is None or k in keys]

    @torch.no_grad()
    def clip_(self, max_norm: float = 1.0, keys=None):
        """Per-model gradient clipping, as torch.nn.utils.clip_grad_norm_ on each model separately."""
        gs = [p.grad for p in self.param_list(keys) if p.grad is not None]
        if not gs:
            return
        norm = torch.stack([g.reshape(g.shape[0], -1).pow(2).sum(1) for g in gs]).sum(0).sqrt()
        coef = (max_norm / (norm + 1e-6)).clamp(max=1.0)
        for g in gs:
            g.mul_(coef.view(-1, *([1] * (g.dim() - 1))))

    @torch.no_grad()
    def unpack(self, modules: list[torch.nn.Module]):
        """Copy model g's parameters and buffers into modules[g]."""
        for g, m in enumerate(modules):
            sd = {k: v[g] for k, v in {**self.params, **self.buffers}.items()}
            m.load_state_dict(sd, strict=False)
        return modules


def _call_method(module, name, p, b, x):
    from torch.nn.utils.stateless import _reparametrize_module
    with _reparametrize_module(module, {**p, **b}):
        return getattr(module, name)(x)


def stacked_chol_inverse(C: torch.Tensor) -> torch.Tensor:
    """Inverse of a batch (..., D, D) of SPD matrices. As fastmath.chol_inverse, but the ridge is raised only for
    the matrices whose factorization fails (chol_inverse raises it for the whole batch, which there is one model)."""
    eye = torch.eye(C.shape[-1], device=C.device, dtype=C.dtype)
    scale = C.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None].clamp(min=1e-12)
    L, info = torch.linalg.cholesky_ex(C)
    bad = info != 0
    k = 1
    while bool(bad.any()):
        if k > 4:
            raise RuntimeError("covariance is not positive definite")
        L2, info2 = torch.linalg.cholesky_ex(C + 10.0 ** (k - 3) * scale * eye)
        L = torch.where(bad[..., None, None], L2, L)
        bad = bad & (info2 != 0)
        k += 1
    return torch.cholesky_inverse(L)
