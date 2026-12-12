# Copyright 2026 InVRAM Labs / Christopher J. H. Christensen.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Pure-PyTorch Reference Implementation of Gauss8D-AbsVQ + Block-64 FWHT + 1H Error-Highway."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def build_gauss8d_256_codebook(device: str = "cpu") -> torch.Tensor:
    """Deterministic static 256-entry positive 8D Gaussian codebook (seed=7, 35-iter k-means)."""
    g = torch.Generator(device="cpu").manual_seed(7)
    Z = torch.randn((250_000, 8), generator=g, device="cpu").abs()
    perm = torch.randperm(Z.shape[0], generator=g)[:256]
    C = Z[perm].clone()
    for _ in range(35):
        c_n2 = (C * C).sum(dim=1).unsqueeze(0)
        idx = (-2.0 * (Z @ C.T) + c_n2).argmin(dim=1)
        counts = torch.bincount(idx, minlength=256).clamp(min=1).float().unsqueeze(1)
        C_new = torch.zeros_like(C)
        C_new.index_add_(0, idx, Z)
        C = C_new / counts
    return C.to(device=device, dtype=torch.float32).contiguous()


def fwht64(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal block-64 Fast Walsh-Hadamard Transform along the last dimension."""
    orig_shape = x.shape
    h = x.float().reshape(-1, 64)
    step = 1
    while step < 64:
        h = h.view(-1, 64 // (2 * step), 2, step)
        a, b = h[:, :, 0, :], h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2).reshape(-1, 64)
        step *= 2
    return (h * (1.0 / math.sqrt(64.0))).reshape(orig_shape).to(x.dtype)


@torch.no_grad()
def unpack_gauss8d_ref(
    w_u32: torch.Tensor,
    s_q8: torch.Tensor,
    super_s: torch.Tensor,
    cb256: torch.Tensor,
    group_size: int = 64,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Reference Gauss8D-AbsVQ unpack -> `[M, K]`."""
    dev = w_u32.device
    kg, M = s_q8.shape
    u32_pg = group_size // 16
    cb = cb256.to(device=dev, dtype=torch.float16).float()

    w_t = w_u32.view(kg, u32_pg, M).permute(2, 0, 1).contiguous()
    u16 = torch.stack((w_t & 0xFFFF, (w_t >> 16) & 0xFFFF), dim=-1).reshape(M, kg, u32_pg * 2)
    idx = (u16 & 0xFF).long()
    sgn_bits = (u16 >> 8) & 0xFF
    shifts = torch.arange(8, device=dev, dtype=torch.int32).view(1, 1, 1, 8)
    sgn = torch.where(((sgn_bits.unsqueeze(-1) >> shifts) & 1) == 1, -1.0, 1.0)
    vals = (cb[idx] * sgn).reshape(M, kg, group_size)

    m_sup = torch.arange(M, device=dev) >> 6
    scale = (s_q8.float() / 255.0) * super_s.float()[:, m_sup]  # [kg, M]
    return (vals * scale.T.unsqueeze(-1)).reshape(M, kg * group_size).to(out_dtype)


@torch.no_grad()
def gauss8d_linear_ref(
    x: torch.Tensor,
    w_u32: torch.Tensor,
    s_q8: torch.Tensor,
    super_s: torch.Tensor,
    cb256: torch.Tensor,
    had_in: bool = False,
    had_out: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch reference Gauss8D linear projection (optional Had2 input/output FWHT)."""
    xh = fwht64(x) if had_in else x
    w = unpack_gauss8d_ref(w_u32, s_q8, super_s, cb256=cb256, out_dtype=torch.float32)
    y = F.linear(xh.float(), w)
    if had_out:
        y = fwht64(y)
    return y.to(x.dtype)


def err_hwy_1h_step_ref(
    h: torch.Tensor,
    e_prev: Optional[torch.Tensor],
    t: torch.Tensor,
    alpha: torch.Tensor,
    V: torch.Tensor,
    U: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Optional `1H_SiLU_ErrHwy` forward hook: `e' = sigmoid(alpha)*e + silu(h@V); h' = h*t + e'@U (+ res)`."""
    hf = h.float()
    upd = F.silu(torch.matmul(hf, V.float()))
    e_new = upd if e_prev is None else (torch.sigmoid(alpha.float()) * e_prev.float() + upd)
    h_new = hf * t.float() + torch.matmul(e_new, U.float())
    if residual is not None:
        h_new = h_new + residual.float()
    return h_new.to(h.dtype), e_new.to(h.dtype)


class ErrHwy1HModule(nn.Module):
    """Lightweight pure-PyTorch `1H_SiLU_ErrHwy` module loaded directly from a `.g8d` sidecar."""

    def __init__(self, t: torch.Tensor, alpha: torch.Tensor, V: torch.Tensor, U: torch.Tensor):
        super().__init__()
        self.register_buffer("t", t)
        self.register_buffer("alpha", alpha)
        self.register_buffer("V", V)
        self.register_buffer("U", U)

    def forward(
        self, h: torch.Tensor, e_prev: Optional[torch.Tensor] = None, residual: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return err_hwy_1h_step_ref(h, e_prev, self.t, self.alpha, self.V, self.U, residual=residual)
