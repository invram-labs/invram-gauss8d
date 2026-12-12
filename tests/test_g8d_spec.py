# Copyright 2026 InVRAM Labs / Christopher J. H. Christensen.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Unit, fuzz, cross-compat, and license-isolation tests for Apache-2.0 `invram-gauss8d`."""
from __future__ import annotations

import json
import pathlib
import re
import struct
import sys
import tempfile

import torch
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from invram_gauss8d import (
    G8D_MAGIC,
    ErrHwy1HModule,
    G8DFormatError,
    build_gauss8d_256_codebook,
    fwht64,
    gauss8d_linear_ref,
    open_g8d,
    unpack_gauss8d_ref,
    write_g8d,
)


@torch.no_grad()
def _pack_gauss8d_test_fixture(
    weight: torch.Tensor,
    cb256: torch.Tensor,
    group_size: int = 64,
    had_in: bool = False,
    had_out: bool = False,
):
    """Test-only synthetic fixture packer (intentionally NOT part of the public reader package)."""
    w = weight.detach().float()
    if had_in:
        w = fwht64(w)
    if had_out:
        w = fwht64(w.T).T
    M, K = w.shape
    dev = w.device
    cb = cb256.to(device=dev, dtype=torch.float32)
    cb_n2 = (cb * cb).sum(dim=1).unsqueeze(0)
    kg = K // group_size
    bpg = group_size // 8
    Xg = w.reshape(M * kg, bpg, 8)
    Gc = Xg.shape[0]
    g_std = Xg.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp(min=1e-8)
    bit_w = (1 << torch.arange(8, device=dev, dtype=torch.int32)).view(1, 8)
    best_err = torch.full((Gc,), float("inf"), device=dev)
    best_u16 = torch.zeros((Gc, bpg), device=dev, dtype=torch.int32)
    best_s = torch.zeros((Gc,), device=dev, dtype=torch.float32)
    for sm in (0.90, 1.00, 1.12):
        Xn = (Xg / (g_std * sm)).reshape(-1, 8)
        is_neg = (Xn < 0).to(torch.int32)
        sgn_f = torch.where(is_neg == 1, -1.0, 1.0)
        idx = (-2.0 * (Xn.abs() @ cb.T) + cb_n2).argmin(dim=1)
        q = (sgn_f * cb[idx]).view(Gc, bpg, 8)
        s_opt = ((Xg * q).sum(dim=(1, 2), keepdim=True) / (q * q).sum(dim=(1, 2), keepdim=True).clamp(min=1e-10)).clamp(min=0.0)
        err = (Xg - s_opt * q).pow(2).mean(dim=(1, 2))
        imp = err < best_err
        best_err = torch.where(imp, err, best_err)
        sgn_b = (is_neg * bit_w).sum(dim=1).view(Gc, bpg)
        u16 = idx.view(Gc, bpg).to(torch.int32) | (sgn_b << 8)
        best_u16 = torch.where(imp.unsqueeze(1), u16, best_u16)
        best_s = torch.where(imp, s_opt.view(-1), best_s)
    u32_pg = group_size // 16
    u16_pair = best_u16.view(M, kg, u32_pg, 2)
    w_u32 = (u16_pair[..., 0] | (u16_pair[..., 1] << 16)).permute(1, 2, 0).reshape(kg * u32_pg, M).to(torch.int32).contiguous()
    s_km = best_s.view(M, kg).T.contiguous()
    pad_m = (64 - (M % 64)) % 64
    s_pad = torch.cat([s_km, torch.zeros((kg, pad_m), device=dev)], dim=1) if pad_m > 0 else s_km
    sg = s_pad.view(kg, -1, 64)
    super_s = sg.amax(dim=2).clamp(min=1e-6).to(torch.float16).contiguous()
    s_q8 = torch.round(sg / super_s.float().clamp(min=1e-6).unsqueeze(2) * 255.0).clamp(0, 255).to(torch.uint8).view(kg, -1)[:, :M].contiguous()
    return w_u32, s_q8, super_s


def test_g8d_spec_roundtrip_and_1h(tmp_dir: pathlib.Path):
    torch.manual_seed(11)
    cb = build_gauss8d_256_codebook("cpu")
    w = torch.randn(128, 128) * 0.05
    x = torch.randn(4, 128, dtype=torch.float16)

    wu, sq, ss = _pack_gauss8d_test_fixture(w, cb256=cb, had_in=True, had_out=True)
    y_g8d = gauss8d_linear_ref(x, wu, sq, ss, cb256=cb, had_in=True, had_out=True)
    y_fp = F.linear(x.float(), w)
    cos = F.cosine_similarity(y_g8d.float().reshape(-1), y_fp.reshape(-1), dim=0).item()
    assert cos >= 0.945, f"Gauss8D Had2 linear cos too low: {cos}"

    H, B = 64, 16
    eh = {
        0: {
            "t": torch.ones(H, dtype=torch.float16),
            "alpha": torch.zeros(B, dtype=torch.float16),
            "V": torch.randn(H, B, dtype=torch.float16) * 0.02,
            "U": torch.randn(B, H, dtype=torch.float16) * 0.02,
        }
    }
    p = tmp_dir / "sample.g8d"
    write_g8d(p, {"w_u32": wu, "s_q8": sq, "super_s": ss}, cb256=cb, err_hwy_layers=eh)

    with open_g8d(p) as r:
        assert r.data_offset % 4096 == 0
        cb_r, sha = r.get_codebook()
        assert torch.equal(cb_r, cb) and len(sha) == 64
        w_hat = unpack_gauss8d_ref(r.get_tensor("w_u32"), r.get_tensor("s_q8"), r.get_tensor("super_s"), cb256=cb_r)
        assert w_hat.shape == (128, 128)
        t0, a0, v0, u0 = r.get_err_hwy_layer(0)
        mod = ErrHwy1HModule(t0, a0, v0, u0)
        h_in = torch.randn(2, H, dtype=torch.float16)
        h_out, e_out = mod(h_in, None)
        assert h_out.shape == (2, H) and e_out.shape == (2, B)


def test_fuzz_malformed_headers(tmp_dir: pathlib.Path):
    cb = build_gauss8d_256_codebook("cpu")
    p = tmp_dir / "good.g8d"
    write_g8d(p, {"a": torch.zeros(8, dtype=torch.float16), "b": torch.ones(8, dtype=torch.float16)}, cb256=cb)
    raw = bytearray(p.read_bytes())

    # Bad magic
    p1 = tmp_dir / "bad1.g8d"
    b1 = bytearray(raw)
    b1[:4] = b"BAD!"
    p1.write_bytes(b1)
    try:
        open_g8d(p1)
        raise AssertionError("Expected G8DFormatError for bad magic")
    except G8DFormatError:
        pass

    # Huge header
    p2 = tmp_dir / "bad2.g8d"
    b2 = bytearray(raw)
    b2[8:16] = struct.pack("<Q", 999_999_999)
    p2.write_bytes(b2)
    try:
        open_g8d(p2)
        raise AssertionError("Expected G8DFormatError for huge header")
    except G8DFormatError:
        pass

    # Tampered codebook
    (hlen,) = struct.unpack("<Q", raw[8:16])
    hdr = json.loads(raw[16 : 16 + hlen].decode("utf-8"))
    p3 = tmp_dir / "bad3.g8d"
    b3 = bytearray(raw)
    b3[hdr["data_offset"] + hdr["tensors"]["__codebook__/cb256"]["data_offsets"][0]] ^= 0x55
    p3.write_bytes(b3)
    try:
        open_g8d(p3)
        raise AssertionError("Expected G8DFormatError for tampered codebook")
    except G8DFormatError:
        pass


def test_apache_repo_hygiene_and_loc_budget():
    """Verify the reference package stays pure PyTorch, zero-pickle, read-only, and within LOC budget."""
    forbidden = (
        "__global__",
        "@triton.jit",
        "import pickle",
        "pickle.load",
        "torch.load",
    )
    pkg_dir = REPO_ROOT / "invram_gauss8d"
    total_loc = 0
    for py in sorted(pkg_dir.glob("*.py")):
        txt = py.read_text(encoding="utf-8")
        total_loc += sum(1 for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("#"))
        for tok in forbidden:
            assert tok not in txt.lower() and tok not in txt, f"HYGIENE VIOLATION in {py.name}: found forbidden token {tok!r}"
        assert not re.search(r"\bpack_gauss8d\w*\b", txt), f"HYGIENE VIOLATION in {py.name}: found packer symbol!"
    assert 150 <= total_loc <= 500, f"Expected minimal ~150-500 LOC reference reader package, got {total_loc}"
    print(f"[HYGIENE PASS] invram-gauss8d = {total_loc} LOC | pure-PyTorch zero-pickle reader verified!")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        tp = pathlib.Path(td)
        test_g8d_spec_roundtrip_and_1h(tp)
        test_fuzz_malformed_headers(tp)
    test_apache_repo_hygiene_and_loc_budget()
    print("[PASS] All invram-gauss8d Apache-2.0 tests passed!")
