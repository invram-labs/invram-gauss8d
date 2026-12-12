# Copyright 2026 InVRAM Labs / Christopher J. H. Christensen.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Safe zero-pickle `.g8d` v1 binary checkpoint reader and writer (`safetensors`-style)."""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import pathlib
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

G8D_MAGIC = b"G8D\x00\x01\x00\x00\x00"
G8D_FORMAT_VERSION = "g8d-v1"
G8D_ALIGNMENT = 4096
TENSOR_SUB_ALIGNMENT = 64
MAX_HEADER_BYTES = 128 * 1024 * 1024
MAX_TENSOR_NDIM = 8
MAX_NUMEL = 1 << 50

CODEBOOK_TENSOR_NAME = "__codebook__/cb256"
ERR_HWY_PREFIX = "__err_hwy__/"
EXPERTS_SLAB_TENSOR_NAME = "__experts__/slab"
EXPERTS_SLAB_META_KEY = "experts_slab"

_DTYPE_INFO: Dict[str, Tuple[torch.dtype, np.dtype, int]] = {
    "F32": (torch.float32, np.dtype("<f4"), 4),
    "F16": (torch.float16, np.dtype("<f2"), 2),
    "BF16": (torch.bfloat16, np.dtype("<u2"), 2),
    "I32": (torch.int32, np.dtype("<i4"), 4),
    "U32": (torch.int32, np.dtype("<u4"), 4),
    "I16": (torch.int16, np.dtype("<i2"), 2),
    "U16": (torch.int16, np.dtype("<u2"), 2),
    "I8": (torch.int8, np.dtype("i1"), 1),
    "U8": (torch.uint8, np.dtype("u1"), 1),
    "I64": (torch.int64, np.dtype("<i8"), 8),
}
_TORCH_TO_G8D = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.int64: "I64",
}


class G8DFormatError(ValueError):
    """Raised when a `.g8d` file fails magic, header, bounds, overlap, or codebook validation."""


@dataclass(frozen=True)
class G8DTensorSpec:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    begin: int
    end: int


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _safe_numel(shape: Sequence[int]) -> int:
    if len(shape) > MAX_TENSOR_NDIM:
        raise G8DFormatError(f"Tensor rank {len(shape)} > {MAX_TENSOR_NDIM}")
    prod = 1
    for d in shape:
        if not isinstance(d, int) or isinstance(d, bool) or d < 0:
            raise G8DFormatError(f"Invalid dimension: {d!r}")
        prod *= d
        if prod > MAX_NUMEL:
            raise G8DFormatError(f"Tensor numel overflow: {prod}")
    return prod


def compute_codebook_sha256(cb256: Union[torch.Tensor, np.ndarray]) -> str:
    arr = (
        cb256.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        if isinstance(cb256, torch.Tensor)
        else np.ascontiguousarray(cb256, dtype="<f4")
    )
    if arr.shape != (256, 8) or not np.isfinite(arr).all():
        raise G8DFormatError(f"Codebook must be finite FP32 [256, 8], got {arr.shape}")
    return hashlib.sha256(arr.astype("<f4", copy=False).tobytes()).hexdigest()


def _validate_header(header: Any, header_len: int, file_size: int) -> Tuple[Dict[str, Any], Dict[str, G8DTensorSpec], int]:
    if not isinstance(header, dict) or header.get("format_version") != G8D_FORMAT_VERSION:
        raise G8DFormatError("Invalid or unsupported .g8d header")
    align = header.get("alignment", G8D_ALIGNMENT)
    if not isinstance(align, int) or isinstance(align, bool) or align < 64 or align > 16 * 1024 * 1024 or (align & (align - 1)):
        raise G8DFormatError(f"Invalid alignment: {align!r}")
    data_off = header.get("data_offset")
    expected_off = _align_up(16 + header_len, align)
    if not isinstance(data_off, int) or isinstance(data_off, bool) or data_off != expected_off or data_off > file_size:
        raise G8DFormatError(f"Invalid data_offset={data_off!r} (expected {expected_off})")

    meta = header.get("metadata")
    tensors_raw = header.get("tensors")
    if not isinstance(meta, dict) or not isinstance(tensors_raw, dict) or not tensors_raw:
        raise G8DFormatError("Header requires non-empty metadata and tensors objects")

    payload_sz = file_size - data_off
    specs: Dict[str, G8DTensorSpec] = {}
    intervals: List[Tuple[int, int, str]] = []
    for name, entry in tensors_raw.items():
        if not isinstance(name, str) or not name or "\x00" in name or not isinstance(entry, dict):
            raise G8DFormatError(f"Malformed tensor entry: {name!r}")
        dt = entry.get("dtype")
        if not isinstance(dt, str) or dt not in _DTYPE_INFO:
            raise G8DFormatError(f"Unsupported dtype {dt!r} for {name!r}")
        shape = entry.get("shape")
        if not isinstance(shape, list):
            raise G8DFormatError(f"Non-list shape for {name!r}")
        exp_bytes = _safe_numel(shape) * _DTYPE_INFO[dt][2]
        offs = entry.get("data_offsets")
        if not isinstance(offs, list) or len(offs) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in offs):
            raise G8DFormatError(f"Malformed data_offsets for {name!r}")
        b, e = offs
        if b < 0 or e < b or e > payload_sz or (e - b) != exp_bytes:
            raise G8DFormatError(f"Out-of-bounds or mismatched byte range [{b}, {e}) for {name!r}")
        specs[name] = G8DTensorSpec(name=name, dtype=dt, shape=tuple(shape), begin=b, end=e)
        if e > b:
            intervals.append((b, e, name))

    intervals.sort()
    prev_end, prev_name = 0, ""
    for b, e, name in intervals:
        if b < prev_end:
            raise G8DFormatError(f"Overlapping tensor payloads: {prev_name!r} and {name!r}")
        prev_end, prev_name = e, name

    cb_name = str(meta.get("codebook_tensor", CODEBOOK_TENSOR_NAME))
    if cb_name not in specs or specs[cb_name].dtype != "F32" or specs[cb_name].shape != (256, 8):
        raise G8DFormatError(f"Missing or invalid embedded codebook {cb_name!r}")
    if not isinstance(meta.get("codebook_sha256"), str) or len(meta["codebook_sha256"]) != 64:
        raise G8DFormatError("Missing 64-char hex metadata['codebook_sha256']")

    eh = meta.get("err_hwy_1h")
    if eh is not None:
        if not isinstance(eh, dict) or not isinstance(eh.get("bus_dim"), int) or not isinstance(eh.get("hidden_size"), int):
            raise G8DFormatError("Malformed err_hwy_1h metadata")
        H, B = eh["hidden_size"], eh["bus_dim"]
        layers = eh.get("layers")
        if H <= 0 or B <= 0 or not isinstance(layers, list):
            raise G8DFormatError("Invalid err_hwy_1h dimensions or layers")
        for li in layers:
            for suffix, sh in (("t", (H,)), ("alpha", (B,)), ("V", (H, B)), ("U", (B, H))):
                tn = f"{ERR_HWY_PREFIX}{li}.{suffix}"
                if tn not in specs or specs[tn].shape != sh:
                    raise G8DFormatError(f"Invalid or missing 1H sidecar tensor {tn!r}")

    return meta, specs, data_off


def read_g8d_header(path: Union[str, pathlib.Path]) -> Tuple[Dict[str, Any], Dict[str, G8DTensorSpec], int]:
    p = pathlib.Path(path)
    if not p.is_file():
        raise G8DFormatError(f"File not found: {p}")
    fsz = p.stat().st_size
    if fsz < 16:
        raise G8DFormatError("File too small for .g8d header")
    with p.open("rb") as fh:
        if fh.read(8) != G8D_MAGIC:
            raise G8DFormatError("Bad .g8d magic")
        (hlen,) = struct.unpack("<Q", fh.read(8))
        if hlen == 0 or hlen > MAX_HEADER_BYTES or 16 + hlen > fsz:
            raise G8DFormatError(f"Invalid header_len={hlen}")
        raw = fh.read(hlen)
    try:
        hdr = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise G8DFormatError(f"Malformed JSON header: {exc}") from exc
    return _validate_header(hdr, hlen, fsz)


def _to_le_bytes(t: torch.Tensor) -> Tuple[str, Tuple[int, ...], bytes]:
    tc = t.detach().to("cpu").contiguous()
    if tc.dtype not in _TORCH_TO_G8D:
        raise G8DFormatError(f"Unsupported dtype: {tc.dtype}")
    dt = _TORCH_TO_G8D[tc.dtype]
    raw = (
        tc.view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
        if tc.dtype == torch.bfloat16
        else tc.numpy().astype(_DTYPE_INFO[dt][1], copy=False).tobytes()
    )
    return dt, tuple(int(d) for d in tc.shape), raw


def write_g8d(
    path: Union[str, pathlib.Path],
    tensors: Mapping[str, torch.Tensor],
    cb256: torch.Tensor,
    metadata: Optional[Mapping[str, Any]] = None,
    err_hwy_layers: Optional[Mapping[int, Mapping[str, torch.Tensor]]] = None,
    alignment: int = G8D_ALIGNMENT,
) -> pathlib.Path:
    cb_cpu = cb256.detach().to("cpu", dtype=torch.float32).contiguous()
    meta: Dict[str, Any] = dict(metadata or {})
    meta["codebook_tensor"] = CODEBOOK_TENSOR_NAME
    meta["codebook_sha256"] = compute_codebook_sha256(cb_cpu)

    items: List[Tuple[str, str, Tuple[int, ...], bytes]] = [(CODEBOOK_TENSOR_NAME, *_to_le_bytes(cb_cpu))]
    for name in sorted(tensors.keys()):
        if name == CODEBOOK_TENSOR_NAME:
            raise G8DFormatError("Pass codebook via cb256= argument")
        items.append((name, *_to_le_bytes(tensors[name])))

    if err_hwy_layers:
        lids = sorted(int(k) for k in err_hwy_layers.keys())
        H = B = None
        eh_dt = "F16"
        for li in lids:
            ld = err_hwy_layers[li]
            h_i, b_i = int(ld["t"].shape[0]), int(ld["alpha"].shape[0])
            H = h_i if H is None else H
            B = b_i if B is None else B
            for k in ("t", "alpha", "V", "U"):
                dt, sh, raw = _to_le_bytes(ld[k])
                eh_dt = dt
                items.append((f"{ERR_HWY_PREFIX}{li}.{k}", dt, sh, raw))
        meta["err_hwy_1h"] = {"bus_dim": B, "hidden_size": H, "dtype": eh_dt, "layers": lids}

    cursor = 0
    t_entries: Dict[str, Any] = {}
    plan: List[Tuple[int, bytes]] = []
    for name, dt, sh, raw in items:
        cursor = _align_up(cursor, TENSOR_SUB_ALIGNMENT)
        t_entries[name] = {"dtype": dt, "shape": list(sh), "data_offsets": [cursor, cursor + len(raw)]}
        plan.append((cursor, raw))
        cursor += len(raw)

    data_off = alignment
    hdr_bytes = b""
    for _ in range(8):
        hdr_bytes = json.dumps(
            {
                "format_version": G8D_FORMAT_VERSION,
                "alignment": alignment,
                "data_offset": data_off,
                "metadata": meta,
                "tensors": t_entries,
            },
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        new_off = _align_up(16 + len(hdr_bytes), alignment)
        if new_off == data_off:
            break
        data_off = new_off

    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        fh.write(G8D_MAGIC + struct.pack("<Q", len(hdr_bytes)) + hdr_bytes)
        fh.write(b"\x00" * (data_off - 16 - len(hdr_bytes)))
        written = 0
        for begin, raw in plan:
            if begin > written:
                fh.write(b"\x00" * (begin - written))
                written = begin
            fh.write(raw)
            written += len(raw)
    return out


class G8DReader:
    """Zero-pickle, bounds-checked `mmap` reader for `.g8d` v1 files."""

    def __init__(self, path: Union[str, pathlib.Path], verify_codebook: bool = True):
        self.path = pathlib.Path(path)
        self.metadata, self.specs, self.data_offset = read_g8d_header(self.path)
        self._fh = self.path.open("rb")
        self._mm: Optional[mmap.mmap] = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._buf = np.frombuffer(self._mm, dtype=np.uint8)
        if verify_codebook:
            cb = self.get_codebook()[0]
            if compute_codebook_sha256(cb) != self.metadata["codebook_sha256"]:
                self.close()
                raise G8DFormatError("Embedded codebook SHA-256 mismatch")

    def __enter__(self) -> "G8DReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        self._buf = None  # type: ignore[assignment]
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None
        self._fh.close()

    def keys(self) -> List[str]:
        return list(self.specs.keys())

    def get_tensor(self, name: str, device: Union[str, torch.device] = "cpu") -> torch.Tensor:
        spec = self.specs[name]
        tdt, npdt, _ = _DTYPE_INFO[spec.dtype]
        arr = np.array(
            self._buf[self.data_offset + spec.begin : self.data_offset + spec.end].view(npdt).reshape(spec.shape),
            copy=True,
        )
        t = torch.from_numpy(arr)
        if spec.dtype == "BF16":
            t = t.view(torch.bfloat16)
        elif spec.dtype in ("U32", "U16"):
            t = t.view(tdt)
        return t.to(device=device) if str(device) != "cpu" else t

    def get_codebook(self) -> Tuple[torch.Tensor, str]:
        cb_name = str(self.metadata.get("codebook_tensor", CODEBOOK_TENSOR_NAME))
        return self.get_tensor(cb_name).to(torch.float32), str(self.metadata["codebook_sha256"])

    def get_err_hwy_layer(
        self, layer_idx: int, device: Union[str, torch.device] = "cpu"
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        eh = self.metadata.get("err_hwy_1h")
        if not isinstance(eh, dict) or int(layer_idx) not in eh.get("layers", []):
            return None
        p = f"{ERR_HWY_PREFIX}{int(layer_idx)}."
        return tuple(self.get_tensor(p + k, device=device) for k in ("t", "alpha", "V", "U"))  # type: ignore[return-value]


def open_g8d(path: Union[str, pathlib.Path], verify_codebook: bool = True) -> G8DReader:
    return G8DReader(path, verify_codebook=verify_codebook)
