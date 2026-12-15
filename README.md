# `invram-gauss8d` — Locked `.g8d` v1 Specification & Pure-PyTorch Reference

`invram-gauss8d` is the minimal, Apache-2.0 open specification and pure-PyTorch reference reader for the **`.g8d` v1** binary checkpoint format (Gauss8D-AbsVQ 2.13 real b/p quantization + optional `1H_SiLU_ErrHwy` sidecar).

> **Format Scope Note:** This repository specifies the open-source legacy `.g8d` v1 format (`Gauss8D-AbsVQ`, `Apache-2.0`). Next-generation `GAUSS v2` (`v1.1.5+`) is a separate proprietary, patent-pending format (`U.S. Prov. App. No. 64/219,581`).

- **Zero Python `pickle` / `torch.load`:** `safetensors`-style binary framing with hard-capped headers, non-overlapping offset checks, and strict shape/byte-length bounds validation.
- **Self-contained codebook:** The `[256, 8]` FP32 8D Gaussian magnitude codebook and its canonical SHA-256 digest live inside every `.g8d` checkpoint (never hardcoded).
- **4096-byte aligned payload:** Direct OS `mmap` / HugePage friendly.
- **Pure-PyTorch reference only:** Designed for interoperability, inspection, and verification. For accelerated single-GPU inference, use `invram-run`.

## Quickstart

```python
from invram_gauss8d import open_g8d, unpack_gauss8d_ref

with open_g8d("model.g8d") as r:
    cb_file, sha256 = r.get_codebook()
    w_hat = unpack_gauss8d_ref(
        r.get_tensor("proj.w_u32"),
        r.get_tensor("proj.s_q8"),
        r.get_tensor("proj.super_s"),
        cb256=cb_file,
    )
```

See [SPEC.md](SPEC.md) for the complete binary wire layout and decoding equations.
