# `.g8d` v1 Binary Checkpoint Format Specification

Version: `g8d-v1`  
License: Apache-2.0

## 1. Wire Framing (Zero Pickle, `safetensors`-style)

All multi-byte integers and floating-point payloads are **little-endian**.

| Byte Range | Field | Description |
|---|---|---|
| `[0 .. 8)` | `magic` | Exact 8 bytes: `47 38 44 00 01 00 00 00` (`b"G8D\x00\x01\x00\x00\x00"`) |
| `[8 .. 16)` | `header_len` | `uint64` byte length of UTF-8 JSON header (`1 <= header_len <= 134,217,728`) |
| `[16 .. 16 + header_len)` | `header_json` | UTF-8 JSON object |
| `[16 + header_len .. data_offset)` | `padding` | Zero bytes (`0x00`) padding to `alignment` (default `4096`) |
| `[data_offset .. file_size)` | `payload` | Raw contiguous little-endian tensor bytes |

### Header JSON Schema

```json
{
  "format_version": "g8d-v1",
  "alignment": 4096,
  "data_offset": 4096,
  "metadata": {
    "codebook_tensor": "__codebook__/cb256",
    "codebook_sha256": "<64-char lowercase hex SHA-256 of F32[256,8] LE bytes>",
    "err_hwy_1h": {
      "bus_dim": 16,
      "hidden_size": 2560,
      "dtype": "F16",
      "layers": [0, 1]
    }
  },
  "tensors": {
    "__codebook__/cb256": {
      "dtype": "F32",
      "shape": [256, 8],
      "data_offsets": [0, 8192]
    }
  }
}
```

### Mandatory Safety Checks on Read

1. Exact 8-byte magic match; `1 <= header_len <= 128 MiB`; `16 + header_len <= file_size`.
2. `alignment` is a power of 2 in `[64, 16 MiB]`; `data_offset == align_up(16 + header_len, alignment) <= file_size`.
3. Every tensor `dtype` is in `{F32, F16, BF16, I32, U32, I16, U16, I8, U8, I64}`.
4. `shape` rank `<= 8`, all dimensions non-negative ints, `prod(shape) * itemsize == end - begin`.
5. `0 <= begin <= end <= file_size - data_offset`, and NO two tensor intervals `[begin, end)` overlap.
6. `__codebook__/cb256` (`F32`, `[256, 8]`) MUST exist, contain only finite values, and match `metadata.codebook_sha256`.

## 2. Gauss8D-AbsVQ G64 Weight Layout (`2.129` real b/p)

For a weight matrix $W \in \mathbb{R}^{M \times K}$ (with $K \equiv 0 \pmod{64}$, $K_g = K / 64$, $M_{\text{super}} = \lceil M / 64 \rceil$):

- `w_u32`: `I32[K_g * 4, M]` — Each `uint32` packs two `uint16` words (16 weights). Each `uint16` encodes an 8-element vector:
  - bits `0..7`: `cb_idx` $\in \{0..255\}$ indexing `cb256[cb_idx, 0..7]`
  - bits `8..15`: 8 sign bits (`1` = negative, `0` = positive)
- `s_q8`: `U8[K_g, M]` — per-(group, output-row) 8-bit quantized scale
- `super_s`: `F16[K_g, M_super]` — per-64-row super-scale (`min >= 1e-6`, strictly finite)

Decoded element $(m, k)$ in group $g = \lfloor k / 64 \rfloor$, 8-vector $v = \lfloor (k \bmod 64) / 8 \rfloor$, lane $j = k \bmod 8$:

$$W_{m,k} = (-1)^{\text{sign}_{m,g,v,j}} \cdot \text{cb256}[\text{idx}_{m,g,v}, j] \cdot \frac{\text{s\_q8}[g, m]}{255} \cdot \text{super\_s}[g, \lfloor m / 64 \rfloor]$$

When `had_in=true` / `had_out=true`, weights are wrapped by orthonormal block-64 Fast Walsh-Hadamard Transform (`fwht64`).

## 3. Optional `1H_SiLU_ErrHwy` Sidecar

When `metadata.err_hwy_1h` is present, each declared layer $l$ stores four tensors:
- `__err_hwy__/<l>.t` (`[H]`), `__err_hwy__/<l>.alpha` (`[bus_dim]`), `__err_hwy__/<l>.V` (`[H, bus_dim]`), `__err_hwy__/<l>.U` (`[bus_dim, H]`)

Forward recurrence:
$$e_{l+1} = \sigma(\alpha_l) \odot e_l + \text{SiLU}(h_l V_l), \qquad h'_l = h_l \odot t_l + e_{l+1} U_l \,(+\, r_l)$$

## 4. Optional 4096B-Aligned MoE Experts Slab (`__experts__/slab`)

For Mixture-of-Experts checkpoints, packed Gauss8D expert records may be stored in a single 4096-byte-aligned flat `U8` tensor named `__experts__/slab` (shape `[num_moe_layers * num_experts, record_bytes]`) accompanied by `metadata.experts_slab` describing `num_moe_layers`, `num_experts`, `layout` (byte offsets for `gate_up_proj` and `down_proj` `w_u32`/`s_q8`/`super_s`), and Hadamard / SwiGLU flags (`had_in_gu`, `had_out_gu`, `had_in_dn`, `had_out_dn`, `swiglu_limit`).


