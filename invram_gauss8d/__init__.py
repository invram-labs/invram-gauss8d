# Copyright 2026 InVRAM Labs / Christopher J. H. Christensen.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""`invram-gauss8d`: Apache-2.0 `.g8d` v1 specification and pure-PyTorch reference reader."""
from invram_gauss8d.format import (
    CODEBOOK_TENSOR_NAME,
    ERR_HWY_PREFIX,
    EXPERTS_SLAB_META_KEY,
    EXPERTS_SLAB_TENSOR_NAME,
    G8D_ALIGNMENT,
    G8D_FORMAT_VERSION,
    G8D_MAGIC,
    MAX_HEADER_BYTES,
    G8DFormatError,
    G8DReader,
    G8DTensorSpec,
    compute_codebook_sha256,
    open_g8d,
    read_g8d_header,
    write_g8d,
)
from invram_gauss8d.reference import (
    ErrHwy1HModule,
    build_gauss8d_256_codebook,
    err_hwy_1h_step_ref,
    fwht64,
    gauss8d_linear_ref,
    unpack_gauss8d_ref,
)

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "G8D_MAGIC",
    "G8D_FORMAT_VERSION",
    "G8D_ALIGNMENT",
    "MAX_HEADER_BYTES",
    "CODEBOOK_TENSOR_NAME",
    "ERR_HWY_PREFIX",
    "EXPERTS_SLAB_TENSOR_NAME",
    "EXPERTS_SLAB_META_KEY",
    "G8DFormatError",
    "G8DTensorSpec",
    "G8DReader",
    "compute_codebook_sha256",
    "read_g8d_header",
    "open_g8d",
    "write_g8d",
    "build_gauss8d_256_codebook",
    "fwht64",
    "unpack_gauss8d_ref",
    "gauss8d_linear_ref",
    "err_hwy_1h_step_ref",
    "ErrHwy1HModule",
]
