"""
Shared spectral-index math. Deliberately tiny and dependency-free (pure
numpy) because it is used in TWO independent places in the pipeline, and
that independence is the point:

  1. preprocessing.py  — uses these formulas BEFORE training, to help build
     the hybrid ground-truth mask the model learns from.
  2. validation.py      — uses the SAME formulas AFTER prediction, recomputed
     directly from the raw satellite bands, as a physics-based cross-check
     on what the model predicted. It does not read anything the model
     produced — only the raw bands — so it can catch a wrong prediction
     instead of just rubber-stamping it.

Keeping the formulas in one shared module (instead of copy-pasted in both
places) guarantees both stages are checking the exact same physical
definition of NDWI/NDVI, not two subtly different reimplementations.
"""

from __future__ import annotations

import numpy as np


def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Normalized Difference Water Index = (Green - NIR) / (Green + NIR).
    > 0.1 typically indicates open water / river presence."""
    green = green.astype("float32")
    nir = nir.astype("float32")
    denom = green + nir
    out = np.zeros_like(green)
    valid = denom != 0
    out[valid] = (green[valid] - nir[valid]) / denom[valid]
    return np.clip(out, -1.0, 1.0)


def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """Normalized Difference Vegetation Index = (NIR - Red) / (NIR + Red).
    > 0.4 dense vegetation/forest, 0.1-0.4 sparse vegetation/agriculture,
    < 0.1 urban/bare soil."""
    nir = nir.astype("float32")
    red = red.astype("float32")
    denom = nir + red
    out = np.zeros_like(nir)
    valid = denom != 0
    out[valid] = (nir[valid] - red[valid]) / denom[valid]
    return np.clip(out, -1.0, 1.0)
