"""Shared image type conversions, quantitative metrics, and synthetic test phantoms."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
UInt8Array = NDArray[np.uint8]


def to_float64(image: ArrayLike) -> FloatArray:
    """Convert an image array to float64 normalized to [0.0, 1.0] when integer-typed.

    Avoids the silent MATLAB `im2double` mismatch where `np.float64(uint8_img)`
    leaves values in [0, 255] instead of scaling to [0, 1]. Floating-point inputs
    are cast to `float64` without rescaling.
    """
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}.")
    if np.issubdtype(arr.dtype, np.bool_):
        return arr.astype(np.float64)
    if np.issubdtype(arr.dtype, np.unsignedinteger):
        max_val = float(np.iinfo(arr.dtype).max)
        return arr.astype(np.float64) / max_val
    if np.issubdtype(arr.dtype, np.floating):
        return arr.astype(np.float64, copy=False)
    raise TypeError(f"Unsupported image dtype: {arr.dtype}.")


def to_uint8(image: ArrayLike, *, normalized: bool = True) -> UInt8Array:
    """Convert an image array safely to uint8 with clipping and rounding.

    Parameters
    ----------
    image:
        Input image array.
    normalized:
        If True (default), floating-point inputs are assumed to live in [0.0, 1.0]
        and scaled by 255 before rounding. Existing `uint8` arrays are returned
        unchanged.
    """
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return arr.copy()
    if np.issubdtype(arr.dtype, np.bool_):
        return (arr.astype(np.uint8)) * 255
    f = arr.astype(np.float64, copy=False)
    if normalized and np.issubdtype(arr.dtype, np.floating):
        f = f * 255.0
    return np.round(np.clip(f, 0.0, 255.0)).astype(np.uint8)


def mse(reference: ArrayLike, target: ArrayLike) -> float:
    """Compute Mean Squared Error between two identically shaped images."""
    ref = np.asarray(reference, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if ref.shape != tgt.shape:
        raise ValueError(f"Shape mismatch: {ref.shape} vs {tgt.shape}.")
    return float(np.mean((ref - tgt) ** 2))


def psnr(reference: ArrayLike, target: ArrayLike, *, data_range: float = 1.0) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two images."""
    if data_range <= 0:
        raise ValueError("data_range must be positive.")
    err = mse(reference, target)
    if err == 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range**2) / err))


def make_zone_plate(size: int = 256) -> FloatArray:
    """Generate a synthetic chirp / zone plate image in [0.0, 1.0] for aliasing tests."""
    if size <= 0:
        raise ValueError("size must be positive.")
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    r2 = xx**2 + yy**2
    return 0.5 * (1.0 + np.cos(0.5 * np.pi * size * r2))


def make_step_edge(size: int = 128, *, low: float = 0.2, high: float = 0.8) -> FloatArray:
    """Generate a clean vertical step-edge phantom for gradient and ringing tests."""
    if size <= 1:
        raise ValueError("size must be greater than 1.")
    img = np.full((size, size), low, dtype=np.float64)
    img[:, size // 2 :] = high
    return img


def make_binary_shapes(size: int = 64) -> NDArray[np.bool_]:
    """Generate a synthetic binary image containing distinct rectangles and diagonals."""
    if size < 16:
        raise ValueError("size must be at least 16.")
    img = np.zeros((size, size), dtype=bool)
    img[4 : size // 3, 4 : size // 3] = True
    mid = size // 2
    img[mid - 4 : mid + 4, mid - 4 : mid + 4] = True
    # Diagonal pixel pair to distinguish 4-connectivity vs 8-connectivity
    img[size - 8, size - 8] = True
    img[size - 7, size - 7] = True
    return img
