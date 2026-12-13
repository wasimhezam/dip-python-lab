"""Chapter 3 — Intensity Transformations and Spatial Filtering."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike

from dip.utils import FloatArray, to_float64, to_uint8

PaddingMode = Literal["zero", "reflect", "replicate"]


def _require_2d_float(image: ArrayLike) -> FloatArray:
    arr = to_float64(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}.")
    return arr


def negative(image: ArrayLike, *, max_val: float = 1.0) -> FloatArray:
    """Compute intensity negative s = max_val - r on normalized [0, 1] scale."""
    arr = to_float64(image)
    return max_val - arr


def log_transform(image: ArrayLike, *, c: float = 1.0) -> FloatArray:
    """Compute s = c * log(1 + r) intensity compression."""
    arr = to_float64(image)
    return c * np.log1p(np.maximum(arr, 0.0))


def gamma_transform(image: ArrayLike, gamma: float, *, c: float = 1.0) -> FloatArray:
    """Compute power-law intensity transformation s = c * r**gamma."""
    if gamma <= 0:
        raise ValueError("gamma must be positive.")
    arr = to_float64(image)
    return c * np.power(np.clip(arr, 0.0, None), gamma)


def _cdf_from_uint8(arr_u8: np.ndarray, nbins: int) -> FloatArray:
    hist, _ = np.histogram(arr_u8.ravel(), bins=nbins, range=(0, 256))
    pdf = hist.astype(np.float64) / arr_u8.size
    return np.cumsum(pdf)


def histogram_equalize(image: ArrayLike, *, nbins: int = 256) -> FloatArray:
    """Equalize grayscale histogram via discrete CDF mapping (returns float64 in [0, 1])."""
    arr = _require_2d_float(image)
    arr_u8 = to_uint8(arr)
    cdf = _cdf_from_uint8(arr_u8, nbins=nbins)
    lut = np.round(cdf * (nbins - 1)) / (nbins - 1)
    return lut[arr_u8]


def histogram_match(source: ArrayLike, reference: ArrayLike, *, nbins: int = 256) -> FloatArray:
    """Transform `source` intensities so its histogram matches `reference` via CDF inversion."""
    src_u8 = to_uint8(_require_2d_float(source))
    ref_u8 = to_uint8(_require_2d_float(reference))
    src_cdf = _cdf_from_uint8(src_u8, nbins=nbins)
    ref_cdf = _cdf_from_uint8(ref_u8, nbins=nbins)

    # For each source intensity k, pick smallest target level z with ref_cdf[z] >= src_cdf[k]
    lut = np.searchsorted(ref_cdf, src_cdf, side="left")
    lut = np.clip(lut, 0, nbins - 1).astype(np.float64) / (nbins - 1)
    return lut[src_u8]


def pad_image(
    image: ArrayLike,
    pad_h: int,
    pad_w: int,
    *,
    mode: PaddingMode = "zero",
) -> FloatArray:
    """Pad a 2D image symmetrically using zero, reflect, or replicate boundary extension."""
    arr = _require_2d_float(image)
    if pad_h < 0 or pad_w < 0:
        raise ValueError("Padding widths must be non-negative.")
    pad_width = ((pad_h, pad_h), (pad_w, pad_w))
    if mode == "zero":
        return np.pad(arr, pad_width, mode="constant", constant_values=0.0)
    if mode == "reflect":
        return np.pad(arr, pad_width, mode="reflect")
    if mode == "replicate":
        return np.pad(arr, pad_width, mode="edge")
    raise ValueError(f"Unsupported padding mode: {mode}.")


def correlate2d(
    image: ArrayLike,
    kernel: ArrayLike,
    *,
    padding: PaddingMode = "zero",
) -> FloatArray:
    """Compute 2D spatial correlation with an odd-sized kernel (`same` output shape)."""
    arr = _require_2d_float(image)
    k = np.asarray(kernel, dtype=np.float64)
    if k.ndim != 2:
        raise ValueError(f"Expected 2D kernel, got shape {k.shape}.")
    kh, kw = k.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("Kernel dimensions must be odd to define an unambiguous center.")
    padded = pad_image(arr, kh // 2, kw // 2, mode=padding)
    windows = sliding_window_view(padded, (kh, kw))
    return np.einsum("ijmn,mn->ij", windows, k, optimize=True)


def convolve2d(
    image: ArrayLike,
    kernel: ArrayLike,
    *,
    padding: PaddingMode = "zero",
) -> FloatArray:
    """Compute 2D spatial convolution (180-degree rotated kernel followed by correlation)."""
    k = np.asarray(kernel, dtype=np.float64)
    return correlate2d(image, k[::-1, ::-1], padding=padding)


def separate_kernel(kernel: ArrayLike, *, tol: float = 1e-10) -> tuple[FloatArray, FloatArray]:
    """Factor a rank-1 separable 2D kernel into (col_vec, row_vec) via SVD: K ≈ col @ row^T."""
    k = np.asarray(kernel, dtype=np.float64)
    if k.ndim != 2:
        raise ValueError(f"Expected 2D kernel, got shape {k.shape}.")
    u, s, vt = np.linalg.svd(k, full_matrices=False)
    if s[0] == 0.0:
        return np.zeros(k.shape[0], dtype=np.float64), np.zeros(k.shape[1], dtype=np.float64)
    if len(s) > 1 and s[1] > tol * s[0]:
        raise ValueError("Kernel is not separable within tolerance (rank > 1).")
    scale = np.sqrt(s[0])
    col_vec = u[:, 0] * scale
    row_vec = vt[0, :] * scale
    return col_vec, row_vec


def is_separable(kernel: ArrayLike, *, tol: float = 1e-10) -> bool:
    """Return True if a 2D kernel has numerical rank <= 1."""
    try:
        separate_kernel(kernel, tol=tol)
    except ValueError:
        return False
    return True


def convolve2d_separable(
    image: ArrayLike,
    kernel: ArrayLike,
    *,
    padding: PaddingMode = "zero",
) -> FloatArray:
    """Compute 2D convolution using two 1D passes for a rank-1 separable kernel."""
    col_vec, row_vec = separate_kernel(kernel)
    intermediate = convolve2d(image, col_vec[:, None], padding=padding)
    return convolve2d(intermediate, row_vec[None, :], padding=padding)


def gaussian_kernel(size: int, sigma: float) -> FloatArray:
    """Construct a normalized 2D Gaussian smoothing kernel of odd dimension `size`."""
    if size % 2 == 0 or size < 1:
        raise ValueError("size must be a positive odd integer.")
    if sigma <= 0:
        raise ValueError("sigma must be positive.")
    half = size // 2
    ax = np.arange(-half, half + 1, dtype=np.float64)
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / np.sum(kernel)


def laplacian_kernel(*, diagonal: bool = True) -> FloatArray:
    """Return the standard 3x3 isotropic discrete Laplacian kernel (4- or 8-neighbor)."""
    if diagonal:
        return np.array([[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    return np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def sobel_gradients(
    image: ArrayLike,
    *,
    padding: PaddingMode = "replicate",
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute horizontal/vertical Sobel derivatives (gx, gy) and gradient magnitude."""
    kx = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float64)
    ky = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=np.float64)
    gx = correlate2d(image, kx, padding=padding)
    gy = correlate2d(image, ky, padding=padding)
    mag = np.hypot(gx, gy)
    return gx, gy, mag


def unsharp_mask(
    image: ArrayLike,
    *,
    sigma: float = 1.0,
    k: float = 1.0,
    kernel_size: int = 5,
    padding: PaddingMode = "reflect",
) -> FloatArray:
    """Apply unsharp masking (k = 1) or highboost filtering (k > 1)."""
    if k < 0:
        raise ValueError("k must be non-negative.")
    arr = _require_2d_float(image)
    blurred = convolve2d_separable(arr, gaussian_kernel(kernel_size, sigma), padding=padding)
    mask = arr - blurred
    return arr + k * mask
