"""Chapter 3 — Intensity Transformations and Spatial Filtering."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

from dip.utils import FloatArray, to_float64, to_uint8

PaddingMode = Literal["zero", "reflect", "replicate"]
OrderStat = Literal["median", "min", "max", "midpoint"]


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


def contrast_stretch(
    image: ArrayLike,
    r1: float,
    s1: float,
    r2: float,
    s2: float,
) -> FloatArray:
    """Apply 3-segment piecewise linear contrast stretching through (r1, s1) and (r2, s2)."""
    if not (0.0 <= r1 <= r2 <= 1.0 and 0.0 <= s1 <= 1.0 and 0.0 <= s2 <= 1.0):
        raise ValueError("Control points must lie in [0, 1] with r1 <= r2.")
    arr = np.clip(to_float64(image), 0.0, 1.0)
    out = np.empty_like(arr, dtype=np.float64)

    low_mask = arr < r1
    high_mask = arr > r2
    mid_mask = ~(low_mask | high_mask)

    out[low_mask] = (s1 / r1) * arr[low_mask] if r1 > 0.0 else s1
    if r2 > r1:
        out[mid_mask] = s1 + ((s2 - s1) / (r2 - r1)) * (arr[mid_mask] - r1)
    else:
        out[mid_mask] = s2
    out[high_mask] = s2 + ((1.0 - s2) / (1.0 - r2)) * (arr[high_mask] - r2) if r2 < 1.0 else s2
    return out


def bit_plane_slice(image: ArrayLike) -> NDArray[np.uint8]:
    """Decompose an image into 8 binary bit planes shaped `(8, H, W)` from LSB (0) to MSB (7)."""
    arr_u8 = to_uint8(_require_2d_float(image))
    bits = np.arange(8, dtype=np.uint8)[:, None, None]
    return ((arr_u8[None, :, :] >> bits) & 1).astype(np.uint8)


def reconstruct_from_bit_planes(
    planes: NDArray[np.uint8],
    *,
    bits: Iterable[int] = range(8),
) -> FloatArray:
    """Reconstruct a normalized [0.0, 1.0] grayscale image from selected bit-plane indices."""
    arr = np.asarray(planes)
    if arr.ndim != 3 or arr.shape[0] != 8:
        raise ValueError(f"Expected bit planes of shape (8, H, W), got {arr.shape}.")
    acc = np.zeros(arr.shape[1:], dtype=np.uint16)
    for b in bits:
        if not 0 <= b < 8:
            raise ValueError(f"Bit index must be in [0, 7], got {b}.")
        acc += (arr[b].astype(np.uint16) & 1) << b
    return acc.astype(np.float64) / 255.0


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


def local_histogram_equalize(
    image: ArrayLike,
    window_size: int = 15,
    *,
    padding: PaddingMode = "reflect",
) -> FloatArray:
    """Apply sliding-window local histogram equalization (Gonzalez Sec. 3.3.3)."""
    if window_size % 2 == 0 or window_size < 1:
        raise ValueError("window_size must be a positive odd integer.")
    arr_u8 = to_uint8(_require_2d_float(image))
    pad_r = window_size // 2
    padded = to_uint8(pad_image(arr_u8, pad_r, pad_r, mode=padding))

    h, w = arr_u8.shape
    out = np.empty((h, w), dtype=np.float64)
    area = float(window_size * window_size)
    chunk_rows = 64

    for r0 in range(0, h, chunk_rows):
        r1 = min(r0 + chunk_rows, h)
        sub_padded = padded[r0 : r1 + 2 * pad_r, :]
        windows = sliding_window_view(sub_padded, (window_size, window_size))
        center = arr_u8[r0:r1, :, None, None]
        cdf_val = np.count_nonzero(windows <= center, axis=(-2, -1)) / area
        out[r0:r1, :] = np.round(cdf_val * 255.0) / 255.0
    return out


def box_kernel(size: int) -> FloatArray:
    """Construct a normalized 2D averaging (box) kernel of odd dimension `size`."""
    if size % 2 == 0 or size < 1:
        raise ValueError("size must be a positive odd integer.")
    return np.full((size, size), 1.0 / (size * size), dtype=np.float64)


def local_statistics_enhance(
    image: ArrayLike,
    window_size: int = 3,
    *,
    k0: float = 0.0,
    k1: float = 0.25,
    k2: float = 0.0,
    k3: float = 0.1,
    c: float = 4.0,
    padding: PaddingMode = "reflect",
) -> FloatArray:
    """Enhance low-contrast dark regions using local mean/std gating (Gonzalez Sec. 3.3.4)."""
    if window_size % 2 == 0 or window_size < 1:
        raise ValueError("window_size must be a positive odd integer.")
    arr = _require_2d_float(image)
    global_mean = float(np.mean(arr))
    global_std = float(np.std(arr))

    box = box_kernel(window_size)
    local_mean = convolve2d_separable(arr, box, padding=padding)
    local_sq_mean = convolve2d_separable(arr * arr, box, padding=padding)
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean * local_mean, 0.0))

    mask = (
        (local_mean >= k0 * global_mean)
        & (local_mean <= k1 * global_mean)
        & (local_std >= k2 * global_std)
        & (local_std <= k3 * global_std)
    )
    return np.where(mask, c * arr, arr)


def pad_image(
    image: ArrayLike,
    pad_h: int,
    pad_w: int,
    *,
    mode: PaddingMode = "zero",
) -> FloatArray:
    """Pad a 2D image symmetrically using zero, reflect, or replicate boundary extension.

    Note: `mode="reflect"` uses whole-sample reflection (`np.pad(..., mode="reflect")`),
    which matches `scipy.ndimage` `mode="mirror"` and `cv2.BORDER_REFLECT_101`.
    `mode="replicate"` matches `scipy.ndimage` `mode="nearest"` and `cv2.BORDER_REPLICATE`.
    """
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


def order_statistic_filter(
    image: ArrayLike,
    size: int = 3,
    *,
    stat: OrderStat = "median",
    padding: PaddingMode = "reflect",
) -> FloatArray:
    """Apply a nonlinear order-statistic spatial filter (`median`, `min`, `max`, or `midpoint`)."""
    if size % 2 == 0 or size < 1:
        raise ValueError("size must be a positive odd integer.")
    arr = _require_2d_float(image)
    pad_r = size // 2
    padded = pad_image(arr, pad_r, pad_r, mode=padding)
    windows = sliding_window_view(padded, (size, size))

    if stat == "median":
        return np.median(windows, axis=(-2, -1))
    if stat == "min":
        return np.min(windows, axis=(-2, -1))
    if stat == "max":
        return np.max(windows, axis=(-2, -1))
    if stat == "midpoint":
        return 0.5 * (np.min(windows, axis=(-2, -1)) + np.max(windows, axis=(-2, -1)))
    raise ValueError(f"Unsupported order statistic: {stat}.")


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


def dog_bandpass_kernel(size: int, sigma_low: float, sigma_high: float) -> FloatArray:
    """Construct a zero-mean Difference-of-Gaussians spatial bandpass kernel (Sec. 3.7)."""
    if sigma_low <= 0 or sigma_high <= sigma_low:
        raise ValueError("Require 0 < sigma_low < sigma_high.")
    return gaussian_kernel(size, sigma_low) - gaussian_kernel(size, sigma_high)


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


def combine_spatial_enhancement(
    image: ArrayLike,
    *,
    gamma: float = 0.5,
    smooth_size: int = 5,
    padding: PaddingMode = "replicate",
) -> dict[str, FloatArray]:
    """Run the 8-stage combined spatial enhancement pipeline (Gonzalez 4e, Sec. 3.8).

    Stages returned in the dictionary:
    - `original`: input float64 image
    - `laplacian`: negative Laplacian sharpening detail (`-nabla^2 f`)
    - `laplacian_sharpened`: `original + laplacian` (clipped to [0, 1])
    - `sobel`: Sobel gradient magnitude `|grad f|`
    - `smoothed_sobel`: box-smoothed gradient mask normalized to [0, 1]
    - `masked_laplacian`: product `laplacian * smoothed_sobel` (suppresses flat-area noise)
    - `sharpened`: `original + masked_laplacian` (clipped to [0, 1])
    - `final`: gamma-transformed dynamic range enhancement (`sharpened ** gamma`)
    """
    arr = _require_2d_float(image)
    lap_detail = -correlate2d(arr, laplacian_kernel(diagonal=True), padding=padding)
    lap_sharp = np.clip(arr + lap_detail, 0.0, 1.0)

    _, _, sobel_mag = sobel_gradients(arr, padding=padding)
    smoothed = convolve2d_separable(sobel_mag, box_kernel(smooth_size), padding=padding)
    max_s = float(np.max(smoothed))
    mask = smoothed / max_s if max_s > 0.0 else smoothed

    masked_detail = lap_detail * mask
    sharpened = np.clip(arr + masked_detail, 0.0, 1.0)
    final = gamma_transform(sharpened, gamma=gamma)

    return {
        "original": arr,
        "laplacian": lap_detail,
        "laplacian_sharpened": lap_sharp,
        "sobel": sobel_mag,
        "smoothed_sobel": mask,
        "masked_laplacian": masked_detail,
        "sharpened": sharpened,
        "final": final,
    }
