"""Chapter 5 — Image Restoration and Reconstruction."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike

from dip.frequency import (
    butterworth_lowpass,
    fft2_centered,
    frequency_distance_grid,
    ifft2_centered,
    padded_shape,
    spatial_kernel_to_otf,
)
from dip.fundamentals import affine_transform, rotation_matrix
from dip.spatial import PaddingMode, laplacian_kernel, pad_image
from dip.utils import FloatArray, to_float64

ComplexArray = np.ndarray
NoiseKind = Literal["gaussian", "rayleigh", "gamma", "exponential", "uniform", "salt_pepper"]
RadonFilter = Literal["ramp", "hamming", "hann"] | None


def _require_2d_float(image: ArrayLike) -> FloatArray:
    arr = to_float64(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}.")
    return arr


def _validate_odd_window(size: int) -> None:
    if size % 2 == 0 or size < 1:
        raise ValueError("Window size must be a positive odd integer.")


# ---------------------------------------------------------------------------
# 5.2 Noise Models
# ---------------------------------------------------------------------------


def add_noise(
    image: ArrayLike,
    kind: NoiseKind = "gaussian",
    *,
    rng: np.random.Generator | None = None,
    clip: bool = False,
    mean: float = 0.0,
    std: float = 0.05,
    a: float = 0.0,
    b: float = 0.1,
    shape_param: float = 2.0,
    scale: float = 0.05,
    p_salt: float = 0.025,
    p_pepper: float = 0.025,
) -> FloatArray:
    """Add synthetic spatial noise following Gonzalez Sec. 5.2 probability models."""
    arr = _require_2d_float(image)
    gen = np.random.default_rng() if rng is None else rng

    if kind == "gaussian":
        out = arr + gen.normal(loc=mean, scale=std, size=arr.shape)
    elif kind == "rayleigh":
        if b <= 0:
            raise ValueError("Rayleigh parameter b must be positive.")
        u = gen.uniform(1e-12, 1.0, size=arr.shape)
        out = arr + (a + np.sqrt(-b * np.log(u)))
    elif kind == "gamma":
        if shape_param <= 0 or scale <= 0:
            raise ValueError("Gamma shape_param and scale must be positive.")
        out = arr + gen.gamma(shape=shape_param, scale=scale, size=arr.shape)
    elif kind == "exponential":
        if scale <= 0:
            raise ValueError("Exponential scale must be positive.")
        out = arr + gen.exponential(scale=scale, size=arr.shape)
    elif kind == "uniform":
        out = arr + gen.uniform(low=a, high=b, size=arr.shape)
    elif kind == "salt_pepper":
        if p_salt < 0 or p_pepper < 0 or p_salt + p_pepper > 1.0:
            raise ValueError("Require p_salt >= 0, p_pepper >= 0, and p_salt + p_pepper <= 1.")
        out = arr.copy()
        draw = gen.random(size=arr.shape)
        out[draw < p_pepper] = 0.0
        out[draw > 1.0 - p_salt] = 1.0
    else:
        raise ValueError(f"Unsupported noise kind: {kind}.")

    return np.clip(out, 0.0, 1.0) if clip else out


# ---------------------------------------------------------------------------
# 5.3 Spatial Filters for Noise Reduction
# ---------------------------------------------------------------------------


def contraharmonic_mean_filter(
    image: ArrayLike,
    size: int = 3,
    *,
    q: float = 1.5,
    padding: PaddingMode = "reflect",
    eps: float = 1e-12,
) -> FloatArray:
    """Apply contraharmonic mean filter (q>0 reduces pepper, q<0 reduces salt, q=0 arithmetic)."""
    _validate_odd_window(size)
    arr = _require_2d_float(image)
    pad_r = size // 2
    windows = sliding_window_view(pad_image(arr, pad_r, pad_r, mode=padding), (size, size))

    if q == 0.0:
        return np.mean(windows, axis=(-2, -1))
    safe = np.maximum(windows, eps) if q < 0.0 else windows
    num = np.sum(np.power(safe, q + 1.0), axis=(-2, -1))
    den = np.sum(np.power(safe, q), axis=(-2, -1))
    return np.where(np.abs(den) > eps, num / np.where(np.abs(den) > eps, den, 1.0), 0.0)


def geometric_mean_filter(
    image: ArrayLike,
    size: int = 3,
    *,
    padding: PaddingMode = "reflect",
    eps: float = 1e-12,
) -> FloatArray:
    """Apply spatial geometric mean filter: (prod g(r, c))^(1 / mn)."""
    _validate_odd_window(size)
    arr = _require_2d_float(image)
    pad_r = size // 2
    windows = sliding_window_view(pad_image(arr, pad_r, pad_r, mode=padding), (size, size))
    safe = np.maximum(windows, eps)
    return np.exp(np.mean(np.log(safe), axis=(-2, -1)))


def alpha_trimmed_mean_filter(
    image: ArrayLike,
    size: int = 3,
    *,
    d: int = 2,
    padding: PaddingMode = "reflect",
) -> FloatArray:
    """Apply alpha-trimmed mean filter discarding `d` extreme pixels per window."""
    _validate_odd_window(size)
    mn = size * size
    if d < 0 or d >= mn or d % 2 != 0:
        raise ValueError(f"d must be an even integer in [0, {mn - 1}], got {d}.")
    arr = _require_2d_float(image)
    pad_r = size // 2
    windows = sliding_window_view(pad_image(arr, pad_r, pad_r, mode=padding), (size, size))
    sorted_vals = np.sort(windows.reshape(arr.shape[0], arr.shape[1], mn), axis=-1)
    trim = d // 2
    trimmed = sorted_vals[:, :, trim : mn - trim] if trim > 0 else sorted_vals
    return np.mean(trimmed, axis=-1)


def adaptive_median_filter(
    image: ArrayLike,
    max_size: int = 7,
    *,
    padding: PaddingMode = "reflect",
) -> FloatArray:
    """Apply adaptive median filter (Gonzalez Sec. 5.3.4) up to window `max_size`."""
    _validate_odd_window(max_size)
    if max_size < 3:
        raise ValueError("max_size must be an odd integer >= 3.")
    arr = _require_2d_float(image)
    h, w = arr.shape
    out = np.empty_like(arr)
    max_pad = max_size // 2
    padded = pad_image(arr, max_pad, max_pad, mode=padding)

    # Precompute min, median, max across odd window sizes 3, 5, ..., max_size
    sizes = list(range(3, max_size + 1, 2))
    stats_by_size: dict[int, tuple[FloatArray, FloatArray, FloatArray]] = {}
    for s in sizes:
        pad_s = s // 2
        offset = max_pad - pad_s
        sub = padded[offset : offset + h + 2 * pad_s, offset : offset + w + 2 * pad_s]
        win = sliding_window_view(sub, (s, s))
        stats_by_size[s] = (
            np.min(win, axis=(-2, -1)),
            np.median(win, axis=(-2, -1)),
            np.max(win, axis=(-2, -1)),
        )

    unresolved = np.ones((h, w), dtype=bool)
    for s in sizes:
        z_min, z_med, z_max = stats_by_size[s]
        stage_a_ok = (z_med > z_min) & (z_med < z_max)
        decide_now = unresolved & stage_a_ok
        z_xy_ok = (arr > z_min) & (arr < z_max)
        out[decide_now] = np.where(z_xy_ok[decide_now], arr[decide_now], z_med[decide_now])
        unresolved &= ~decide_now

    if np.any(unresolved):
        _, last_med, _ = stats_by_size[sizes[-1]]
        out[unresolved] = last_med[unresolved]
    return out


# ---------------------------------------------------------------------------
# 5.6 - 5.10 Degradation OTFs and Frequency-Domain Restoration
# ---------------------------------------------------------------------------


def turbulence_otf(shape: tuple[int, int], *, k: float = 0.0025) -> FloatArray:
    """Atmospheric turbulence degradation OTF (Gonzalez Eq. 5-68)."""
    if k < 0:
        raise ValueError("Turbulence constant k must be non-negative.")
    d2 = frequency_distance_grid(shape) ** 2
    return np.exp(-k * np.power(d2, 5.0 / 6.0))


def motion_blur_otf(
    shape: tuple[int, int],
    *,
    a: float = 0.05,
    b: float = 0.05,
    t: float = 1.0,
) -> ComplexArray:
    """Linear uniform motion blur degradation OTF (Gonzalez Eq. 5-77, centered)."""
    if t <= 0:
        raise ValueError("Exposure duration t must be positive.")
    p, q = shape
    u = np.fft.fftshift(np.fft.fftfreq(p, d=1.0 / p))
    v = np.fft.fftshift(np.fft.fftfreq(q, d=1.0 / q))
    uu, vv = np.meshgrid(u, v, indexing="ij")
    arg = uu * a + vv * b
    return t * np.sinc(arg) * np.exp(-1j * np.pi * arg)


def _resolve_otf_target(
    arr: FloatArray, otf: ArrayLike, *, pad: bool
) -> tuple[np.ndarray, tuple[int, int]]:
    h_fn = np.asarray(otf)
    target = padded_shape(arr.shape) if pad else arr.shape
    if h_fn.shape != target:
        raise ValueError(f"Expected OTF shape {target} for pad={pad}, got {h_fn.shape}.")
    return h_fn, target


def _apply_restoration_transfer(
    degraded: ArrayLike,
    otf: ArrayLike,
    w_fn: np.ndarray,
    *,
    pad: bool,
) -> FloatArray:
    arr = _require_2d_float(degraded)
    _resolve_otf_target(arr, otf, pad=pad)
    g_spec = fft2_centered(arr, padded=pad)
    restored = np.real(ifft2_centered(w_fn * g_spec))
    return restored[: arr.shape[0], : arr.shape[1]]


def degrade_image(
    image: ArrayLike,
    otf: ArrayLike,
    *,
    noise_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
    pad: bool = False,
) -> FloatArray:
    """Apply linear blur `otf` in the frequency domain plus optional additive Gaussian noise."""
    arr = _require_2d_float(image)
    h_fn, _ = _resolve_otf_target(arr, otf, pad=pad)
    blurred = np.real(ifft2_centered(fft2_centered(arr, padded=pad) * h_fn))
    blurred = blurred[: arr.shape[0], : arr.shape[1]]
    if noise_sigma > 0.0:
        blurred = add_noise(blurred, kind="gaussian", std=noise_sigma, rng=rng, clip=False)
    return blurred


def inverse_filter(
    degraded: ArrayLike,
    otf: ArrayLike,
    *,
    cutoff_radius: float | None = None,
    order: int = 10,
    eps: float = 1e-12,
    pad: bool = False,
) -> FloatArray:
    """Direct or radius-limited inverse filtering (Gonzalez Eq. 5-78)."""
    arr = _require_2d_float(degraded)
    h_fn, target = _resolve_otf_target(arr, otf, pad=pad)
    safe_h = np.where(np.abs(h_fn) >= eps, h_fn, eps)
    w_fn = np.where(np.abs(h_fn) >= eps, 1.0 / safe_h, 0.0)
    if cutoff_radius is not None:
        w_fn = w_fn * butterworth_lowpass(target, cutoff=cutoff_radius, order=order)
    return _apply_restoration_transfer(arr, h_fn, w_fn, pad=pad)


def wiener_filter(
    degraded: ArrayLike,
    otf: ArrayLike,
    *,
    k: float | ArrayLike = 0.01,
    pad: bool = False,
) -> FloatArray:
    """Wiener MMSE restoration filter (Gonzalez Eqs. 5-81 & 5-85)."""
    arr = _require_2d_float(degraded)
    h_fn, _ = _resolve_otf_target(arr, otf, pad=pad)
    k_arr = np.asarray(k, dtype=np.float64)
    if np.any(k_arr < 0):
        raise ValueError("NSR parameter k must be non-negative.")

    denom = np.abs(h_fn) ** 2 + k_arr
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    w_fn = np.where(denom > 0.0, np.conjugate(h_fn) / safe_denom, 0.0)
    return _apply_restoration_transfer(arr, h_fn, w_fn, pad=pad)


def cls_filter(
    degraded: ArrayLike,
    otf: ArrayLike,
    *,
    gamma: float = 0.001,
    pad: bool = False,
) -> FloatArray:
    """Constrained Least Squares (Tikhonov-Laplacian) filter (Gonzalez Eqs. 5-89 & 5-90)."""
    if gamma < 0:
        raise ValueError("Regularization parameter gamma must be non-negative.")
    arr = _require_2d_float(degraded)
    h_fn, target = _resolve_otf_target(arr, otf, pad=pad)

    p_otf = spatial_kernel_to_otf(laplacian_kernel(diagonal=False), target, centered=True)
    denom = np.abs(h_fn) ** 2 + gamma * (np.abs(p_otf) ** 2)
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    w_fn = np.where(denom > 0.0, np.conjugate(h_fn) / safe_denom, 0.0)
    return _apply_restoration_transfer(arr, h_fn, w_fn, pad=pad)


def geometric_mean_restoration_filter(
    degraded: ArrayLike,
    otf: ArrayLike,
    *,
    alpha: float = 0.5,
    beta: float = 1.0,
    k: float | ArrayLike = 0.01,
    eps: float = 1e-12,
    pad: bool = False,
) -> FloatArray:
    """Parametric geometric mean restoration filter (Gonzalez Eq. 5-94)."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1].")
    arr = _require_2d_float(degraded)
    h_fn, _ = _resolve_otf_target(arr, otf, pad=pad)

    k_arr = np.asarray(k, dtype=np.float64)
    h_mag2 = np.abs(h_fn) ** 2
    safe_h = np.where(np.abs(h_fn) > eps, h_fn, eps)
    inv_term = np.where(np.abs(h_fn) > eps, np.conjugate(h_fn) / (np.abs(safe_h) ** 2), 0.0)
    wiener_denom = h_mag2 + beta * k_arr
    safe_w_denom = np.where(wiener_denom > eps, wiener_denom, 1.0)
    wiener_term = np.where(wiener_denom > eps, np.conjugate(h_fn) / safe_w_denom, 0.0)

    mag = np.power(np.abs(inv_term), alpha) * np.power(np.abs(wiener_term), 1.0 - alpha)
    phase = np.where(np.abs(h_fn) > eps, np.conjugate(h_fn) / np.abs(safe_h), 0.0)
    return _apply_restoration_transfer(arr, h_fn, mag * phase, pad=pad)


# ---------------------------------------------------------------------------
# 5.11 Radon Transform & Filtered Backprojection (CT Reconstruction)
# ---------------------------------------------------------------------------


def radon_transform(image: ArrayLike, theta: ArrayLike | None = None) -> FloatArray:
    """Compute parallel-beam Radon sinogram `g(r, theta)` matching skimage projection geometry.

    Parameters
    ----------
    image:
        Square 2D grayscale image of shape `(N, N)`.
    theta:
        1D array of projection angles in degrees (default `np.arange(180)`).
    """
    arr = _require_2d_float(image)
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square image for Radon transform, got {arr.shape}.")
    angles = (
        np.arange(180, dtype=np.float64) if theta is None else np.asarray(theta, dtype=np.float64)
    )
    n = arr.shape[0]
    center = ((n - 1) / 2.0, (n - 1) / 2.0)

    sinogram = np.empty((n, len(angles)), dtype=np.float64)
    for idx, angle in enumerate(angles):
        # Rotating the image by +angle aligns projections along columns (x' = r)
        rotated = affine_transform(
            arr, rotation_matrix(float(-angle), center=center), fill_value=0.0
        )
        sinogram[:, idx] = np.sum(rotated, axis=0)
    return sinogram


def _projection_filter(length: int, filter_name: RadonFilter) -> FloatArray:
    """Build 1D frequency-domain Ram-Lak / Hamming / Hann ramp filter."""
    if filter_name is None:
        return np.ones(length, dtype=np.float64)
    freqs = np.fft.fftfreq(length)
    ramp = 2.0 * np.abs(freqs)  # Discrete ramp matching |w| / pi scaling
    if filter_name == "ramp":
        return ramp
    omega = 2.0 * np.pi * freqs
    if filter_name == "hamming":
        return ramp * (0.54 + 0.46 * np.cos(omega))
    if filter_name == "hann":
        return ramp * (0.5 + 0.5 * np.cos(omega))
    raise ValueError(f"Unsupported Radon filter: {filter_name}.")


def backproject(
    sinogram: ArrayLike,
    theta: ArrayLike | None = None,
    *,
    filter_name: RadonFilter = "ramp",
    output_size: int | None = None,
) -> FloatArray:
    """Reconstruct a 2D image via unfiltered or Filtered Backprojection (Gonzalez Sec. 5.11)."""
    sino = np.asarray(sinogram, dtype=np.float64)
    if sino.ndim != 2:
        raise ValueError(f"Expected 2D sinogram (N_rays, N_angles), got {sino.shape}.")
    n_rays, n_angles = sino.shape
    angles = (
        np.linspace(0.0, 180.0, n_angles, endpoint=False)
        if theta is None
        else np.asarray(theta, dtype=np.float64)
    )
    if len(angles) != n_angles:
        raise ValueError("theta length must match number of sinogram columns.")

    size = n_rays if output_size is None else output_size
    if filter_name is not None:
        pad_len = max(64, int(2 ** np.ceil(np.log2(2 * n_rays))))
        padded_sino = np.zeros((pad_len, n_angles), dtype=np.float64)
        padded_sino[:n_rays, :] = sino
        filt = _projection_filter(pad_len, filter_name)[:, None]
        filtered = np.real(np.fft.ifft(np.fft.fft(padded_sino, axis=0) * filt, axis=0))[:n_rays, :]
    else:
        filtered = sino

    center = (size - 1) / 2.0
    ray_center = (n_rays - 1) / 2.0
    rr, cc = np.indices((size, size), dtype=np.float64)
    y = rr - center
    x = cc - center
    ray_axis = np.arange(n_rays, dtype=np.float64)

    recon = np.zeros((size, size), dtype=np.float64)
    for idx, angle_deg in enumerate(angles):
        rad = np.deg2rad(angle_deg)
        # Match rotation convention used in radon_transform
        r_proj = x * np.cos(rad) - y * np.sin(rad) + ray_center
        recon += np.interp(r_proj, ray_axis, filtered[:, idx], left=0.0, right=0.0)

    if filter_name is not None:
        return recon * (np.pi / (2.0 * n_angles))
    return recon / float(n_angles)
