"""Chapter 4 — Filtering in the Frequency Domain (2D DFT, LP/HP, Homomorphic, Notch, FFT)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dip.utils import FloatArray, to_float64

ComplexArray = NDArray[np.complex128]
FilterKind = Literal["ideal", "butterworth", "gaussian"]


def _require_2d_float(image: ArrayLike) -> FloatArray:
    arr = to_float64(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}.")
    return arr


def padded_shape(image_shape: tuple[int, int]) -> tuple[int, int]:
    """Return the standard Gonzalez 2M x 2N zero-padded frequency rectangle size."""
    h, w = image_shape
    if h <= 0 or w <= 0:
        raise ValueError("Image dimensions must be positive.")
    return (2 * h, 2 * w)


def _centered_freq_coords(shape: tuple[int, int]) -> tuple[FloatArray, FloatArray]:
    """Return centered 2-D frequency coordinate grids `(uu, vv)` preserving Hermitian symmetry."""
    p, q = shape
    if p <= 0 or q <= 0:
        raise ValueError("Frequency grid dimensions must be positive.")
    u = np.fft.fftshift(np.fft.fftfreq(p, d=1.0 / p))
    v = np.fft.fftshift(np.fft.fftfreq(q, d=1.0 / q))
    return np.meshgrid(u, v, indexing="ij")


def frequency_distance_grid(shape: tuple[int, int]) -> FloatArray:
    """Compute centered Euclidean distance D(u, v) for a P x Q frequency rectangle."""
    uu, vv = _centered_freq_coords(shape)
    return np.hypot(uu, vv)


def fft2_centered(image: ArrayLike, *, padded: bool = False) -> ComplexArray:
    """Compute the centered 2-D DFT, optionally zero-padding to 2M x 2N first."""
    arr = _require_2d_float(image)
    if padded:
        p, q = padded_shape(arr.shape)
        canvas = np.zeros((p, q), dtype=np.float64)
        canvas[: arr.shape[0], : arr.shape[1]] = arr
        arr = canvas
    return np.fft.fftshift(np.fft.fft2(arr))


def ifft2_centered(spectrum: ArrayLike) -> ComplexArray:
    """Compute the inverse 2-D DFT of a centered frequency spectrum."""
    spec = np.asarray(spectrum, dtype=np.complex128)
    if spec.ndim != 2:
        raise ValueError(f"Expected 2D spectrum, got shape {spec.shape}.")
    return np.fft.ifft2(np.fft.ifftshift(spec))


def log_magnitude_spectrum(spectrum: ArrayLike) -> FloatArray:
    """Compute normalized log-magnitude spectrum log(1 + |F(u, v)|) in [0, 1] for display."""
    mag = np.log1p(np.abs(np.asarray(spectrum)))
    max_val = float(np.max(mag))
    return mag / max_val if max_val > 0.0 else mag


def frequency_filter(
    image: ArrayLike,
    transfer_fn: ArrayLike,
    *,
    pad: bool = True,
    return_imaginary_max: bool = False,
) -> FloatArray | tuple[FloatArray, float]:
    """Filter a 2D image in the frequency domain with a centered transfer function H(u, v).

    Parameters
    ----------
    image:
        2D grayscale input image of shape `(M, N)`.
    transfer_fn:
        Centered frequency filter `H(u, v)` matching `(2M, 2N)` if `pad=True` or
        `(M, N)` if `pad=False` (or matching an explicit shape via `transfer_fn.shape`).
    pad:
        If True (default), zero-pad input to `(2M, 2N)` to eliminate wraparound error
        and crop back to `(M, N)`.
    return_imaginary_max:
        If True, also return `max(|imag(spatial_out)|)` to diagnose symmetry violations.
    """
    arr = _require_2d_float(image)
    h_fn = np.asarray(transfer_fn)
    m, n = arr.shape
    target_shape = padded_shape((m, n)) if pad else (m, n)
    if h_fn.shape != target_shape:
        raise ValueError(
            f"Expected transfer_fn shape {target_shape} for pad={pad}, got {h_fn.shape}."
        )

    f_centered = fft2_centered(arr, padded=pad)
    g_complex = ifft2_centered(f_centered * h_fn)
    imag_max = float(np.max(np.abs(np.imag(g_complex))))
    g_real = np.real(g_complex)[:m, :n]
    if return_imaginary_max:
        return g_real, imag_max
    return g_real


def spatial_kernel_to_otf(
    kernel: ArrayLike,
    output_shape: tuple[int, int],
    *,
    centered: bool = True,
) -> ComplexArray:
    """Convert an odd-sized 2D spatial kernel into a frequency transfer function of `output_shape`.

    Circularly shifts the kernel center to `(0, 0)` before `fft2` so frequency
    multiplication matches `dip.spatial.convolve2d(..., padding="zero")` identically.
    """
    k = np.asarray(kernel, dtype=np.float64)
    if k.ndim != 2:
        raise ValueError(f"Expected 2D kernel, got shape {k.shape}.")
    kh, kw = k.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("Kernel dimensions must be odd.")
    p, q = output_shape
    if p < kh or q < kw:
        raise ValueError(f"output_shape {output_shape} must be >= kernel shape {k.shape}.")

    canvas = np.zeros((p, q), dtype=np.float64)
    canvas[:kh, :kw] = k
    canvas = np.roll(canvas, shift=(-(kh // 2), -(kw // 2)), axis=(0, 1))
    otf = np.fft.fft2(canvas)
    return np.fft.fftshift(otf) if centered else otf


def _lowpass_response(
    dist: FloatArray,
    cutoff: float,
    *,
    kind: FilterKind,
    order: int = 2,
) -> FloatArray:
    if cutoff <= 0:
        raise ValueError("cutoff D0 must be positive.")
    if kind == "ideal":
        return (dist <= cutoff).astype(np.float64)
    if kind == "butterworth":
        if order < 1:
            raise ValueError("Butterworth order must be >= 1.")
        return 1.0 / (1.0 + (dist / cutoff) ** (2 * order))
    if kind == "gaussian":
        return np.exp(-(dist**2) / (2.0 * cutoff**2))
    raise ValueError(f"Unknown filter kind: {kind}.")


def ideal_lowpass(shape: tuple[int, int], cutoff: float) -> FloatArray:
    """Ideal Lowpass Filter (ILPF, Gonzalez Eq. 4-111)."""
    return _lowpass_response(frequency_distance_grid(shape), cutoff, kind="ideal")


def butterworth_lowpass(shape: tuple[int, int], cutoff: float, *, order: int = 2) -> FloatArray:
    """Butterworth Lowpass Filter (BLPF, Gonzalez Eq. 4-117)."""
    return _lowpass_response(
        frequency_distance_grid(shape), cutoff, kind="butterworth", order=order
    )


def gaussian_lowpass(shape: tuple[int, int], cutoff: float) -> FloatArray:
    """Gaussian Lowpass Filter (GLPF, Gonzalez Eq. 4-116)."""
    return _lowpass_response(frequency_distance_grid(shape), cutoff, kind="gaussian")


def ideal_highpass(shape: tuple[int, int], cutoff: float) -> FloatArray:
    """Ideal Highpass Filter (IHPF, H_HP = 1 - H_LP)."""
    return 1.0 - ideal_lowpass(shape, cutoff)


def butterworth_highpass(shape: tuple[int, int], cutoff: float, *, order: int = 2) -> FloatArray:
    """Butterworth Highpass Filter (BHPF, H_HP = 1 - H_LP)."""
    return 1.0 - butterworth_lowpass(shape, cutoff, order=order)


def gaussian_highpass(shape: tuple[int, int], cutoff: float) -> FloatArray:
    """Gaussian Highpass Filter (GHPF, H_HP = 1 - H_LP)."""
    return 1.0 - gaussian_lowpass(shape, cutoff)


def high_frequency_emphasis(
    hp_filter: ArrayLike,
    *,
    k1: float = 0.5,
    k2: float = 0.75,
) -> FloatArray:
    """High-frequency-emphasis transfer function `k1 + k2 * H_HP` (Gonzalez Eq. 4-133)."""
    if k1 < 0 or k2 <= 0:
        raise ValueError("Require k1 >= 0 and k2 > 0.")
    return k1 + k2 * np.asarray(hp_filter, dtype=np.float64)


def laplacian_freq_filter(shape: tuple[int, int]) -> FloatArray:
    """Frequency-domain Laplacian transfer function H(u, v) = -4 * pi^2 * D(u, v)^2."""
    d = frequency_distance_grid(shape)
    return -4.0 * (np.pi**2) * (d**2)


def sharpen_laplacian_freq(image: ArrayLike, *, pad: bool = True) -> FloatArray:
    """Sharpen an image using the scaled frequency-domain Laplacian (Gonzalez Eqs. 4-125, 4-126)."""
    arr = _require_2d_float(image)
    target = padded_shape(arr.shape) if pad else arr.shape
    h_lap = laplacian_freq_filter(target)
    lap = frequency_filter(arr, h_lap, pad=pad)
    max_abs = float(np.max(np.abs(lap)))
    lap_scaled = lap / max_abs if max_abs > 0.0 else lap
    return np.clip(arr - lap_scaled, 0.0, 1.0)


def homomorphic_filter(
    image: ArrayLike,
    *,
    gamma_l: float = 0.4,
    gamma_h: float = 2.0,
    c: float = 1.0,
    cutoff: float = 30.0,
    pad: bool = True,
) -> FloatArray:
    """Apply homomorphic illumination-reflectance filtering (Gonzalez Eq. 4-147)."""
    if cutoff <= 0 or c <= 0:
        raise ValueError("cutoff and c must be positive.")
    arr = _require_2d_float(image)
    z = np.log1p(np.maximum(arr, 0.0))
    target = padded_shape(arr.shape) if pad else arr.shape
    d2 = frequency_distance_grid(target) ** 2
    h_homo = (gamma_h - gamma_l) * (1.0 - np.exp(-c * (d2 / (cutoff**2)))) + gamma_l
    filtered_log = frequency_filter(z, h_homo, pad=pad)
    return np.expm1(filtered_log)


def notch_reject_filter(
    shape: tuple[int, int],
    centers: Sequence[tuple[float, float]],
    radii: float | Sequence[float],
    *,
    kind: FilterKind = "butterworth",
    order: int = 2,
) -> FloatArray:
    """Construct a conjugate-symmetric notch reject filter (Gonzalez Eqs. 4-151 to 4-154).

    `centers` specifies `(uk, vk)` offsets relative to the centered DC origin;
    each notch automatically includes its conjugate pair `(-uk, -vk)`.
    """
    if not centers:
        raise ValueError("centers must contain at least one (uk, vk) offset.")
    if isinstance(radii, int | float):
        radii_list = [float(radii)] * len(centers)
    else:
        radii_list = [float(r) for r in radii]
        if len(radii_list) != len(centers):
            raise ValueError("radii length must match centers length.")

    p, q = shape
    uu, vv = _centered_freq_coords(shape)

    h_nr = np.ones(shape, dtype=np.float64)
    for (uk, vk), d0k in zip(centers, radii_list, strict=True):
        # Periodic wrapped distances preserve exact Hermitian symmetry at Nyquist bins
        du_pos = np.mod(uu - uk + p / 2.0, p) - p / 2.0
        dv_pos = np.mod(vv - vk + q / 2.0, q) - q / 2.0
        du_neg = np.mod(uu + uk + p / 2.0, p) - p / 2.0
        dv_neg = np.mod(vv + vk + q / 2.0, q) - q / 2.0
        d_pos = np.hypot(du_pos, dv_pos)
        d_neg = np.hypot(du_neg, dv_neg)
        hp_pos = 1.0 - _lowpass_response(d_pos, d0k, kind=kind, order=order)
        hp_neg = 1.0 - _lowpass_response(d_neg, d0k, kind=kind, order=order)
        h_nr *= hp_pos * hp_neg
    return h_nr


def fft1d_radix2(signal: ArrayLike) -> ComplexArray:
    """Compute the 1-D Cooley-Tukey radix-2 FFT for power-of-two length vectors."""
    x = np.asarray(signal, dtype=np.complex128)
    if x.ndim != 1:
        raise ValueError(f"Expected 1D signal, got shape {x.shape}.")
    n = x.shape[0]
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Signal length must be a positive power of 2, got {n}.")
    if n == 1:
        return x.copy()

    even = fft1d_radix2(x[0::2])
    odd = fft1d_radix2(x[1::2])
    k = np.arange(n // 2, dtype=np.float64)
    twiddle = np.exp(-2j * np.pi * k / n) * odd
    return np.concatenate([even + twiddle, even - twiddle])


def ifft1d_radix2(spectrum: ArrayLike) -> ComplexArray:
    """Compute the inverse 1-D radix-2 FFT via conjugation duality."""
    x = np.asarray(spectrum, dtype=np.complex128)
    n = x.shape[0]
    return np.conjugate(fft1d_radix2(np.conjugate(x))) / n
