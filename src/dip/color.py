"""Chapter 6: Color Image Processing (Gonzalez & Woods, 4e, Sec. 6.1-6.7).

Clean-room implementations of color-space models (RGB, CMY/CMYK, HSI, CIE XYZ,
CIE L*a*b*), pseudocolor mappings, intensity-preserving vs. per-channel color
histogram equalization, HSI/Lab spatial filtering, Di Zenzo color vector edge
detection, and Euclidean/Mahalanobis color segmentation.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dip.spatial import PaddingMode, convolve2d, histogram_equalize, sobel_gradients
from dip.utils import FloatArray, to_float64

ColorEqualizeMode = Literal["hsi", "rgb", "lab"]
ColorFilterSpace = Literal["rgb", "hsi_intensity", "lab_l"]

# IEC 61966-2-1 sRGB <-> CIE XYZ (D65 2-degree standard observer)
_XYZ_FROM_RGB = np.array(
    [
        [0.412453, 0.357580, 0.180423],
        [0.212671, 0.715160, 0.072169],
        [0.019334, 0.119193, 0.950227],
    ],
    dtype=np.float64,
)
_RGB_FROM_XYZ = np.array(
    [
        [3.24048134, -1.53715152, -0.49853633],
        [-0.96925495, 1.87599000, 0.04155593],
        [0.05564664, -0.20404134, 1.05731107],
    ],
    dtype=np.float64,
)
_D65_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)


def _require_color_unit(image: ArrayLike, *, channels: int = 3) -> FloatArray:
    """Validate `(H, W, C)` or `(N, C)` color array and scale unsigned ints to [0, 1]."""
    arr = to_float64(image)
    if arr.ndim not in (2, 3) or arr.shape[-1] != channels:
        raise ValueError(f"Expected color array with shape (..., {channels}), got {arr.shape}.")
    return arr


def _require_color_float(image: ArrayLike, *, channels: int = 3) -> FloatArray:
    """Validate arbitrary-range floating `(H, W, C)` or `(N, C)` array (e.g. XYZ, Lab)."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim not in (2, 3) or arr.shape[-1] != channels:
        raise ValueError(f"Expected color array with shape (..., {channels}), got {arr.shape}.")
    return arr


def _require_image_3ch(image: ArrayLike) -> FloatArray:
    """Validate 2D spatial 3-channel RGB image of shape `(H, W, 3)` normalized to [0, 1]."""
    arr = to_float64(image)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected 3-channel RGB image (H, W, 3), got shape {arr.shape}.")
    return arr


def _require_gray_2d(image: ArrayLike) -> FloatArray:
    """Validate 2D grayscale array normalized to [0, 1]."""
    arr = to_float64(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}.")
    return arr


# ---------------------------------------------------------------------------
# 6.2 Color Models & Exact Conversions
# ---------------------------------------------------------------------------


def rgb_to_luminance(rgb: ArrayLike) -> FloatArray:
    """Compute ITU-R BT.709 / CIE relative luminance Y from sRGB."""
    arr = _require_image_3ch(rgb)
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def rgb_to_cmy(rgb: ArrayLike) -> FloatArray:
    """Convert normalized sRGB in [0, 1] to CMY (Gonzalez Eq. 6-1)."""
    return 1.0 - _require_color_unit(rgb, channels=3)


def cmy_to_rgb(cmy: ArrayLike) -> FloatArray:
    """Convert normalized CMY in [0, 1] to RGB."""
    return 1.0 - _require_color_unit(cmy, channels=3)


def rgb_to_cmyk(rgb: ArrayLike) -> FloatArray:
    """Convert RGB to subtractive CMYK with under-color removal (Gonzalez Eqs. 6-2 to 6-5)."""
    cmy = rgb_to_cmy(rgb)
    k = np.min(cmy, axis=-1)
    denom = 1.0 - k
    out = np.zeros((*cmy.shape[:-1], 4), dtype=np.float64)
    active = denom > 0.0
    out[active, :3] = (cmy[active] - k[active, None]) / denom[active, None]
    out[..., 3] = k
    return out


def cmyk_to_rgb(cmyk: ArrayLike) -> FloatArray:
    """Convert CMYK in [0, 1]^4 back to RGB."""
    arr = _require_color_unit(cmyk, channels=4)
    k = arr[..., 3:4]
    cmy = arr[..., :3] * (1.0 - k) + k
    return 1.0 - cmy


def rgb_to_hsi(rgb: ArrayLike, *, eps: float = 1e-12) -> FloatArray:
    """Convert RGB in [0, 1] to normalized HSI `(H, S, I)` (Gonzalez Eqs. 6-17 to 6-19).

    Hue `H` is normalized to `[0.0, 1.0)` (dividing radians by `2 * pi`),
    Saturation `S` and Intensity `I` lie in `[0.0, 1.0]`. Achromatic pixels
    (`R == G == B` or zero intensity) receive `H = 0.0, S = 0.0`.
    """
    arr = _require_color_unit(rgb, channels=3)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]

    rgb_sum = r + g + b
    intensity = rgb_sum / 3.0

    min_rgb = np.minimum(np.minimum(r, g), b)
    saturation = np.where(rgb_sum > eps, 1.0 - (3.0 * min_rgb) / np.maximum(rgb_sum, eps), 0.0)
    saturation = np.clip(saturation, 0.0, 1.0)

    num = 0.5 * ((r - g) + (r - b))
    den = np.sqrt(np.maximum((r - g) ** 2 + (r - b) * (g - b), 0.0))
    valid_hue = den > eps
    cos_theta = np.where(valid_hue, num / np.where(valid_hue, den, 1.0), 1.0)
    theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))

    h_rad = np.where(b <= g, theta, 2.0 * np.pi - theta)
    hue = np.where(valid_hue, h_rad / (2.0 * np.pi), 0.0)
    hue = np.mod(hue, 1.0)

    return np.stack([hue, saturation, intensity], axis=-1)


def hsi_to_rgb(hsi: ArrayLike, *, clip: bool = True) -> FloatArray:
    """Convert normalized HSI `(H in [0, 1), S, I)` to RGB (Gonzalez Eqs. 6-20 to 6-24)."""
    arr = _require_color_float(hsi, channels=3)
    h_rad = np.mod(arr[..., 0], 1.0) * (2.0 * np.pi)
    s = np.clip(arr[..., 1], 0.0, 1.0)
    intensity = arr[..., 2]

    out = np.zeros_like(arr, dtype=np.float64)
    sector_size = 2.0 * np.pi / 3.0
    # Each 120-degree sector shifts H' into [0, 2pi/3) and cycles (min, dom, rem) indices.
    sector_specs = (
        (0, 2, 0, 1),  # RG sector: B = min, R = dom, G = rem
        (1, 0, 1, 2),  # GB sector: R = min, G = dom, B = rem
        (2, 1, 2, 0),  # BR sector: G = min, B = dom, R = rem
    )
    sector_idx = np.minimum((h_rad // sector_size).astype(np.int64), 2)

    for sec, idx_min, idx_dom, idx_rem in sector_specs:
        mask = sector_idx == sec
        if not np.any(mask):
            continue
        h_local = h_rad[mask] - sec * sector_size
        s_m = s[mask]
        i_m = intensity[mask]

        c_min = i_m * (1.0 - s_m)
        c_dom = i_m * (1.0 + (s_m * np.cos(h_local)) / np.cos(np.pi / 3.0 - h_local))
        c_rem = 3.0 * i_m - (c_min + c_dom)

        out[mask, idx_min] = c_min
        out[mask, idx_dom] = c_dom
        out[mask, idx_rem] = c_rem

    if clip:
        out = np.clip(out, 0.0, 1.0)
    return out


def rgb_to_xyz(rgb: ArrayLike) -> FloatArray:
    """Convert sRGB in [0, 1] to CIE XYZ (D65 2-degree illuminant)."""
    arr = _require_color_unit(rgb, channels=3)
    linear = np.where(arr > 0.04045, np.power((arr + 0.055) / 1.055, 2.4), arr / 12.92)
    return linear @ _XYZ_FROM_RGB.T


def xyz_to_rgb(xyz: ArrayLike, *, clip: bool = True) -> FloatArray:
    """Convert CIE XYZ (D65 2-degree) back to sRGB in [0, 1]."""
    arr = _require_color_float(xyz, channels=3)
    linear = arr @ _RGB_FROM_XYZ.T
    positive = linear > 0.0031308
    safe_lin = np.where(positive, linear, 1.0)
    srgb = np.where(positive, 1.055 * np.power(safe_lin, 1.0 / 2.4) - 0.055, 12.92 * linear)
    return np.clip(srgb, 0.0, 1.0) if clip else srgb


def rgb_to_lab(rgb: ArrayLike) -> FloatArray:
    """Convert sRGB in [0, 1] to perceptually uniform CIE L*a*b* (D65)."""
    xyz_norm = rgb_to_xyz(rgb) / _D65_WHITE
    f = np.where(
        xyz_norm > 0.008856,
        np.cbrt(xyz_norm),
        7.787 * xyz_norm + 16.0 / 116.0,
    )
    l_star = 116.0 * f[..., 1] - 16.0
    a_star = 500.0 * (f[..., 0] - f[..., 1])
    b_star = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([l_star, a_star, b_star], axis=-1)


def lab_to_rgb(lab: ArrayLike, *, clip: bool = True) -> FloatArray:
    """Convert CIE L*a*b* (D65) back to sRGB."""
    arr = _require_color_float(lab, channels=3)
    fy = (arr[..., 0] + 16.0) / 116.0
    fx = arr[..., 1] / 500.0 + fy
    fz = np.maximum(fy - arr[..., 2] / 200.0, 0.0)

    f_xyz = np.stack([fx, fy, fz], axis=-1)
    xyz_norm = np.where(
        f_xyz > 0.2068966,
        np.power(f_xyz, 3.0),
        (f_xyz - 16.0 / 116.0) / 7.787,
    )
    return xyz_to_rgb(xyz_norm * _D65_WHITE, clip=clip)


def delta_e_cie76(lab1: ArrayLike, lab2: ArrayLike) -> FloatArray:
    """Compute CIE76 perceptual Euclidean distance Delta-E in L*a*b* space."""
    a1 = _require_color_float(lab1, channels=3)
    a2 = _require_color_float(lab2, channels=3)
    if a1.shape != a2.shape:
        raise ValueError(f"Shape mismatch between Lab arrays: {a1.shape} vs {a2.shape}.")
    return np.sqrt(np.sum((a1 - a2) ** 2, axis=-1))


# ---------------------------------------------------------------------------
# 6.3 Pseudocolor Image Processing
# ---------------------------------------------------------------------------


def pseudocolor_slice(
    gray: ArrayLike,
    thresholds: Sequence[float],
    colors: Sequence[ArrayLike],
) -> FloatArray:
    """Map grayscale intensity intervals into discrete RGB colors (Gonzalez Sec. 6.3.1).

    `thresholds` of length `M` defines `M + 1` bins; `colors` must have length `M + 1`
    with RGB entries in `[0.0, 1.0]`.
    """
    img = _require_gray_2d(gray)
    t_arr = np.asarray(thresholds, dtype=np.float64)
    c_arr = np.asarray(colors, dtype=np.float64)
    if t_arr.ndim != 1 or np.any(np.diff(t_arr) < 0):
        raise ValueError("thresholds must be a 1D non-decreasing sequence.")
    if c_arr.ndim != 2 or c_arr.shape != (len(t_arr) + 1, 3):
        raise ValueError(f"Expected colors of shape ({len(t_arr) + 1}, 3), got {c_arr.shape}.")
    bins = np.digitize(img, t_arr, right=False)
    return c_arr[bins]


def gray_to_color_sinusoids(
    gray: ArrayLike,
    *,
    freqs: tuple[float, float, float] = (1.0, 1.0, 1.0),
    phases: tuple[float, float, float] = (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0),
) -> FloatArray:
    """Apply sinusoidal grayscale-to-RGB mapping `|sin(pi * f_c * I + phi_c)|` (Sec. 6.3.2)."""
    img = _require_gray_2d(gray)
    channels = [
        np.abs(np.sin(np.pi * f_c * img + p_c)) for f_c, p_c in zip(freqs, phases, strict=True)
    ]
    return np.stack(channels, axis=-1)


# ---------------------------------------------------------------------------
# 6.4 - 6.6 Color Enhancement & Spatial Filtering
# ---------------------------------------------------------------------------


def color_histogram_equalize(
    rgb: ArrayLike,
    *,
    mode: ColorEqualizeMode = "hsi",
    nbins: int = 256,
) -> FloatArray:
    """Histogram-equalize a color image using HSI intensity, Lab L*, or naive per-channel RGB."""
    arr = _require_image_3ch(rgb)
    if mode == "hsi":
        hsi = rgb_to_hsi(arr)
        hsi[..., 2] = histogram_equalize(hsi[..., 2], nbins=nbins)
        return hsi_to_rgb(hsi, clip=True)
    if mode == "rgb":
        return np.stack(
            [histogram_equalize(arr[..., c], nbins=nbins) for c in range(3)],
            axis=-1,
        )
    if mode == "lab":
        lab = rgb_to_lab(arr)
        l_norm = np.clip(lab[..., 0] / 100.0, 0.0, 1.0)
        lab[..., 0] = histogram_equalize(l_norm, nbins=nbins) * 100.0
        return lab_to_rgb(lab, clip=True)
    raise ValueError(f"Unsupported color equalization mode: {mode}.")


def color_spatial_filter(
    rgb: ArrayLike,
    kernel: ArrayLike,
    *,
    space: ColorFilterSpace = "hsi_intensity",
    padding: PaddingMode = "reflect",
    clip: bool = True,
) -> FloatArray:
    """Apply a 2D spatial filter in per-channel RGB, HSI intensity, or Lab L* (Sec. 6.6)."""
    arr = _require_image_3ch(rgb)
    if space == "rgb":
        filtered = np.stack(
            [convolve2d(arr[..., c], kernel, padding=padding) for c in range(3)],
            axis=-1,
        )
        return np.clip(filtered, 0.0, 1.0) if clip else filtered
    if space == "hsi_intensity":
        hsi = rgb_to_hsi(arr)
        hsi[..., 2] = np.clip(convolve2d(hsi[..., 2], kernel, padding=padding), 0.0, 1.0)
        return hsi_to_rgb(hsi, clip=clip)
    if space == "lab_l":
        lab = rgb_to_lab(arr)
        lab[..., 0] = np.clip(convolve2d(lab[..., 0], kernel, padding=padding), 0.0, 100.0)
        return lab_to_rgb(lab, clip=clip)
    raise ValueError(f"Unsupported color filter space: {space}.")


# ---------------------------------------------------------------------------
# 6.7 Color Vector Edge Detection & Segmentation
# ---------------------------------------------------------------------------


def color_vector_gradient(
    rgb: ArrayLike,
    *,
    padding: PaddingMode = "replicate",
) -> tuple[FloatArray, FloatArray]:
    """Compute Di Zenzo RGB vector gradient magnitude and angle (Gonzalez Eqs. 6-46 to 6-48)."""
    arr = _require_image_3ch(rgb)
    gxx = np.zeros(arr.shape[:2], dtype=np.float64)
    gyy = np.zeros(arr.shape[:2], dtype=np.float64)
    gxy = np.zeros(arr.shape[:2], dtype=np.float64)

    for c in range(3):
        gx_c, gy_c, _ = sobel_gradients(arr[..., c], padding=padding)
        gxx += gx_c * gx_c
        gyy += gy_c * gy_c
        gxy += gx_c * gy_c

    theta = 0.5 * np.arctan2(2.0 * gxy, gxx - gyy)
    f_sq = 0.5 * ((gxx + gyy) + (gxx - gyy) * np.cos(2.0 * theta) + 2.0 * gxy * np.sin(2.0 * theta))
    magnitude = np.sqrt(np.maximum(f_sq, 0.0))
    return magnitude, theta


def color_segment_euclidean(
    rgb: ArrayLike,
    prototype: ArrayLike,
    threshold: float,
) -> NDArray[np.bool_]:
    """Segment pixels whose Euclidean RGB distance from `prototype` is `<= threshold` (Eq. 6-49)."""
    if threshold < 0:
        raise ValueError("threshold must be non-negative.")
    arr = _require_image_3ch(rgb)
    proto = np.asarray(prototype, dtype=np.float64)
    if proto.shape != (3,):
        raise ValueError(f"Expected 3-element RGB prototype, got shape {proto.shape}.")
    dist = np.linalg.norm(arr - proto, axis=-1)
    return dist <= threshold


def color_segment_mahalanobis(
    rgb: ArrayLike,
    mean_vec: ArrayLike,
    cov_matrix: ArrayLike,
    threshold: float,
    *,
    reg: float = 1e-8,
) -> NDArray[np.bool_]:
    """Segment pixels using generalized Mahalanobis RGB distance (Gonzalez Eq. 6-50)."""
    if threshold < 0:
        raise ValueError("threshold must be non-negative.")
    arr = _require_image_3ch(rgb)
    mu = np.asarray(mean_vec, dtype=np.float64)
    cov = np.asarray(cov_matrix, dtype=np.float64)
    if mu.shape != (3,) or cov.shape != (3, 3):
        raise ValueError(f"Expected mean (3,) and cov (3, 3), got {mu.shape} and {cov.shape}.")

    cov_reg = cov + reg * np.eye(3, dtype=np.float64)
    diff = arr - mu
    solved = np.linalg.solve(cov_reg, diff.reshape(-1, 3).T).T.reshape(arr.shape)
    dist = np.sqrt(np.maximum(np.sum(diff * solved, axis=-1), 0.0))
    return dist <= threshold
