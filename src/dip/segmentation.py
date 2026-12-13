"""Chapter 10: Image Segmentation (Gonzalez & Woods, 4e; Sonka Ch. 6-7).

Clean-room implementations of Marr-Hildreth LoG zero-crossings, 4-stage Canny
edge detection, Hough line detection, iterative global & Otsu optimum
thresholding, separable local adaptive thresholding (mean, Gaussian, Niblack,
Sauvola), seeded region growing, and grayscale/color K-means clustering.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dip.spatial import (
    PaddingMode,
    box_kernel,
    convolve2d,
    convolve2d_separable,
    gaussian_kernel,
    sobel_gradients,
)
from dip.utils import FloatArray, to_float64

BoolArray = NDArray[np.bool_]
AdaptiveMethod = Literal["mean", "gaussian", "sauvola", "niblack"]
RegionRefMode = Literal["seed", "mean"]


def _require_2d_float(image: ArrayLike) -> FloatArray:
    """Validate 2D grayscale image and normalize integer arrays to [0, 1]."""
    arr = to_float64(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}.")
    return arr


def _default_odd_size(sigma: float, *, min_size: int = 3) -> int:
    size = int(2 * np.ceil(3.0 * sigma) + 1)
    return max(min_size, size | 1)


# ---------------------------------------------------------------------------
# 10.1 - 10.2 Edge Detection (Marr-Hildreth LoG & Canny) & Hough Lines
# ---------------------------------------------------------------------------


def log_kernel(size: int = 7, sigma: float = 1.4) -> FloatArray:
    """Construct zero-mean 2D Laplacian-of-Gaussian (LoG) kernel (Gonzalez Eq. 10-19)."""
    if size < 3 or size % 2 == 0:
        raise ValueError("size must be an odd integer >= 3.")
    if sigma <= 0:
        raise ValueError("sigma must be positive.")
    half = size // 2
    ax = np.arange(-half, half + 1, dtype=np.float64)
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    r2 = xx * xx + yy * yy
    s2 = sigma * sigma
    raw = ((r2 - 2.0 * s2) / (s2 * s2)) * np.exp(-r2 / (2.0 * s2))
    return raw - np.mean(raw)


def marr_hildreth_edges(
    image: ArrayLike,
    *,
    sigma: float = 1.4,
    size: int | None = None,
    threshold_ratio: float = 0.04,
    padding: PaddingMode = "reflect",
) -> BoolArray:
    """Detect zero-crossing edges of Laplacian-of-Gaussian response (Sec. 10.2.6)."""
    if threshold_ratio < 0:
        raise ValueError("threshold_ratio must be non-negative.")
    arr = _require_2d_float(image)
    ksize = _default_odd_size(sigma) if size is None else size
    resp = convolve2d(arr, log_kernel(ksize, sigma), padding=padding)
    peak = float(np.max(np.abs(resp)))
    if peak == 0.0:
        return np.zeros(arr.shape, dtype=bool)
    min_jump = threshold_ratio * peak

    # Check sign opposition across horizontal, vertical, and two diagonal opposing pairs
    padded = np.pad(resp, 1, mode="edge")
    center = resp
    opp_pairs = [
        (padded[1:-1, :-2], padded[1:-1, 2:]),
        (padded[:-2, 1:-1], padded[2:, 1:-1]),
        (padded[:-2, :-2], padded[2:, 2:]),
        (padded[:-2, 2:], padded[2:, :-2]),
    ]
    edge_mask = np.zeros(arr.shape, dtype=bool)
    for n1, n2 in opp_pairs:
        opposite_sign = (n1 * n2) < 0.0
        strong_jump = opposite_sign & (np.abs(n1 - n2) >= min_jump)
        # Assign crossing cleanly to the side closer to zero (or negative side on ties)
        at_center = (
            ((center * n1) < 0.0)
            & (np.abs(center) <= np.abs(n1))
            & (np.abs(center - n1) >= min_jump)
        )
        edge_mask |= strong_jump & (np.abs(center) <= np.abs(n1)) & (np.abs(center) <= np.abs(n2))
        edge_mask |= at_center
    return edge_mask


def _canny_nms(magnitude: FloatArray, angle: FloatArray) -> FloatArray:
    """Apply 4-direction Non-Maximum Suppression with tie-safe ridge thinning."""
    h, w = magnitude.shape
    if h < 3 or w < 3:
        return np.zeros_like(magnitude)

    # Round tiny float ULP noise so symmetric step edges thin cleanly to 1-px ridges
    mag_q = np.round(magnitude, 12)
    deg = np.degrees(angle) % 180.0

    # Pad 1 pixel cleanly to vectorize opposing neighbor lookups
    p = np.pad(mag_q, 1, mode="constant", constant_values=0.0)
    n1 = np.zeros_like(mag_q)
    n2 = np.zeros_like(mag_q)

    # 0 deg (horizontal gradient across vertical edges)
    m0 = (deg < 22.5) | (deg >= 157.5)
    n1[m0] = p[1:-1, :-2][m0]
    n2[m0] = p[1:-1, 2:][m0]

    # 45 deg: +x rightward, +y downward -> ridge normal lies along (r-1, c-1) <-> (r+1, c+1)
    m45 = (deg >= 22.5) & (deg < 67.5)
    n1[m45] = p[:-2, :-2][m45]
    n2[m45] = p[2:, 2:][m45]

    # 90 deg (vertical gradient across horizontal edges)
    m90 = (deg >= 67.5) & (deg < 112.5)
    n1[m90] = p[:-2, 1:-1][m90]
    n2[m90] = p[2:, 1:-1][m90]

    # 135 deg: normal lies along (r-1, c+1) <-> (r+1, c-1)
    m135 = (deg >= 112.5) & (deg < 157.5)
    n1[m135] = p[:-2, 2:][m135]
    n2[m135] = p[2:, :-2][m135]

    keep = (mag_q >= n1) & (mag_q > n2) & (mag_q > 0.0)
    out = np.where(keep, magnitude, 0.0)
    # Suppress outer 1-pixel border artifact from replicate Sobel padding
    out[0, :] = 0.0
    out[-1, :] = 0.0
    out[:, 0] = 0.0
    out[:, -1] = 0.0
    return out


def _canny_hysteresis(strong: BoolArray, weak: BoolArray) -> BoolArray:
    """Link 8-connected weak edge pixels reachable from strong anchor edges."""
    h, w = strong.shape
    edges = strong.copy()
    queue: deque[tuple[int, int]] = deque(map(tuple, np.argwhere(strong)))
    while queue:
        r, c = queue.popleft()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and weak[nr, nc] and not edges[nr, nc]:
                    edges[nr, nc] = True
                    queue.append((nr, nc))
    return edges


def canny_edge_detector(
    image: ArrayLike,
    *,
    sigma: float = 1.4,
    low_ratio: float = 0.08,
    high_ratio: float = 0.20,
    return_stages: bool = False,
) -> BoolArray | dict[str, Any]:
    """Run all 4 stages of Canny edge detection (smooth, gradient, NMS, hysteresis)."""
    if sigma <= 0:
        raise ValueError("sigma must be positive.")
    if not 0.0 <= low_ratio <= high_ratio:
        raise ValueError("Require 0 <= low_ratio <= high_ratio.")

    arr = _require_2d_float(image)
    ksize = _default_odd_size(sigma)
    smoothed = convolve2d_separable(arr, gaussian_kernel(ksize, sigma), padding="reflect")
    gx, gy, mag = sobel_gradients(smoothed, padding="replicate")
    angle = np.arctan2(gy, gx)
    nms = _canny_nms(mag, angle)

    max_nms = float(np.max(nms))
    if max_nms == 0.0:
        empty = np.zeros(arr.shape, dtype=bool)
        if return_stages:
            return {
                "smoothed": smoothed,
                "magnitude": mag,
                "angle": angle,
                "nms": nms,
                "strong": empty,
                "weak": empty,
                "edges": empty,
            }
        return empty

    high_thresh = high_ratio * max_nms
    low_thresh = low_ratio * max_nms
    strong = nms >= high_thresh
    weak = (nms >= low_thresh) & (nms < high_thresh)
    edges = _canny_hysteresis(strong, weak)

    if return_stages:
        return {
            "smoothed": smoothed,
            "magnitude": mag,
            "angle": angle,
            "nms": nms,
            "strong": strong,
            "weak": weak,
            "edges": edges,
        }
    return edges


def hough_accumulator(
    edges: ArrayLike,
    *,
    theta_step_deg: float = 1.0,
    rho_step: float = 1.0,
) -> tuple[NDArray[np.int64], FloatArray, FloatArray]:
    """Compute parameter-space accumulator for lines `x*cos(t) + y*sin(t) = rho`."""
    if theta_step_deg <= 0 or rho_step <= 0:
        raise ValueError("theta_step_deg and rho_step must be positive.")
    mask = np.asarray(edges, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D edge map, got shape {mask.shape}.")

    h, w = mask.shape
    diag = float(np.ceil(np.hypot(h, w)))
    rhos = np.arange(-diag, diag + rho_step * 0.5, rho_step, dtype=np.float64)
    thetas_deg = np.arange(-90.0, 90.0, theta_step_deg, dtype=np.float64)
    thetas_rad = np.deg2rad(thetas_deg)

    acc = np.zeros((len(rhos), len(thetas_deg)), dtype=np.int64)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return acc, thetas_deg, rhos

    cos_t = np.cos(thetas_rad)[None, :]
    sin_t = np.sin(thetas_rad)[None, :]
    rho_vals = xs[:, None].astype(np.float64) * cos_t + ys[:, None].astype(np.float64) * sin_t
    rho_idx = np.round((rho_vals - rhos[0]) / rho_step).astype(np.int64)
    rho_idx = np.clip(rho_idx, 0, len(rhos) - 1)

    t_idx = np.broadcast_to(np.arange(len(thetas_deg), dtype=np.int64), rho_idx.shape)
    np.add.at(acc, (rho_idx, t_idx), 1)
    return acc, thetas_deg, rhos


def hough_lines(
    edges: ArrayLike,
    *,
    theta_step_deg: float = 1.0,
    rho_step: float = 1.0,
    threshold_ratio: float = 0.5,
    num_peaks: int = 10,
    nms_size: tuple[int, int] = (9, 15),
) -> list[tuple[float, float, int]]:
    """Detect dominant `(rho, theta_deg, votes)` lines via Hough accumulator NMS."""
    if not 0.0 <= threshold_ratio <= 1.0:
        raise ValueError("threshold_ratio must lie in [0.0, 1.0].")
    acc, thetas_deg, rhos = hough_accumulator(
        edges, theta_step_deg=theta_step_deg, rho_step=rho_step
    )
    max_votes = int(np.max(acc))
    if max_votes == 0 or num_peaks < 1:
        return []

    min_votes = max(1, int(np.ceil(threshold_ratio * max_votes)))
    work = acc.copy()
    nh, nw = max(1, nms_size[0] // 2), max(1, nms_size[1] // 2)
    peaks: list[tuple[float, float, int]] = []

    for _ in range(num_peaks):
        flat_idx = int(np.argmax(work))
        r_i, t_i = divmod(flat_idx, work.shape[1])
        votes = int(work[r_i, t_i])
        if votes < min_votes:
            break
        peaks.append((float(rhos[r_i]), float(thetas_deg[t_i]), votes))
        r0, r1 = max(0, r_i - nh), min(work.shape[0], r_i + nh + 1)
        t0, t1 = max(0, t_i - nw), min(work.shape[1], t_i + nw + 1)
        work[r0:r1, t0:t1] = 0
    return peaks


# ---------------------------------------------------------------------------
# 10.3 Global, Otsu Optimum, & Local Adaptive Thresholding
# ---------------------------------------------------------------------------


def basic_global_threshold(
    image: ArrayLike,
    *,
    tol: float = 1e-4,
    max_iter: int = 100,
) -> float:
    """Find iterative two-class midpoint threshold (Gonzalez Sec. 10.3.2)."""
    arr = _require_2d_float(image)
    t = float(np.mean(arr))
    for _ in range(max_iter):
        fg = arr > t
        if np.all(fg) or not np.any(fg):
            break
        t_next = 0.5 * (float(np.mean(arr[fg])) + float(np.mean(arr[~fg])))
        if abs(t_next - t) < tol:
            return t_next
        t = t_next
    return t


def otsu_threshold_with_variance(
    image: ArrayLike,
    *,
    nbins: int = 256,
) -> tuple[float, float]:
    """Compute Otsu optimal threshold maximizing between-class variance (Eqs. 10-57..63).

    Returns `(threshold, separability_eta)` where `eta = sigma_B^2 / sigma_G^2`.
    """
    if nbins < 2:
        raise ValueError("nbins must be at least 2.")
    arr = _require_2d_float(image)
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi <= lo:
        return lo, 0.0

    hist, bin_edges = np.histogram(arr.ravel(), bins=nbins, range=(lo, hi))
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    probs = hist.astype(np.float64) / float(arr.size)

    w1 = np.cumsum(probs)
    w2 = 1.0 - w1
    mu_cum = np.cumsum(probs * centers)
    mu_total = float(mu_cum[-1])
    total_var = float(np.sum(((centers - mu_total) ** 2) * probs))

    # Avoid division by zero at empty cumulative tails
    valid = (w1 > 0.0) & (w2 > 0.0)
    mu1 = np.where(valid, mu_cum / np.where(valid, w1, 1.0), 0.0)
    mu2 = np.where(valid, (mu_total - mu_cum) / np.where(valid, w2, 1.0), 0.0)
    between_var = np.where(valid, w1 * w2 * ((mu1 - mu2) ** 2), -1.0)

    best_var = float(np.max(between_var))
    # Average ties to match scikit-image threshold_otsu convention cleanly
    best_thresh = float(np.mean(centers[between_var == best_var]))
    eta = best_var / total_var if total_var > 0.0 else 0.0
    return best_thresh, eta


def otsu_threshold(image: ArrayLike, *, nbins: int = 256) -> float:
    """Compute Otsu global optimum threshold matching `skimage.filters.threshold_otsu`."""
    thresh, _ = otsu_threshold_with_variance(image, nbins=nbins)
    return thresh


def adaptive_threshold(
    image: ArrayLike,
    window_size: int = 15,
    *,
    method: AdaptiveMethod = "gaussian",
    offset: float = 0.02,
    k: float = 0.2,
    padding: PaddingMode = "reflect",
) -> BoolArray:
    """Threshold using local neighborhood statistics (mean, Gaussian, Niblack, Sauvola)."""
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer >= 3.")
    arr = _require_2d_float(image)

    if method in ("mean", "niblack", "sauvola"):
        kernel = box_kernel(window_size)
    elif method == "gaussian":
        sigma = max(window_size / 6.0, 1.0)
        kernel = gaussian_kernel(window_size, sigma)
    else:
        raise ValueError(f"Unsupported adaptive method: {method}.")

    local_mean = convolve2d_separable(arr, kernel, padding=padding)
    if method in ("mean", "gaussian"):
        return arr > (local_mean - offset)

    local_sq_mean = convolve2d_separable(arr * arr, kernel, padding=padding)
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean * local_mean, 0.0))
    if method == "niblack":
        thresh = local_mean + k * local_std - offset
        return arr > thresh

    # Sauvola dynamic threshold normalized by dynamic range R = 0.5 for [0, 1] floats
    thresh = local_mean * (1.0 + k * (local_std / 0.5 - 1.0))
    return arr > thresh


# ---------------------------------------------------------------------------
# 10.4 - 10.6 Region Growing & Grayscale / Color K-Means Clustering
# ---------------------------------------------------------------------------


def region_growing(
    image: ArrayLike,
    seeds: Sequence[tuple[int, int]],
    threshold: float,
    *,
    connectivity: Literal[4, 8] = 8,
    reference: RegionRefMode = "seed",
) -> BoolArray:
    """Segment connected pixels via BFS predicate `|f(p) - ref| <= threshold` (Sec. 10.4.1)."""
    if threshold < 0:
        raise ValueError("threshold must be non-negative.")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")
    if reference not in ("seed", "mean"):
        raise ValueError("reference must be 'seed' or 'mean'.")

    arr = _require_2d_float(image)
    h, w = arr.shape
    mask = np.zeros((h, w), dtype=bool)
    if not seeds:
        return mask

    offsets = (
        [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if connectivity == 4
        else [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    )

    queue: deque[tuple[int, int, float]] = deque()
    sum_val = 0.0
    count = 0
    for sr, sc in seeds:
        if not (0 <= sr < h and 0 <= sc < w):
            raise ValueError(f"Seed {(sr, sc)} outside image bounds {(h, w)}.")
        if not mask[sr, sc]:
            val = float(arr[sr, sc])
            mask[sr, sc] = True
            sum_val += val
            count += 1
            queue.append((sr, sc, val))

    while queue:
        r, c, seed_val = queue.popleft()
        ref_val = seed_val if reference == "seed" else (sum_val / count)
        for dr, dc in offsets:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not mask[nr, nc]:
                cand = float(arr[nr, nc])
                if abs(cand - ref_val) <= threshold:
                    mask[nr, nc] = True
                    sum_val += cand
                    count += 1
                    queue.append((nr, nc, seed_val))
    return mask


def kmeans_segment(
    image: ArrayLike,
    k: int = 3,
    *,
    max_iter: int = 50,
    tol: float = 1e-5,
    spatial_weight: float = 0.0,
    seed: int = 0,
) -> tuple[NDArray[np.int64], FloatArray]:
    """Segment grayscale `(H, W)` or RGB `(H, W, 3)` image with K-means++ clustering."""
    if k < 1:
        raise ValueError("Number of clusters k must be positive.")
    if spatial_weight < 0.0:
        raise ValueError("spatial_weight must be non-negative.")

    arr = to_float64(image)
    if arr.ndim == 2:
        h, w = arr.shape
        features = arr.reshape(-1, 1)
    elif arr.ndim == 3 and arr.shape[-1] in (3, 4):
        h, w = arr.shape[:2]
        features = arr.reshape(-1, arr.shape[-1])
    else:
        raise ValueError(f"Expected 2D or (H, W, 3/4) image, got shape {arr.shape}.")

    n_pixels = h * w
    if k > n_pixels:
        raise ValueError(f"k={k} cannot exceed pixel count {n_pixels}.")

    if spatial_weight > 0.0:
        yy, xx = np.mgrid[:h, :w]
        coords = np.column_stack(
            [
                (yy.ravel() / max(h - 1, 1)) * spatial_weight,
                (xx.ravel() / max(w - 1, 1)) * spatial_weight,
            ]
        )
        feat_mat = np.hstack([features, coords])
    else:
        feat_mat = features

    # K-means++ deterministic seeding
    rng = np.random.default_rng(seed)
    centers = np.empty((k, feat_mat.shape[1]), dtype=np.float64)
    centers[0] = feat_mat[int(rng.integers(0, n_pixels))]
    closest_d2 = np.sum((feat_mat - centers[0]) ** 2, axis=1)
    for c_idx in range(1, k):
        total = float(np.sum(closest_d2))
        probs = closest_d2 / total if total > 0.0 else np.full(n_pixels, 1.0 / n_pixels)
        nxt_idx = int(rng.choice(n_pixels, p=probs))
        centers[c_idx] = feat_mat[nxt_idx]
        new_d2 = np.sum((feat_mat - centers[c_idx]) ** 2, axis=1)
        closest_d2 = np.minimum(closest_d2, new_d2)

    labels = np.zeros(n_pixels, dtype=np.int64)
    for _ in range(max_iter):
        dists = np.sum((feat_mat[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        new_labels = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        for c_idx in range(k):
            members = feat_mat[new_labels == c_idx]
            if members.size > 0:
                new_centers[c_idx] = np.mean(members, axis=0)
        shift = float(np.max(np.linalg.norm(new_centers - centers, axis=1)))
        labels = new_labels
        centers = new_centers
        if shift < tol:
            break

    return labels.reshape(h, w), centers[:, : features.shape[1]]
