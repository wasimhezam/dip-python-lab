"""Chapter 11: Feature Extraction (Gonzalez & Woods, 4e; Sonka Ch. 8 & 10).

Clean-room implementations of Moore boundary tracing, Freeman 8-chain codes &
shape numbers, Fourier shape descriptors, geometric region descriptors, Hu's 7
moment invariants, Gray-Level Co-occurrence Matrix (GLCM) texture descriptors,
PCA subspace projection/reconstruction, Harris-Stephens corner detection, and
DoG scale-space extrema detection.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

from dip.fundamentals import connected_components
from dip.morphology import cross_se, fill_holes
from dip.spatial import convolve2d_separable, gaussian_kernel, sobel_gradients
from dip.utils import FloatArray, to_float64


def _require_2d_float(image: ArrayLike) -> FloatArray:
    arr = to_float64(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}.")
    return arr


def _require_2d_binary(mask: ArrayLike) -> NDArray[np.bool_]:
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D binary mask, got shape {arr.shape}.")
    return arr.astype(bool)


# ---------------------------------------------------------------------------
# 11.1 - 11.3 Boundary Tracing, Freeman Chain Codes & Fourier Descriptors
# ---------------------------------------------------------------------------

# Clockwise 8-neighbor offsets ordered by standard screen orientation around a pixel
_CW_OFFSETS = [
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
]
# Gonzalez 8-directional Freeman chain mapping: 0=E, 1=NE, 2=N, 3=NW, 4=W, 5=SW, 6=S, 7=SE
_FREEMAN_STEP_MAP: dict[tuple[int, int], int] = {
    (0, 1): 0,
    (-1, 1): 1,
    (-1, 0): 2,
    (-1, -1): 3,
    (0, -1): 4,
    (1, -1): 5,
    (1, 0): 6,
    (1, 1): 7,
}


def trace_boundary(mask: ArrayLike) -> NDArray[np.int64]:
    """Trace outer closed 8-connected boundary via Moore-Neighbor tracing (Sec. 11.1.1)."""
    fg = _require_2d_binary(mask)
    h, w = fg.shape
    padded = np.pad(fg, 1, mode="constant", constant_values=False)
    coords = np.argwhere(padded)
    if coords.size == 0:
        raise ValueError("Cannot trace boundary of an empty mask.")

    # Top-most, then left-most foreground pixel; West neighbor is guaranteed background
    start_r, start_c = int(coords[0, 0]), int(coords[0, 1])
    start = (start_r, start_c)
    backtrack_dir = 4  # West neighbor in _CW_OFFSETS

    if all(not padded[start_r + dr, start_c + dc] for dr, dc in _CW_OFFSETS):
        return np.array([[start_r - 1, start_c - 1]], dtype=np.int64)

    contour: list[tuple[int, int]] = [start]
    cur = start
    # Record initial step after b0 -> b1 for Jacob's stopping criterion
    first_next: tuple[int, int] | None = None
    max_steps = 4 * h * w + 16

    for _ in range(max_steps):
        start_idx = (backtrack_dir + 1) % 8
        nxt = cur
        nxt_backtrack = backtrack_dir
        for step in range(8):
            idx = (start_idx + step) % 8
            dr, dc = _CW_OFFSETS[idx]
            nr, nc = cur[0] + dr, cur[1] + dc
            if padded[nr, nc]:
                nxt = (nr, nc)
                # Backtrack points back toward previous background neighbor
                prev_idx = (idx - 1) % 8
                b_dr, b_dc = _CW_OFFSETS[prev_idx]
                enter_dr, enter_dc = (cur[0] + b_dr) - nr, (cur[1] + b_dc) - nc
                # Guard diagonal backtrack jump onto valid CW offset if non-adjacent
                if (enter_dr, enter_dc) in _CW_OFFSETS:
                    nxt_backtrack = _CW_OFFSETS.index((enter_dr, enter_dc))
                else:
                    opp = (idx + 4) % 8
                    nxt_backtrack = opp
                break

        if first_next is None:
            first_next = nxt
        elif cur == start and nxt == first_next:
            break

        contour.append(nxt)
        cur = nxt
        backtrack_dir = nxt_backtrack

    # Remove closing duplicate of start if appended on return step
    if len(contour) > 1 and contour[-1] == start:
        contour.pop()
    arr = np.asarray(contour, dtype=np.int64) - 1
    return arr


def freeman_chain_code(contour: ArrayLike) -> NDArray[np.int64]:
    """Encode an ordered closed `(N, 2)` `(row, col)` contour into 8-directional Freeman codes."""
    pts = np.asarray(contour, dtype=np.int64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        raise ValueError("contour must be (N, 2) with N >= 2 points.")
    codes: list[int] = []
    n = len(pts)
    for i in range(n):
        step = (int(pts[(i + 1) % n, 0] - pts[i, 0]), int(pts[(i + 1) % n, 1] - pts[i, 1]))
        if step == (0, 0):
            continue
        if step not in _FREEMAN_STEP_MAP:
            raise ValueError(f"Non-8-connected step {step} between consecutive boundary points.")
        codes.append(_FREEMAN_STEP_MAP[step])
    return np.asarray(codes, dtype=np.int64)


def chain_first_difference(code: ArrayLike) -> NDArray[np.int64]:
    """Compute modulo-8 counterclockwise first difference for 90-deg rotation invariance."""
    c = np.asarray(code, dtype=np.int64).ravel()
    if c.size == 0:
        raise ValueError("Chain code cannot be empty.")
    rolled = np.roll(c, -1)
    return (rolled - c) % 8


def shape_number(code: ArrayLike) -> NDArray[np.int64]:
    """Compute minimum-magnitude cyclic rotation of first difference (Gonzalez Sec. 11.1.2)."""
    diff = chain_first_difference(code)
    n = len(diff)
    rotations = [tuple(np.roll(diff, -shift).tolist()) for shift in range(n)]
    return np.asarray(min(rotations), dtype=np.int64)


def fourier_descriptors(
    contour: ArrayLike,
    *,
    normalize: bool = False,
) -> NDArray[np.complex128] | FloatArray:
    """Compute 1-D complex DFT Fourier descriptors of a closed `(N, 2)` contour (Sec. 11.2.3)."""
    pts = np.asarray(contour, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 4:
        raise ValueError("contour must have shape (N, 2) with N >= 4 points.")
    complex_pts = pts[:, 1] + 1j * pts[:, 0]
    desc = np.fft.fft(complex_pts)
    if not normalize:
        return desc

    # Normalize against translation (drop DC), scale (divide by |a[1]|), and rotation (|.|)
    ac = desc.copy()
    ac[0] = 0.0
    scale = float(np.abs(ac[1]))
    if scale > 1e-12:
        ac /= scale
    return np.abs(ac)


def reconstruct_from_fourier(
    descriptors: ArrayLike,
    *,
    num_harmonics: int | None = None,
) -> FloatArray:
    """Reconstruct `(N, 2)` `(row, col)` boundary retaining `num_harmonics` low frequencies."""
    desc = np.asarray(descriptors, dtype=np.complex128).copy()
    n = len(desc)
    if num_harmonics is not None:
        if num_harmonics < 1:
            raise ValueError("num_harmonics must be positive.")
        if num_harmonics < n:
            shifted = np.fft.fftshift(desc)
            center = n // 2
            half = (num_harmonics - 1) // 2
            keep = np.zeros(n, dtype=bool)
            start = max(0, center - half)
            end = min(n, start + num_harmonics)
            keep[start:end] = True
            desc = np.fft.ifftshift(np.where(keep, shifted, 0.0))

    rec_c = np.fft.ifft(desc)
    return np.column_stack([np.imag(rec_c), np.real(rec_c)])


# ---------------------------------------------------------------------------
# 11.4 Region Descriptors, Hu Moments & GLCM Texture Features
# ---------------------------------------------------------------------------


def region_descriptors(mask: ArrayLike) -> dict[str, float]:
    """Compute area, perimeter, compactness, circularity, eccentricity, and Euler number."""
    fg = _require_2d_binary(mask)
    area = float(np.sum(fg))
    if area == 0.0:
        raise ValueError("Mask contains no foreground pixels.")

    contour = trace_boundary(fg)
    if len(contour) <= 1:
        perimeter = 1.0
    else:
        diffs = np.roll(contour, -1, axis=0) - contour
        perimeter = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))

    compactness = (perimeter * perimeter) / area
    circularity = float(min((4.0 * np.pi * area) / (perimeter * perimeter), 1.0))

    # Spatial covariance eigenvalues determine eccentricity of equivalent ellipse
    coords = np.argwhere(fg).astype(np.float64)
    centered = coords - np.mean(coords, axis=0)
    cov = np.cov(centered, rowvar=False) if len(coords) > 1 else np.zeros((2, 2))
    evals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
    eccentricity = float(np.sqrt(1.0 - evals[1] / evals[0])) if evals[0] > 0.0 else 0.0

    _, n_fg = connected_components(fg, connectivity=8)
    holes = fill_holes(fg, se=cross_se(3)) & ~fg
    _, n_holes = connected_components(holes, connectivity=4)

    return {
        "area": area,
        "perimeter": perimeter,
        "compactness": float(compactness),
        "circularity": circularity,
        "eccentricity": eccentricity,
        "euler_number": float(n_fg - n_holes),
    }


def hu_moments(image: ArrayLike) -> FloatArray:
    """Compute Hu's 7 translation/scale/rotation moment invariants (Eqs. 11-18..24)."""
    arr = _require_2d_float(image)
    m00 = float(np.sum(arr))
    if m00 <= 0.0:
        return np.zeros(7, dtype=np.float64)

    yy, xx = np.mgrid[: arr.shape[0], : arr.shape[1]].astype(np.float64)
    y_bar = float(np.sum(yy * arr)) / m00
    x_bar = float(np.sum(xx * arr)) / m00
    dy = yy - y_bar
    dx = xx - x_bar

    def _nu(p: int, q: int) -> float:
        mu_pq = float(np.sum((dy**p) * (dx**q) * arr))
        return mu_pq / (m00 ** (1.0 + 0.5 * (p + q)))

    n20, n02, n11 = _nu(2, 0), _nu(0, 2), _nu(1, 1)
    n30, n12, n21, n03 = _nu(3, 0), _nu(1, 2), _nu(2, 1), _nu(0, 3)

    t1 = n30 + n12
    t2 = n21 + n03
    t3 = n30 - 3.0 * n12
    t4 = 3.0 * n21 - n03

    phi1 = n20 + n02
    phi2 = (n20 - n02) ** 2 + 4.0 * n11 * n11
    phi3 = t3 * t3 + t4 * t4
    phi4 = t1 * t1 + t2 * t2
    phi5 = t3 * t1 * (t1 * t1 - 3.0 * t2 * t2) + t4 * t2 * (3.0 * t1 * t1 - t2 * t2)
    phi6 = (n20 - n02) * (t1 * t1 - t2 * t2) + 4.0 * n11 * t1 * t2
    phi7 = t4 * t1 * (t1 * t1 - 3.0 * t2 * t2) - t3 * t2 * (3.0 * t1 * t1 - t2 * t2)
    return np.array([phi1, phi2, phi3, phi4, phi5, phi6, phi7], dtype=np.float64)


def log_hu_moments(image: ArrayLike) -> FloatArray:
    """Return signed log10 magnitudes `-sign(phi) * log10(|phi|)` for Hu invariants."""
    phi = hu_moments(image)
    safe = np.where(np.abs(phi) > 1e-30, np.abs(phi), 1.0)
    return np.where(np.abs(phi) > 1e-30, -np.sign(phi) * np.log10(safe), 0.0)


def glcm_matrix(
    image: ArrayLike,
    *,
    distances: Sequence[int] = (1,),
    angles_deg: Sequence[float] = (0.0,),
    levels: int = 16,
    symmetric: bool = True,
    normed: bool = True,
) -> FloatArray:
    """Compute quantized 2D GLCM matching `skimage.feature.graycomatrix`."""
    if levels < 2:
        raise ValueError("levels must be at least 2.")
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}.")

    if np.issubdtype(arr.dtype, np.unsignedinteger) and int(np.max(arr)) < levels:
        q = arr.astype(np.int64)
    else:
        arr_f = np.clip(to_float64(arr), 0.0, 1.0)
        q = np.floor(arr_f * (levels - 1) + 1e-12).astype(np.int64)
        q = np.clip(q, 0, levels - 1)

    h, w = q.shape
    glcm = np.zeros((levels, levels, len(distances), len(angles_deg)), dtype=np.float64)
    for d_idx, dist in enumerate(distances):
        if dist < 1:
            raise ValueError("All GLCM distances must be positive integers.")
        for a_idx, ang in enumerate(angles_deg):
            rad = np.deg2rad(ang)
            # Match skimage (row, col) convention: dr = +round(d * sin), dc = +round(d * cos)
            dr = int(np.round(dist * np.sin(rad)))
            dc = int(np.round(dist * np.cos(rad)))

            r0, r1 = max(0, -dr), min(h, h - dr)
            c0, c1 = max(0, -dc), min(w, w - dc)
            if r1 <= r0 or c1 <= c0:
                continue

            src = q[r0:r1, c0:c1].ravel()
            dst = q[r0 + dr : r1 + dr, c0 + dc : c1 + dc].ravel()
            counts = np.bincount(src * levels + dst, minlength=levels * levels).reshape(
                levels, levels
            )
            mat = counts.astype(np.float64)
            if symmetric:
                mat = mat + mat.T
            if normed and np.sum(mat) > 0.0:
                mat = mat / np.sum(mat)
            glcm[:, :, d_idx, a_idx] = mat
    return glcm


def glcm_features(glcm: ArrayLike) -> dict[str, FloatArray]:
    """Compute contrast, dissimilarity, homogeneity, energy, ASM, and correlation from a GLCM."""
    p = np.asarray(glcm, dtype=np.float64)
    if p.ndim != 4 or p.shape[0] != p.shape[1]:
        raise ValueError(f"Expected (L, L, D, A) GLCM tensor, got shape {p.shape}.")
    levels = p.shape[0]

    sums = np.sum(p, axis=(0, 1), keepdims=True)
    p = np.where(sums > 0.0, p / np.where(sums > 0.0, sums, 1.0), 0.0)

    ii = np.arange(levels, dtype=np.float64)[:, None, None, None]
    jj = np.arange(levels, dtype=np.float64)[None, :, None, None]
    diff = ii - jj

    contrast = np.sum(p * (diff * diff), axis=(0, 1))
    dissimilarity = np.sum(p * np.abs(diff), axis=(0, 1))
    homogeneity = np.sum(p / (1.0 + diff * diff), axis=(0, 1))
    asm = np.sum(p * p, axis=(0, 1))
    energy = np.sqrt(asm)

    mu_i = np.sum(ii * p, axis=(0, 1), keepdims=True)
    mu_j = np.sum(jj * p, axis=(0, 1), keepdims=True)
    di = ii - mu_i
    dj = jj - mu_j
    std_i = np.sqrt(np.sum(p * di * di, axis=(0, 1)))
    std_j = np.sqrt(np.sum(p * dj * dj, axis=(0, 1)))
    cov = np.sum(p * di * dj, axis=(0, 1))
    denom = std_i * std_j
    correlation = np.where(denom > 1e-15, cov / np.where(denom > 1e-15, denom, 1.0), 1.0)

    return {
        "contrast": contrast,
        "dissimilarity": dissimilarity,
        "homogeneity": homogeneity,
        "energy": energy,
        "ASM": asm,
        "correlation": correlation,
    }


# ---------------------------------------------------------------------------
# 11.5 - 11.7 PCA Subspace, Harris-Stephens Corners & DoG Scale-Space Extrema
# ---------------------------------------------------------------------------


def pca_fit_transform(
    samples: ArrayLike,
    *,
    n_components: int | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Fit SVD-based PCA returning `(projected, components_rows, mean_vec, explained_var)`."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D matrix (n_samples >= 2, n_features), got {x.shape}.")
    n_samples, n_features = x.shape
    max_comp = min(n_samples, n_features)
    k = max_comp if n_components is None else n_components
    if not 1 <= k <= max_comp:
        raise ValueError(f"n_components must lie in [1, {max_comp}], got {k}.")

    mean_vec = np.mean(x, axis=0)
    centered = x - mean_vec
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    # Deterministic sign convention matching sklearn.utils.extmath.svd_flip
    max_abs_cols = np.argmax(np.abs(u), axis=0)
    signs = np.sign(u[max_abs_cols, np.arange(u.shape[1])])
    signs[signs == 0.0] = 1.0
    u = u * signs[None, :]
    vt = vt * signs[:, None]

    explained_var = (s[:k] ** 2) / float(n_samples - 1)
    components = vt[:k]
    projected = u[:, :k] * s[:k]
    return projected, components, mean_vec, explained_var


def pca_reconstruct(
    projected: ArrayLike,
    components: ArrayLike,
    mean_vec: ArrayLike,
) -> FloatArray:
    """Reconstruct feature vectors from PCA subspace projections."""
    z = np.asarray(projected, dtype=np.float64)
    comps = np.asarray(components, dtype=np.float64)
    mu = np.asarray(mean_vec, dtype=np.float64)
    return z @ comps + mu


def harris_corners(
    image: ArrayLike,
    *,
    k: float = 0.04,
    sigma: float = 1.5,
    threshold_ratio: float = 0.02,
    min_distance: int = 5,
) -> tuple[FloatArray, NDArray[np.int64]]:
    """Detect Harris-Stephens corners returning `(response_map, sorted_peaks_rc)` (Sec. 11.6)."""
    if k <= 0.0 or k >= 0.25:
        raise ValueError("Harris sensitivity k must lie in (0.0, 0.25).")
    if sigma <= 0:
        raise ValueError("sigma must be positive.")

    arr = _require_2d_float(image)
    ix, iy, _ = sobel_gradients(arr, padding="replicate")
    ksize = max(3, int(2 * np.ceil(3.0 * sigma) + 1) | 1)
    gauss = gaussian_kernel(ksize, sigma)

    mxx = convolve2d_separable(ix * ix, gauss, padding="reflect")
    myy = convolve2d_separable(iy * iy, gauss, padding="reflect")
    mxy = convolve2d_separable(ix * iy, gauss, padding="reflect")

    det = mxx * myy - mxy * mxy
    trace = mxx + myy
    response = det - k * (trace * trace)

    max_r = float(np.max(response))
    if max_r <= 0.0:
        return response, np.empty((0, 2), dtype=np.int64)

    thresh = threshold_ratio * max_r
    cand = np.argwhere(response > thresh)
    if cand.size == 0:
        return response, np.empty((0, 2), dtype=np.int64)

    scores = response[cand[:, 0], cand[:, 1]]
    order = np.argsort(scores)[::-1]
    cand = cand[order]

    selected: list[tuple[int, int]] = []
    min_d2 = min_distance * min_distance
    for r, c in cand.tolist():
        if all((r - sr) ** 2 + (c - sc) ** 2 >= min_d2 for sr, sc in selected):
            selected.append((r, c))

    return response, np.asarray(selected, dtype=np.int64)


def dog_scale_space_keypoints(
    image: ArrayLike,
    *,
    sigmas: Sequence[float] = (1.0, 1.414, 2.0, 2.828, 4.0),
    contrast_thresh: float = 0.02,
) -> NDArray[np.float64]:
    """Extract `(row, col, sigma)` 26-neighbor DoG scale-space extrema (SIFT Sec. 11.7)."""
    if len(sigmas) < 4:
        raise ValueError("Need at least 4 sigma scales to produce 3 DoG levels.")
    arr = _require_2d_float(image)

    blurred: list[FloatArray] = []
    for s in sigmas:
        ksize = max(3, int(2 * np.ceil(3.0 * s) + 1) | 1)
        blurred.append(convolve2d_separable(arr, gaussian_kernel(ksize, s), padding="reflect"))

    h, w = arr.shape
    if h < 3 or w < 3:
        return np.empty((0, 3), dtype=np.float64)

    dogs = np.stack([blurred[i + 1] - blurred[i] for i in range(len(sigmas) - 1)], axis=0)
    center = dogs[1:-1, 1:-1, 1:-1]
    windows = sliding_window_view(dogs, (3, 3, 3))

    cand_mask = np.abs(center) >= contrast_thresh
    d_idx, r_idx, c_idx = np.nonzero(cand_mask)
    if d_idx.size == 0:
        return np.empty((0, 3), dtype=np.float64)

    vals = center[d_idx, r_idx, c_idx]
    patches = windows[d_idx, r_idx, c_idx].reshape(-1, 27)
    is_max = (vals > 0.0) & (np.sum(patches < vals[:, None], axis=1) == 26)
    is_min = (vals < 0.0) & (np.sum(patches > vals[:, None], axis=1) == 26)
    keep = is_max | is_min
    if not np.any(keep):
        return np.empty((0, 3), dtype=np.float64)

    sigmas_arr = np.asarray(sigmas, dtype=np.float64)
    return np.column_stack(
        [
            (r_idx[keep] + 1).astype(np.float64),
            (c_idx[keep] + 1).astype(np.float64),
            sigmas_arr[d_idx[keep] + 1],
        ]
    )
