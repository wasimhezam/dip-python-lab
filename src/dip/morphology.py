"""Chapter 9: Morphological Image Processing (Gonzalez & Woods, 4e, Sec. 9.1-9.8).

Clean-room implementations of structuring elements (square, cross, disk, diamond),
binary and grayscale lattice morphology (erosion, dilation, opening, closing),
Hit-or-Miss pattern matching, boundary extraction, morphological skeletons,
geodesic dilation/erosion & reconstruction, hole filling, border clearing,
morphological gradient, and white/black top-hat transforms.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

from dip.utils import FloatArray, to_float64

BoolArray = NDArray[np.bool_]
BorderMode = Literal["symmetric", "zero", "replicate"]
ReconMethod = Literal["dilation", "erosion"]


def _require_2d_binary(image: ArrayLike) -> BoolArray:
    """Validate 2D input and cast cleanly to a boolean mask."""
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {arr.shape}.")
    if np.issubdtype(arr.dtype, np.bool_):
        return arr.copy()
    return arr > 0


def _require_2d_float(image: ArrayLike) -> FloatArray:
    """Validate 2D grayscale image and scale unsigned integer inputs to [0, 1]."""
    arr = to_float64(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {arr.shape}.")
    return arr


def _validate_se(se: ArrayLike) -> BoolArray:
    """Validate an odd-sized non-empty 2D boolean structuring element."""
    mask = np.asarray(se, dtype=bool)
    if mask.ndim != 2 or mask.shape[0] % 2 == 0 or mask.shape[1] % 2 == 0:
        raise ValueError(f"Structuring element must be 2D with odd dimensions, got {mask.shape}.")
    if not np.any(mask):
        raise ValueError("Structuring element must contain at least one True entry.")
    return mask


# ---------------------------------------------------------------------------
# 9.1 Structuring Elements
# ---------------------------------------------------------------------------


def square_se(size: int = 3) -> BoolArray:
    """Return an odd-sized `size x size` all-True square structuring element."""
    if size < 1 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer.")
    return np.ones((size, size), dtype=bool)


def cross_se(size: int = 3) -> BoolArray:
    """Return an odd-sized `size x size` 4-connected cross structuring element."""
    if size < 1 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer.")
    se = np.zeros((size, size), dtype=bool)
    mid = size // 2
    se[mid, :] = True
    se[:, mid] = True
    return se


def disk_se(radius: int = 2) -> BoolArray:
    """Return a discrete Euclidean disk structuring element `(dx^2 + dy^2 <= r^2)`."""
    if radius < 0:
        raise ValueError("radius must be non-negative.")
    ax = np.arange(-radius, radius + 1, dtype=np.int64)
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    return (xx * xx + yy * yy) <= (radius * radius)


def diamond_se(radius: int = 1) -> BoolArray:
    """Return a city-block diamond structuring element `(|dx| + |dy| <= r)`."""
    if radius < 0:
        raise ValueError("radius must be non-negative.")
    ax = np.arange(-radius, radius + 1, dtype=np.int64)
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    return (np.abs(xx) + np.abs(yy)) <= radius


# ---------------------------------------------------------------------------
# 9.2 - 9.3 & 9.8 Unified Lattice Erosion / Dilation Core
# ---------------------------------------------------------------------------


def _pad_for_morph(
    arr: FloatArray,
    pad_h: int,
    pad_w: int,
    *,
    border: BorderMode,
    constant_fill: float,
) -> FloatArray:
    pad_width = ((pad_h, pad_h), (pad_w, pad_w))
    if border == "symmetric":
        return np.pad(arr, pad_width, mode="symmetric")
    if border == "replicate":
        return np.pad(arr, pad_width, mode="edge")
    if border == "zero":
        return np.pad(arr, pad_width, mode="constant", constant_values=constant_fill)
    raise ValueError(f"Unsupported border mode: {border}.")


def _flat_morph_op(
    arr: FloatArray,
    se: ArrayLike,
    *,
    op: Literal["erode", "dilate"],
    border: BorderMode = "symmetric",
    zero_fill: float | None = None,
) -> FloatArray:
    """Apply flat structuring-element erosion (inf) or dilation (sup) with B-hat reflection."""
    mask = _validate_se(se)
    kh, kw = mask.shape
    pad_h, pad_w = kh // 2, kw // 2

    if op == "erode":
        fill = 0.0 if zero_fill is None else zero_fill
        padded = _pad_for_morph(arr, pad_h, pad_w, border=border, constant_fill=fill)
        win = sliding_window_view(padded, (kh, kw))
        return np.min(np.where(mask, win, np.inf), axis=(-2, -1))

    # Gonzalez Eq. 9-2 reflects B -> B_hat so opening/closing preserve exact duality
    fill = 0.0 if zero_fill is None else zero_fill
    padded = _pad_for_morph(arr, pad_h, pad_w, border=border, constant_fill=fill)
    win = sliding_window_view(padded, (kh, kw))
    return np.max(np.where(mask[::-1, ::-1], win, -np.inf), axis=(-2, -1))


def binary_erode(
    image: ArrayLike,
    se: ArrayLike | None = None,
    *,
    border: BorderMode = "symmetric",
) -> BoolArray:
    """Binary erosion `A (-) B` (Gonzalez Eq. 9-1)."""
    mask = square_se(3) if se is None else se
    arr = _require_2d_binary(image).astype(np.float64)
    return _flat_morph_op(arr, mask, op="erode", border=border, zero_fill=0.0) > 0.5


def binary_dilate(
    image: ArrayLike,
    se: ArrayLike | None = None,
    *,
    border: BorderMode = "symmetric",
) -> BoolArray:
    """Binary dilation `A (+) B` using reflected structuring element `B_hat` (Eq. 9-2)."""
    mask = square_se(3) if se is None else se
    arr = _require_2d_binary(image).astype(np.float64)
    return _flat_morph_op(arr, mask, op="dilate", border=border, zero_fill=0.0) > 0.5


def binary_open(
    image: ArrayLike,
    se: ArrayLike | None = None,
    *,
    border: BorderMode = "symmetric",
) -> BoolArray:
    """Binary opening `A o B = (A (-) B) (+) B` (Gonzalez Eq. 9-7)."""
    mask = square_se(3) if se is None else se
    return binary_dilate(binary_erode(image, mask, border=border), mask, border=border)


def binary_close(
    image: ArrayLike,
    se: ArrayLike | None = None,
    *,
    border: BorderMode = "symmetric",
) -> BoolArray:
    """Binary closing `A . B = (A (+) B) (-) B` (Gonzalez Eq. 9-8)."""
    mask = square_se(3) if se is None else se
    return binary_erode(binary_dilate(image, mask, border=border), mask, border=border)


def grayscale_erode(
    image: ArrayLike,
    se: ArrayLike | None = None,
    *,
    border: BorderMode = "symmetric",
) -> FloatArray:
    """Flat structuring-element grayscale erosion `min_{(s,t) in B} f(x+s, y+t)`."""
    mask = square_se(3) if se is None else se
    arr = _require_2d_float(image)
    return _flat_morph_op(arr, mask, op="erode", border=border, zero_fill=0.0)


def grayscale_dilate(
    image: ArrayLike,
    se: ArrayLike | None = None,
    *,
    border: BorderMode = "symmetric",
) -> FloatArray:
    """Flat structuring-element grayscale dilation `max_{(s,t) in B_hat} f(x-s, y-t)`."""
    mask = square_se(3) if se is None else se
    arr = _require_2d_float(image)
    return _flat_morph_op(arr, mask, op="dilate", border=border, zero_fill=0.0)


def grayscale_open(
    image: ArrayLike,
    se: ArrayLike | None = None,
    *,
    border: BorderMode = "symmetric",
) -> FloatArray:
    """Grayscale morphological opening smoothing bright details smaller than `se`."""
    mask = square_se(3) if se is None else se
    return grayscale_dilate(grayscale_erode(image, mask, border=border), mask, border=border)


def grayscale_close(
    image: ArrayLike,
    se: ArrayLike | None = None,
    *,
    border: BorderMode = "symmetric",
) -> FloatArray:
    """Grayscale morphological closing filling dark valleys smaller than `se`."""
    mask = square_se(3) if se is None else se
    return grayscale_erode(grayscale_dilate(image, mask, border=border), mask, border=border)


def morphological_gradient(
    image: ArrayLike,
    se: ArrayLike | None = None,
    *,
    border: BorderMode = "symmetric",
) -> FloatArray:
    """Compute Beucher morphological gradient `(f (+) b) - (f (-) b)` (Eq. 9-36)."""
    mask = square_se(3) if se is None else se
    arr = _require_2d_float(image)
    return grayscale_dilate(arr, mask, border=border) - grayscale_erode(arr, mask, border=border)


def white_top_hat(
    image: ArrayLike,
    se: ArrayLike | None = None,
    *,
    border: BorderMode = "symmetric",
) -> FloatArray:
    """Compute white top-hat transform `f - (f o b)` to isolate bright objects (Eq. 9-37)."""
    mask = square_se(3) if se is None else se
    arr = _require_2d_float(image)
    return arr - grayscale_open(arr, mask, border=border)


def black_top_hat(
    image: ArrayLike,
    se: ArrayLike | None = None,
    *,
    border: BorderMode = "symmetric",
) -> FloatArray:
    """Compute black top-hat (bottom-hat) `(f . b) - f` to isolate dark troughs (Eq. 9-38)."""
    mask = square_se(3) if se is None else se
    arr = _require_2d_float(image)
    return grayscale_close(arr, mask, border=border) - arr


top_hat = white_top_hat
bottom_hat = black_top_hat


# ---------------------------------------------------------------------------
# 9.4 - 9.6 Hit-or-Miss, Boundary, Skeleton, & Geodesic Reconstruction
# ---------------------------------------------------------------------------


def hit_or_miss(
    image: ArrayLike,
    b1: ArrayLike,
    b2: ArrayLike | None = None,
    *,
    border: BorderMode = "zero",
) -> BoolArray:
    """Compute binary Hit-or-Miss transform `(A (-) B1) & (A^c (-) B2)` (Eq. 9-9).

    If `b2` is None, `b1` is interpreted as a ternary template where `1` marks
    required foreground, `0` marks required background, and negative values (e.g. `-1`)
    are don't-care entries.
    """
    arr = _require_2d_binary(image)
    if b2 is None:
        tmpl = np.asarray(b1)
        if tmpl.ndim != 2:
            raise ValueError(f"Expected 2D template, got shape {tmpl.shape}.")
        fg_se = tmpl == 1
        bg_se = tmpl == 0
    else:
        fg_se = np.asarray(b1, dtype=bool)
        bg_se = np.asarray(b2, dtype=bool)
        if fg_se.shape != bg_se.shape:
            raise ValueError(f"B1 and B2 shapes must match: {fg_se.shape} vs {bg_se.shape}.")

    hit_fg = binary_erode(arr, fg_se, border=border) if np.any(fg_se) else np.ones_like(arr)
    if not np.any(bg_se):
        return hit_fg

    # Outside finite border under zero-padding belongs to background (complement == True)
    bg_arr = (~arr).astype(np.float64)
    hit_bg = _flat_morph_op(bg_arr, bg_se, op="erode", border=border, zero_fill=1.0) > 0.5
    return hit_fg & hit_bg


def extract_boundary(
    image: ArrayLike,
    se: ArrayLike | None = None,
    *,
    border: BorderMode = "zero",
) -> BoolArray:
    """Extract binary inner boundary `beta(A) = A - (A (-) B)` (Gonzalez Eq. 9-10)."""
    mask = square_se(3) if se is None else se
    arr = _require_2d_binary(image)
    return arr & ~binary_erode(arr, mask, border=border)


def morphological_skeleton(
    image: ArrayLike,
    se: ArrayLike | None = None,
    *,
    max_iter: int = 1000,
) -> tuple[BoolArray, list[BoolArray]]:
    """Compute Lantuejoul morphological skeleton `S(A)` and reconstructible subsets (Eq. 9-19)."""
    mask = square_se(3) if se is None else se
    arr = _require_2d_binary(image)
    skel = np.zeros_like(arr, dtype=bool)
    subsets: list[BoolArray] = []
    cur = arr.copy()

    for _ in range(max_iter):
        if not np.any(cur):
            break
        opened = binary_open(cur, mask, border="zero")
        s_k = cur & ~opened
        subsets.append(s_k)
        skel |= s_k
        cur = binary_erode(cur, mask, border="zero")
    return skel, subsets


def reconstruct_from_skeleton(
    subsets: list[BoolArray],
    se: ArrayLike | None = None,
) -> BoolArray:
    """Exact morphological reconstruction `A = union_k (S_k(A) (+) k*B)` (Eq. 9-20)."""
    if not subsets:
        raise ValueError("subsets list cannot be empty.")
    mask = square_se(3) if se is None else se
    out = np.zeros_like(subsets[0], dtype=bool)
    for k, s_k in enumerate(subsets):
        cur = s_k.copy()
        for _ in range(k):
            cur = binary_dilate(cur, mask, border="zero")
        out |= cur
    return out


def geodesic_dilate(
    marker: ArrayLike,
    mask: ArrayLike,
    *,
    se: ArrayLike | None = None,
) -> np.ndarray:
    """Perform one step of geodesic dilation `min(marker (+) B, mask)` (Eq. 9-23)."""
    strel = square_se(3) if se is None else se
    mk_raw = np.asarray(marker)
    ms_raw = np.asarray(mask)
    if mk_raw.shape != ms_raw.shape or mk_raw.ndim != 2:
        raise ValueError(
            f"marker and mask must share a 2D shape, got {mk_raw.shape} vs {ms_raw.shape}."
        )

    if np.issubdtype(ms_raw.dtype, np.bool_):
        mk = _require_2d_binary(mk_raw)
        ms = _require_2d_binary(ms_raw)
        return binary_dilate(mk, strel, border="zero") & ms

    mk_f = _require_2d_float(mk_raw)
    ms_f = _require_2d_float(ms_raw)
    dil = _flat_morph_op(mk_f, strel, op="dilate", border="zero", zero_fill=-np.inf)
    return np.minimum(dil, ms_f)


def geodesic_erode(
    marker: ArrayLike,
    mask: ArrayLike,
    *,
    se: ArrayLike | None = None,
) -> np.ndarray:
    """Perform one step of geodesic erosion `max(marker (-) B, mask)` (Eq. 9-24)."""
    strel = square_se(3) if se is None else se
    mk_raw = np.asarray(marker)
    ms_raw = np.asarray(mask)
    if mk_raw.shape != ms_raw.shape or mk_raw.ndim != 2:
        raise ValueError(
            f"marker and mask must share a 2D shape, got {mk_raw.shape} vs {ms_raw.shape}."
        )

    if np.issubdtype(ms_raw.dtype, np.bool_):
        mk = _require_2d_binary(mk_raw)
        ms = _require_2d_binary(ms_raw)
        return binary_erode(mk, strel, border="replicate") | ms

    mk_f = _require_2d_float(mk_raw)
    ms_f = _require_2d_float(ms_raw)
    er = _flat_morph_op(mk_f, strel, op="erode", border="zero", zero_fill=np.inf)
    return np.maximum(er, ms_f)


def morphological_reconstruction(
    marker: ArrayLike,
    mask: ArrayLike,
    *,
    method: ReconMethod = "dilation",
    se: ArrayLike | None = None,
    max_iter: int = 10_000,
) -> np.ndarray:
    """Geodesic reconstruction by iterated dilation or erosion until idempotence (Sec. 9.6)."""
    if method not in ("dilation", "erosion"):
        raise ValueError(f"method must be 'dilation' or 'erosion', got {method}.")
    strel = _validate_se(square_se(3) if se is None else se)
    eff_se = strel[::-1, ::-1] if method == "dilation" else strel

    mk_raw = np.asarray(marker)
    ms_raw = np.asarray(mask)
    is_bool = np.issubdtype(ms_raw.dtype, np.bool_)
    if mk_raw.shape != ms_raw.shape or mk_raw.ndim != 2:
        raise ValueError("marker and mask must have identical 2D shape.")

    ms_f = ms_raw.astype(np.float64) if is_bool else _require_2d_float(ms_raw)
    mk_f = mk_raw.astype(np.float64) if is_bool else _require_2d_float(mk_raw)
    cur = np.minimum(mk_f, ms_f) if method == "dilation" else np.maximum(mk_f, ms_f)

    kh, kw = eff_se.shape
    ph, pw = kh // 2, kw // 2
    offsets = [(dr - ph, dc - pw) for dr, dc in np.argwhere(eff_se) if not (dr == ph and dc == pw)]
    h, w = cur.shape
    pad = np.empty((h + 2 * ph, w + 2 * pw), dtype=np.float64)
    sentinel = -np.inf if method == "dilation" else np.inf

    for _ in range(max_iter):
        pad.fill(sentinel)
        pad[ph : ph + h, pw : pw + w] = cur
        nxt = cur.copy()
        if method == "dilation":
            for dr, dc in offsets:
                nxt = np.maximum(nxt, pad[ph + dr : ph + h + dr, pw + dc : pw + w + dc])
            nxt = np.minimum(nxt, ms_f)
        else:
            for dr, dc in offsets:
                nxt = np.minimum(nxt, pad[ph + dr : ph + h + dr, pw + dc : pw + w + dc])
            nxt = np.maximum(nxt, ms_f)

        if np.array_equal(nxt, cur):
            break
        cur = nxt

    return (cur > 0.5) if is_bool else cur


def _border_seed(mask: BoolArray) -> BoolArray:
    seed = np.zeros_like(mask, dtype=bool)
    seed[0, :] = mask[0, :]
    seed[-1, :] = mask[-1, :]
    seed[:, 0] = mask[:, 0]
    seed[:, -1] = mask[:, -1]
    return seed


def fill_holes(image: ArrayLike, *, se: ArrayLike | None = None) -> BoolArray:
    """Fill all enclosed background holes inside binary foreground via reconstruction (Eq. 9-25)."""
    arr = _require_2d_binary(image)
    comp = ~arr
    marker = _border_seed(comp)
    bg_connected = morphological_reconstruction(
        marker,
        comp,
        method="dilation",
        se=cross_se(3) if se is None else se,
    )
    return ~np.asarray(bg_connected, dtype=bool)


def clear_border(image: ArrayLike, *, se: ArrayLike | None = None) -> BoolArray:
    """Remove foreground components touching the image border via reconstruction (Sec. 9.6.3)."""
    arr = _require_2d_binary(image)
    marker = _border_seed(arr)
    border_objs = morphological_reconstruction(
        marker,
        arr,
        method="dilation",
        se=square_se(3) if se is None else se,
    )
    return arr & ~np.asarray(border_objs, dtype=bool)
