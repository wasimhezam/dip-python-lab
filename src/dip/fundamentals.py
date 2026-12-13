"""Chapter 2 — Digital Image Fundamentals (sampling, quantization, interpolation, topology)."""

from __future__ import annotations

from collections import deque
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dip.utils import FloatArray, to_float64


def quantize(image: ArrayLike, levels: int, *, data_range: float = 1.0) -> FloatArray:
    """Uniformly quantize a grayscale or multichannel image to `levels` discrete values."""
    if levels < 2:
        raise ValueError("levels must be at least 2.")
    if data_range <= 0:
        raise ValueError("data_range must be positive.")
    arr = to_float64(image) if data_range == 1.0 else np.asarray(image, dtype=np.float64)
    norm = np.clip(arr / data_range, 0.0, 1.0)
    idx = np.round(norm * (levels - 1))
    return (idx / (levels - 1)) * data_range


def downsample(image: ArrayLike, factor: int) -> NDArray[np.float64]:
    """Subsample an image by integer stride `factor` without anti-aliasing prefiltering."""
    if factor < 1:
        raise ValueError("factor must be >= 1.")
    arr = to_float64(image)
    return arr[::factor, ::factor].copy()


def _mapped_coords(src_len: int, dst_len: int) -> FloatArray:
    """Compute pixel-center aligned continuous coordinates matching OpenCV/skimage resize."""
    if dst_len <= 0:
        raise ValueError("Output dimensions must be positive.")
    coords = (np.arange(dst_len, dtype=np.float64) + 0.5) * (src_len / dst_len) - 0.5
    return np.clip(coords, 0.0, src_len - 1.0)


def resize_nearest(image: ArrayLike, output_shape: tuple[int, int]) -> FloatArray:
    """Resize a 2D or 3D image using pixel-center aligned nearest-neighbor interpolation.

    Matches `skimage.transform.resize(..., order=0, mode="edge", anti_aliasing=False)`.
    Note that `cv2.resize(..., interpolation=cv2.INTER_NEAREST)` uses top-left
    `floor(i * src / dst)` indexing instead of half-pixel centering.
    """
    arr = to_float64(image)
    src_h, src_w = arr.shape[:2]
    dst_h, dst_w = output_shape
    r_idx = np.rint(_mapped_coords(src_h, dst_h)).astype(np.intp)
    c_idx = np.rint(_mapped_coords(src_w, dst_w)).astype(np.intp)
    return arr[r_idx[:, None], c_idx[None, :]].copy()


def resize_bilinear(image: ArrayLike, output_shape: tuple[int, int]) -> FloatArray:
    """Resize a 2D or 3D image using vectorized bilinear interpolation."""
    arr = to_float64(image)
    src_h, src_w = arr.shape[:2]
    dst_h, dst_w = output_shape

    r_coords = _mapped_coords(src_h, dst_h)
    c_coords = _mapped_coords(src_w, dst_w)

    r0 = np.floor(r_coords).astype(np.intp)
    c0 = np.floor(c_coords).astype(np.intp)
    r1 = np.minimum(r0 + 1, src_h - 1)
    c1 = np.minimum(c0 + 1, src_w - 1)

    dr = r_coords - r0
    dc = c_coords - c0
    if arr.ndim == 3:
        dr = dr[:, None, None]
        dc = dc[None, :, None]
    else:
        dr = dr[:, None]
        dc = dc[None, :]

    top_left = arr[r0[:, None], c0[None, :]]
    top_right = arr[r0[:, None], c1[None, :]]
    bot_left = arr[r1[:, None], c0[None, :]]
    bot_right = arr[r1[:, None], c1[None, :]]

    top = top_left * (1.0 - dc) + top_right * dc
    bottom = bot_left * (1.0 - dc) + bot_right * dc
    return top * (1.0 - dr) + bottom * dr


def connected_components(
    binary_image: ArrayLike,
    *,
    connectivity: Literal[4, 8] = 4,
) -> tuple[NDArray[np.int32], int]:
    """Label connected foreground components in a 2D binary image via BFS.

    Returns
    -------
    labels:
        2D int32 array with 0 for background and 1..num_labels for components.
    num_labels:
        Number of connected components found.
    """
    mask = np.asarray(binary_image, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D binary image, got shape {mask.shape}.")
    if connectivity == 4:
        offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    elif connectivity == 8:
        offsets = (
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        )
    else:
        raise ValueError("connectivity must be 4 or 8.")

    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    current = 0
    for r in range(h):
        for c in range(w):
            if not mask[r, c] or labels[r, c] != 0:
                continue
            current += 1
            labels[r, c] = current
            queue: deque[tuple[int, int]] = deque([(r, c)])
            while queue:
                cr, cc = queue.popleft()
                for dr, dc in offsets:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and labels[nr, nc] == 0:
                        labels[nr, nc] = current
                        queue.append((nr, nc))
    return labels, current


def distance_map(
    shape: tuple[int, int],
    center: tuple[int, int],
    *,
    metric: Literal["euclidean", "cityblock", "chessboard"] = "euclidean",
) -> FloatArray:
    """Compute D_e (Euclidean), D_4 (city-block), or D_8 (chessboard) distance to `center`."""
    h, w = shape
    if h <= 0 or w <= 0:
        raise ValueError("shape dimensions must be positive.")
    rr, cc = np.indices((h, w), dtype=np.float64)
    dr = np.abs(rr - center[0])
    dc = np.abs(cc - center[1])
    if metric == "euclidean":
        return np.hypot(dr, dc)
    if metric == "cityblock":
        return dr + dc
    if metric == "chessboard":
        return np.maximum(dr, dc)
    raise ValueError(f"Unknown metric: {metric}.")
