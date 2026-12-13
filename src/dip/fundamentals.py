"""Chapter 2 — Digital Image Fundamentals (sampling, quantization, interpolation, topology)."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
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


def _sample_bilinear(
    arr: FloatArray,
    r_coords: FloatArray,
    c_coords: FloatArray,
    *,
    fill_value: float | None = None,
) -> FloatArray:
    """Sample a 2D or 3D float64 array at arbitrary `(r_coords, c_coords)` grids."""
    src_h, src_w = arr.shape[:2]
    r_clipped = np.clip(r_coords, 0.0, src_h - 1.0)
    c_clipped = np.clip(c_coords, 0.0, src_w - 1.0)

    r0 = np.floor(r_clipped).astype(np.intp)
    c0 = np.floor(c_clipped).astype(np.intp)
    r1 = np.minimum(r0 + 1, src_h - 1)
    c1 = np.minimum(c0 + 1, src_w - 1)

    dr = r_clipped - r0
    dc = c_clipped - c0
    if arr.ndim == 3:
        dr = dr[..., None]
        dc = dc[..., None]

    top_left = arr[r0, c0]
    top_right = arr[r0, c1]
    bot_left = arr[r1, c0]
    bot_right = arr[r1, c1]

    top = top_left * (1.0 - dc) + top_right * dc
    bottom = bot_left * (1.0 - dc) + bot_right * dc
    out = top * (1.0 - dr) + bottom * dr

    if fill_value is not None:
        valid = (
            (r_coords >= 0.0)
            & (r_coords <= src_h - 1.0)
            & (c_coords >= 0.0)
            & (c_coords <= src_w - 1.0)
        )
        out = np.where(valid[..., None] if arr.ndim == 3 else valid, out, fill_value)
    return out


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
    r_coords = _mapped_coords(src_h, dst_h)[:, None]
    c_coords = _mapped_coords(src_w, dst_w)[None, :]
    return _sample_bilinear(arr, r_coords, c_coords)


def _keys_cubic_weights(offsets: FloatArray, *, a: float = -0.5) -> FloatArray:
    """Evaluate Keys bicubic convolution kernel at distances `offsets`."""
    d = np.abs(offsets)
    w = np.zeros_like(d, dtype=np.float64)
    inner = d <= 1.0
    outer = (d > 1.0) & (d < 2.0)
    d_in = d[inner]
    d_out = d[outer]
    w[inner] = (a + 2.0) * d_in**3 - (a + 3.0) * d_in**2 + 1.0
    w[outer] = a * d_out**3 - 5.0 * a * d_out**2 + 8.0 * a * d_out - 4.0 * a
    return w


def _resample_axis_cubic(arr: FloatArray, coords: FloatArray, *, axis: int, a: float) -> FloatArray:
    """Apply 1D Keys bicubic interpolation along `axis` (0 or 1) with edge clamping."""
    src_len = arr.shape[axis]
    base = np.floor(coords).astype(np.intp)
    t = coords - base
    offsets = np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float64)[None, :] - t[:, None]
    weights = _keys_cubic_weights(offsets, a=a)
    weights /= weights.sum(axis=1, keepdims=True)
    indices = np.clip(
        base[:, None] + np.array([-1, 0, 1, 2], dtype=np.intp)[None, :], 0, src_len - 1
    )

    if axis == 0:
        gathered = arr[indices]  # (dst_h, 4, W[, C])
        w_view = weights[:, :, None] if arr.ndim == 2 else weights[:, :, None, None]
        return np.sum(gathered * w_view, axis=1)

    gathered = arr[:, indices]  # (H, dst_w, 4[, C])
    w_view = weights[None, :, :] if arr.ndim == 2 else weights[None, :, :, None]
    return np.sum(gathered * w_view, axis=2)


def resize_bicubic(
    image: ArrayLike,
    output_shape: tuple[int, int],
    *,
    a: float = -0.5,
    clip: bool = False,
) -> FloatArray:
    """Resize a 2D or 3D image using separable Keys bicubic interpolation.

    Parameters
    ----------
    a:
        Keys cubic parameter (`-0.5` for Catmull-Rom cubic, `-0.75` for OpenCV-like).
    clip:
        If True, clamp cubic ringing overshoot/undershoot to [0.0, 1.0].
    """
    arr = to_float64(image)
    src_h, src_w = arr.shape[:2]
    dst_h, dst_w = output_shape
    r_coords = _mapped_coords(src_h, dst_h)
    c_coords = _mapped_coords(src_w, dst_w)

    intermediate = _resample_axis_cubic(arr, r_coords, axis=0, a=a)
    out = _resample_axis_cubic(intermediate, c_coords, axis=1, a=a)
    return np.clip(out, 0.0, 1.0) if clip else out


def rotation_matrix(angle_deg: float, *, center: tuple[float, float] = (0.0, 0.0)) -> FloatArray:
    """Build a 3x3 homogeneous rotation matrix in `(row, col)` image coordinates."""
    theta = np.deg2rad(angle_deg)
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))
    cr, cc = center
    t_to_origin = np.array([[1.0, 0.0, -cr], [0.0, 1.0, -cc], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = np.array([[cos_t, -sin_t, 0.0], [sin_t, cos_t, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t_back = np.array([[1.0, 0.0, cr], [0.0, 1.0, cc], [0.0, 0.0, 1.0]], dtype=np.float64)
    return t_back @ rot @ t_to_origin


def affine_transform(
    image: ArrayLike,
    matrix: ArrayLike,
    *,
    output_shape: tuple[int, int] | None = None,
    fill_value: float = 0.0,
) -> FloatArray:
    """Apply a 3x3 homogeneous affine transform in `(row, col)` coordinates via inverse mapping.

    Maps each output pixel `(r', c', 1)` backward via `inv(matrix)` and samples
    the source image with bilinear interpolation, avoiding forward-mapping holes.
    """
    arr = to_float64(image)
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape != (3, 3):
        raise ValueError(f"Expected 3x3 homogeneous matrix, got shape {mat.shape}.")
    try:
        inv_mat = np.linalg.inv(mat)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Affine transformation matrix must be invertible.") from exc

    out_h, out_w = arr.shape[:2] if output_shape is None else output_shape
    if out_h <= 0 or out_w <= 0:
        raise ValueError("output_shape dimensions must be positive.")

    rr, cc = np.meshgrid(
        np.arange(out_h, dtype=np.float64),
        np.arange(out_w, dtype=np.float64),
        indexing="ij",
    )
    src_r = inv_mat[0, 0] * rr + inv_mat[0, 1] * cc + inv_mat[0, 2]
    src_c = inv_mat[1, 0] * rr + inv_mat[1, 1] * cc + inv_mat[1, 2]
    return _sample_bilinear(arr, src_r, src_c, fill_value=fill_value)


def average_images(images: Iterable[ArrayLike] | ArrayLike) -> FloatArray:
    """Compute the pixel-wise arithmetic mean across multiple image frames (Gonzalez Eq. 2-25)."""
    frames = [to_float64(frame) for frame in images]
    if not frames:
        raise ValueError("images must contain at least one frame.")

    base_shape = frames[0].shape
    acc = np.zeros(base_shape, dtype=np.float64)
    for frame in frames:
        if frame.shape != base_shape:
            raise ValueError(f"All frames must share shape {base_shape}, got {frame.shape}.")
        acc += frame
    return acc / float(len(frames))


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
