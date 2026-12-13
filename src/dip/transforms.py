"""Chapter 7: Wavelet and Other Image Transforms (Gonzalez & Woods, 4e; Jain Ch. 5).

Clean-room implementations of separable orthogonal/unitary transform matrices
(DCT, DST, DFT, Walsh-Hadamard, Haar, Slant), data-driven Karhunen-Loeve
(KLT / PCA) block transforms, zonal energy compaction benchmarks, and multi-level
2-D Haar fast wavelet filter banks (FWT / DWT).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dip.utils import FloatArray, to_float64

ComplexArray = NDArray[np.complex128]
HaarDetailTuple = tuple[FloatArray, FloatArray, FloatArray]
DWT2Result = tuple[FloatArray, HaarDetailTuple]


def _require_2d_float(image: ArrayLike) -> FloatArray:
    """Validate 2D grayscale image and normalize unsigned integer types to [0, 1]."""
    arr = to_float64(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}.")
    return arr


def _require_power_of_two(n: int, *, name: str = "n") -> int:
    """Ensure integer dimension `n` is a positive power of two."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"{name} must be a positive power of two, got {n}.")
    return n


# ---------------------------------------------------------------------------
# 7.1 - 7.9 Classical Orthogonal / Unitary 1D Matrices & 2D Separable Ops
# ---------------------------------------------------------------------------


def dct_matrix(n: int) -> FloatArray:
    """Construct the N x N orthonormal DCT-II matrix (Gonzalez Eq. 7-35)."""
    if n < 1:
        raise ValueError("Matrix size n must be positive.")
    u = np.arange(n, dtype=np.float64)[:, None]
    x = np.arange(n, dtype=np.float64)[None, :]
    alpha = np.where(u == 0, np.sqrt(1.0 / n), np.sqrt(2.0 / n))
    return alpha * np.cos(((2.0 * x + 1.0) * u * np.pi) / (2.0 * n))


def dst_matrix(n: int) -> FloatArray:
    """Construct the N x N symmetric orthonormal DST-I matrix."""
    if n < 1:
        raise ValueError("Matrix size n must be positive.")
    k = np.arange(1, n + 1, dtype=np.float64)
    return np.sqrt(2.0 / (n + 1.0)) * np.sin((np.pi * k[:, None] * k[None, :]) / (n + 1.0))


def dft_matrix(n: int) -> ComplexArray:
    """Construct the N x N unitary DFT matrix `F[u, x] = exp(-j*2*pi*u*x/N) / sqrt(N)`."""
    if n < 1:
        raise ValueError("Matrix size n must be positive.")
    u = np.arange(n, dtype=np.float64)[:, None]
    x = np.arange(n, dtype=np.float64)[None, :]
    return np.exp(-2j * np.pi * u * x / n) / np.sqrt(n)


def hadamard_matrix(n: int, *, sequency_ordered: bool = True) -> FloatArray:
    """Construct an N x N orthonormal Walsh-Hadamard matrix for power-of-two `n`."""
    _require_power_of_two(n, name="n")
    h = np.array([[1.0]], dtype=np.float64)
    scale = np.sqrt(0.5)
    size = 1
    while size < n:
        h = scale * np.block([[h, h], [h, -h]])
        size *= 2
    if sequency_ordered and n > 1:
        # Sort rows ascending by number of zero-crossings (Walsh sequency order 0..N-1).
        signs = h >= 0.0
        zero_crossings = np.sum(signs[:, 1:] != signs[:, :-1], axis=1)
        h = h[np.argsort(zero_crossings, kind="stable")]
    return h


def haar_matrix(n: int) -> FloatArray:
    """Construct an N x N orthonormal Haar basis matrix for power-of-two `n` (Sec. 7.9)."""
    _require_power_of_two(n, name="n")
    mat = np.zeros((n, n), dtype=np.float64)
    inv_sqrt_n = 1.0 / np.sqrt(n)
    mat[0, :] = inv_sqrt_n

    levels = int(np.log2(n))
    for p in range(levels):
        group_len = n >> p
        half = group_len >> 1
        amp = (2.0 ** (p / 2.0)) * inv_sqrt_n
        num_shifts = 1 << p
        for q in range(num_shifts):
            row = num_shifts + q
            start = q * group_len
            mat[row, start : start + half] = amp
            mat[row, start + half : start + group_len] = -amp
    return mat


def slant_matrix(n: int) -> FloatArray:
    """Construct an N x N orthonormal Pratt-Welch Slant matrix for power-of-two `n`."""
    _require_power_of_two(n, name="n")
    s = np.array([[1.0]], dtype=np.float64)
    if n == 1:
        return s
    s = np.sqrt(0.5) * np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64)
    m = 2
    while m < n:
        half = m
        m *= 2
        a_n = np.sqrt((3.0 * half * half) / (4.0 * half * half - 1.0))
        b_n = np.sqrt((half * half - 1.0) / (4.0 * half * half - 1.0))

        q = np.zeros((m, m), dtype=np.float64)
        q[:2, :2] = [[1.0, 0.0], [a_n, b_n]]
        q[:2, half : half + 2] = [[1.0, 0.0], [-a_n, b_n]]
        q[half : half + 2, :2] = [[0.0, 1.0], [-b_n, a_n]]
        q[half : half + 2, half : half + 2] = [[0.0, -1.0], [b_n, a_n]]
        for k in range(2, half):
            q[k, k] = 1.0
            q[k, half + k] = 1.0
            q[half + k, k] = 1.0
            q[half + k, half + k] = -1.0

        zeros = np.zeros((half, half), dtype=np.float64)
        blk = np.block([[s, zeros], [zeros, s]])
        s = np.sqrt(0.5) * (q @ blk)
    return s


def apply_separable_transform(
    image: ArrayLike,
    row_mat: ArrayLike,
    col_mat: ArrayLike | None = None,
) -> np.ndarray:
    """Apply separable 2D forward unitary transform `T = A @ F @ B^T` (Sec. 7.1)."""
    arr = _require_2d_float(image)
    a = np.asarray(row_mat)
    b = a if col_mat is None else np.asarray(col_mat)
    if a.shape != (arr.shape[0], arr.shape[0]) or b.shape != (arr.shape[1], arr.shape[1]):
        raise ValueError(
            f"Incompatible transform matrices {a.shape}, {b.shape} for image {arr.shape}."
        )
    return a @ arr @ b.T


def inverse_separable_transform(
    coeffs: ArrayLike,
    row_mat: ArrayLike,
    col_mat: ArrayLike | None = None,
) -> np.ndarray:
    """Invert `T = A @ F @ B^T` using unitary adjoints `F = A^H @ T @ conj(B)`."""
    t_arr = np.asarray(coeffs)
    if t_arr.ndim != 2:
        raise ValueError(f"Expected 2D coefficient array, got shape {t_arr.shape}.")
    a = np.asarray(row_mat)
    b = a if col_mat is None else np.asarray(col_mat)
    if a.shape != (t_arr.shape[0], t_arr.shape[0]) or b.shape != (t_arr.shape[1], t_arr.shape[1]):
        raise ValueError(
            f"Incompatible transform matrices {a.shape}, {b.shape} for coeffs {t_arr.shape}."
        )
    rec = a.conj().T @ t_arr @ b.conj()
    return np.real(rec) if np.all(np.isrealobj(a) and np.isrealobj(b)) else rec


def dct2_matrix(image: ArrayLike) -> FloatArray:
    """Compute separable 2-D orthonormal DCT-II via explicit transform matrices."""
    arr = _require_2d_float(image)
    c_row = dct_matrix(arr.shape[0])
    c_col = c_row if arr.shape[0] == arr.shape[1] else dct_matrix(arr.shape[1])
    return np.asarray(apply_separable_transform(arr, c_row, c_col), dtype=np.float64)


def idct2_matrix(coeffs: ArrayLike) -> FloatArray:
    """Compute inverse 2-D orthonormal DCT-II matching `dct2_matrix`."""
    c_arr = np.asarray(coeffs, dtype=np.float64)
    if c_arr.ndim != 2:
        raise ValueError(f"Expected 2D DCT array, got shape {c_arr.shape}.")
    c_row = dct_matrix(c_arr.shape[0])
    c_col = c_row if c_arr.shape[0] == c_arr.shape[1] else dct_matrix(c_arr.shape[1])
    return np.asarray(
        np.real(inverse_separable_transform(c_arr, c_row, c_col)),
        dtype=np.float64,
    )


def basis_images(row_mat: ArrayLike, col_mat: ArrayLike | None = None) -> np.ndarray:
    """Generate `(M, N, M, N)` outer-product 2-D basis images `Phi[u, v]` (Sec. 7.1)."""
    a = np.asarray(row_mat)
    b = a if col_mat is None else np.asarray(col_mat)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != a.shape[1] or b.shape[0] != b.shape[1]:
        raise ValueError("Transform matrices must be square 2D arrays.")
    return np.einsum("ux,vy->uvxy", a.conj(), b.conj())


# ---------------------------------------------------------------------------
# Blockwise Transforms & Karhunen-Loeve Transform (KLT / Jain Ch. 5)
# ---------------------------------------------------------------------------


def extract_blocks(image: ArrayLike, block_size: int = 8) -> FloatArray:
    """Partition a 2D image into flattened non-overlapping `(N_blocks, B*B)` patches."""
    arr = _require_2d_float(image)
    h, w = arr.shape
    if block_size < 1 or h % block_size != 0 or w % block_size != 0:
        raise ValueError(f"Image shape {arr.shape} must be divisible by block_size={block_size}.")
    return (
        arr.reshape(h // block_size, block_size, w // block_size, block_size)
        .transpose(0, 2, 1, 3)
        .reshape(-1, block_size * block_size)
    )


def assemble_blocks(
    blocks: ArrayLike,
    image_shape: tuple[int, int],
    block_size: int = 8,
) -> FloatArray:
    """Reassemble flattened `(N_blocks, B*B)` patches back into a 2D image."""
    b_arr = np.asarray(blocks)
    h, w = image_shape
    if h % block_size != 0 or w % block_size != 0:
        raise ValueError(
            f"Target shape {image_shape} must be divisible by block_size={block_size}."
        )
    expected = ((h // block_size) * (w // block_size), block_size * block_size)
    if b_arr.shape != expected:
        raise ValueError(f"Expected blocks of shape {expected}, got {b_arr.shape}.")
    return (
        np.real(b_arr)
        .reshape(h // block_size, w // block_size, block_size, block_size)
        .transpose(0, 2, 1, 3)
        .reshape(h, w)
    )


def _patch_blocks_4d(
    arr: np.ndarray, mat_1d: ArrayLike, block_size: int
) -> tuple[np.ndarray, np.ndarray, int, int]:
    m = np.asarray(mat_1d)
    if m.shape != (block_size, block_size):
        raise ValueError(f"Expected {(block_size, block_size)} matrix, got {m.shape}.")
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}.")
    h, w = arr.shape
    if h % block_size != 0 or w % block_size != 0:
        raise ValueError(f"Array shape {arr.shape} not divisible by block_size={block_size}.")
    patched = arr.reshape(h // block_size, block_size, w // block_size, block_size).transpose(
        0, 2, 1, 3
    )
    return patched, m, h, w


def block_transform(
    image: ArrayLike,
    mat_1d: ArrayLike,
    *,
    block_size: int = 8,
) -> np.ndarray:
    """Apply a 1D orthogonal matrix `(B, B)` separably to every `B x B` block."""
    arr = _require_2d_float(image)
    patched, m, h, w = _patch_blocks_4d(arr, mat_1d, block_size)
    transformed = np.einsum("ux,abxy,vy->abuv", m, patched, m)
    return transformed.transpose(0, 2, 1, 3).reshape(h, w)


def inverse_block_transform(
    coeffs: ArrayLike,
    mat_1d: ArrayLike,
    *,
    block_size: int = 8,
) -> FloatArray:
    """Invert `block_transform` using adjoint `M^H @ C @ conj(M)` per `B x B` block."""
    c_arr = np.asarray(coeffs)
    patched, m, h, w = _patch_blocks_4d(c_arr, mat_1d, block_size)
    rec = np.einsum("ux,abuv,vy->abxy", m.conj(), patched, m.conj())
    return np.asarray(np.real(rec.transpose(0, 2, 1, 3).reshape(h, w)), dtype=np.float64)


def klt_fit(
    image: ArrayLike,
    *,
    block_size: int = 8,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Fit orthonormal KLT / PCA basis `(rows sorted by descending variance)` on blocks."""
    blocks = extract_blocks(image, block_size=block_size)
    mean_vec = np.mean(blocks, axis=0)
    centered = blocks - mean_vec
    cov = np.cov(centered, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    basis_rows = evecs[:, order].T.copy()
    return basis_rows, mean_vec, evals[order]


def klt_blocks(
    image: ArrayLike,
    *,
    block_size: int = 8,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Encode non-overlapping `B x B` image patches via the data-driven KLT (Jain Ch. 5)."""
    blocks = extract_blocks(image, block_size=block_size)
    basis_rows, mean_vec, evals = klt_fit(image, block_size=block_size)
    coeffs = (blocks - mean_vec) @ basis_rows.T
    return coeffs, basis_rows, mean_vec, evals


def iklt_blocks(
    coeffs: ArrayLike,
    basis_matrix: ArrayLike,
    mean_vector: ArrayLike,
    image_shape: tuple[int, int],
    *,
    block_size: int = 8,
) -> FloatArray:
    """Reconstruct an image from KLT block coefficients and eigenvectors."""
    c_arr = np.asarray(coeffs, dtype=np.float64)
    u = np.asarray(basis_matrix, dtype=np.float64)
    mu = np.asarray(mean_vector, dtype=np.float64)
    blocks = c_arr @ u + mu
    return assemble_blocks(blocks, image_shape, block_size=block_size)


def zonal_compact(
    image: ArrayLike,
    keep_fraction: float,
    *,
    basis_1d: ArrayLike | None = None,
    use_klt: bool = False,
    block_size: int = 8,
) -> FloatArray:
    """Reconstruct `B x B` blocks keeping only top `keep_fraction` energy modes (zonal mask)."""
    if not 0.0 < keep_fraction <= 1.0:
        raise ValueError("keep_fraction must lie in (0.0, 1.0].")
    arr = _require_2d_float(image)
    k_keep = max(1, int(round(keep_fraction * block_size * block_size)))

    if use_klt:
        coeffs, basis, mean_vec, evals = klt_blocks(arr, block_size=block_size)
        order = np.argsort(evals)[::-1][:k_keep]
        trunc = np.zeros_like(coeffs)
        trunc[:, order] = coeffs[:, order]
        return iklt_blocks(trunc, basis, mean_vec, arr.shape, block_size=block_size)

    if basis_1d is None:
        raise ValueError("Provide either `basis_1d` or set `use_klt=True`.")
    m = np.asarray(basis_1d)
    if m.shape != (block_size, block_size):
        raise ValueError(f"Expected {(block_size, block_size)} basis, got {m.shape}.")
    blocks = extract_blocks(arr, block_size=block_size)
    t_2d = np.kron(m, m)
    coeffs = blocks @ t_2d.T
    mode_energy = np.mean(np.abs(coeffs) ** 2, axis=0)
    order = np.argsort(mode_energy)[::-1][:k_keep]
    trunc = np.zeros_like(coeffs)
    trunc[:, order] = coeffs[:, order]
    rec_blocks = trunc @ t_2d.conj()
    return assemble_blocks(rec_blocks, arr.shape, block_size=block_size)


# ---------------------------------------------------------------------------
# 7.10 Fast 2-D Haar Wavelet Transform (Filter-Bank Implementation)
# ---------------------------------------------------------------------------


def _haar_1d_analysis_rows(arr: FloatArray) -> tuple[FloatArray, FloatArray]:
    scale = np.sqrt(0.5)
    lo = (arr[..., 0::2] + arr[..., 1::2]) * scale
    hi = (arr[..., 0::2] - arr[..., 1::2]) * scale
    return lo, hi


def _haar_1d_synthesis_rows(lo: FloatArray, hi: FloatArray) -> FloatArray:
    scale = np.sqrt(0.5)
    out = np.empty((*lo.shape[:-1], lo.shape[-1] * 2), dtype=np.float64)
    out[..., 0::2] = (lo + hi) * scale
    out[..., 1::2] = (lo - hi) * scale
    return out


def dwt2_haar(image: ArrayLike) -> DWT2Result:
    """Compute 1-level 2-D Haar FWT returning `(cA, (cH, cV, cD))` matching PyWavelets."""
    arr = _require_2d_float(image)
    if arr.shape[0] % 2 != 0:
        arr = np.vstack([arr, arr[-1:, :]])
    if arr.shape[1] % 2 != 0:
        arr = np.hstack([arr, arr[:, -1:]])

    lo_r, hi_r = _haar_1d_analysis_rows(arr)
    c_a, c_h = _haar_1d_analysis_rows(lo_r.T)
    c_v, c_d = _haar_1d_analysis_rows(hi_r.T)
    return c_a.T, (c_h.T, c_v.T, c_d.T)


def idwt2_haar(
    coeffs: DWT2Result,
    *,
    output_shape: tuple[int, int] | None = None,
) -> FloatArray:
    """Invert 1-level 2-D Haar FWT from `(cA, (cH, cV, cD))`."""
    c_a, (c_h, c_v, c_d) = coeffs
    c_a_arr = np.asarray(c_a, dtype=np.float64)
    c_h_arr = np.asarray(c_h, dtype=np.float64)
    c_v_arr = np.asarray(c_v, dtype=np.float64)
    c_d_arr = np.asarray(c_d, dtype=np.float64)
    if not (c_a_arr.shape == c_h_arr.shape == c_v_arr.shape == c_d_arr.shape):
        raise ValueError("All four wavelet subbands must share the exact same shape.")

    lo_r = _haar_1d_synthesis_rows(c_a_arr.T, c_h_arr.T).T
    hi_r = _haar_1d_synthesis_rows(c_v_arr.T, c_d_arr.T).T
    rec = _haar_1d_synthesis_rows(lo_r, hi_r)
    if output_shape is not None:
        return rec[: output_shape[0], : output_shape[1]]
    return rec


def wavedec2_haar(image: ArrayLike, *, levels: int = 3) -> list[Any]:
    """Compute `levels`-scale 2-D Haar wavelet decomposition `[cA_L, (cH_L, cV_L, cD_L), ...]`."""
    if levels < 1:
        raise ValueError("levels must be at least 1.")
    current = _require_2d_float(image)
    detail_stack: list[HaarDetailTuple] = []
    for _ in range(levels):
        current, details = dwt2_haar(current)
        detail_stack.append(details)
    return [current, *reversed(detail_stack)]


def waverec2_haar(
    coeffs: Sequence[Any],
    *,
    output_shape: tuple[int, int] | None = None,
) -> FloatArray:
    """Reconstruct a 2-D image from a multi-level `wavedec2_haar` list."""
    if len(coeffs) < 2:
        raise ValueError("coeffs must contain [cA_L, (cH_L, cV_L, cD_L), ...].")
    current = np.asarray(coeffs[0], dtype=np.float64)
    num_levels = len(coeffs) - 1
    for idx in range(1, len(coeffs)):
        details = coeffs[idx]
        if idx < num_levels:
            target = np.asarray(coeffs[idx + 1][0]).shape
        else:
            target = output_shape
        current = idwt2_haar((current, details), output_shape=target)
    return current


def pack_wavedec2(
    coeffs: Sequence[Any],
    *,
    normalize_details: bool = False,
) -> FloatArray:
    """Pack multi-level `wavedec2_haar` subbands into the classic 2-D Mallat quadrant canvas."""
    if len(coeffs) < 2:
        raise ValueError("coeffs must contain [cA_L, (cH_L, cV_L, cD_L), ...].")

    def _norm(sub: np.ndarray, *, is_approx: bool) -> FloatArray:
        arr = np.asarray(sub, dtype=np.float64)
        if not normalize_details:
            return arr
        vals = arr if is_approx else np.abs(arr)
        hi = float(np.max(vals))
        lo = float(np.min(vals))
        return (vals - lo) / (hi - lo) if hi > lo else np.zeros_like(vals)

    canvas = _norm(coeffs[0], is_approx=True)
    for details in coeffs[1:]:
        c_h, c_v, c_d = details
        sh, sw = c_h.shape
        canvas_trimmed = canvas[:sh, :sw]
        top = np.hstack([canvas_trimmed, _norm(c_h, is_approx=False)])
        bot = np.hstack([_norm(c_v, is_approx=False), _norm(c_d, is_approx=False)])
        canvas = np.vstack([top, bot])
    return canvas
