"""Chapter 8: Image Compression and Watermarking (Gonzalez & Woods, 4e; Jain Ch. 11).

Clean-room implementations of information entropy, Huffman coding, Run-Length
Encoding (RLE), LZW dictionary coding, lossless & quantized DPCM predictive
coding, an end-to-end JPEG-like 8x8 DCT codec, quantized 2-D wavelet coding,
and fragile LSB + robust mid-band DCT spread-spectrum watermarking.
"""

from __future__ import annotations

import heapq
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dip.transforms import (
    block_transform,
    dct_matrix,
    inverse_block_transform,
    wavedec2_haar,
    waverec2_haar,
)
from dip.utils import FloatArray, UInt8Array, to_uint8

PredictorKind = Literal["left", "top"]

# Standard ITU-T T.81 / JPEG Annex K.1 8x8 luminance quantization table (Q=50)
JPEG_LUMINANCE_Q50 = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)


def _require_2d_uint8(image: ArrayLike) -> UInt8Array:
    """Validate 2D grayscale image and normalize floats cleanly to uint8 [0, 255]."""
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}.")
    return to_uint8(arr)


# ---------------------------------------------------------------------------
# 8.1 Shannon Entropy & Compression Metrics
# ---------------------------------------------------------------------------


def symbol_entropy(symbols: ArrayLike) -> float:
    """Compute first-order Shannon entropy H = -sum p_k log2(p_k) in bits/symbol."""
    arr = np.asarray(symbols).ravel()
    if arr.size == 0:
        raise ValueError("Cannot compute entropy of an empty sequence.")
    _, counts = np.unique(arr, return_counts=True)
    probs = counts.astype(np.float64) / float(arr.size)
    probs = probs[probs > 0.0]
    return float(-np.sum(probs * np.log2(probs)))


def image_entropy(image: ArrayLike) -> float:
    """Compute discrete 8-bit image entropy in bits per pixel (Gonzalez Eq. 8-7)."""
    return symbol_entropy(_require_2d_uint8(image))


def compression_metrics(
    uncompressed_bits: int | float,
    compressed_bits: int | float,
) -> tuple[float, float]:
    """Return `(compression_ratio, relative_data_redundancy)` (Eqs. 8-1 & 8-2)."""
    if uncompressed_bits <= 0 or compressed_bits <= 0:
        raise ValueError("Bit counts must be strictly positive.")
    ratio = float(uncompressed_bits) / float(compressed_bits)
    redundancy = 1.0 - (1.0 / ratio)
    return ratio, redundancy


# ---------------------------------------------------------------------------
# 8.2 Huffman Coding (Prefix-Free Variable-Length Codes)
# ---------------------------------------------------------------------------


@dataclass(order=True)
class _HuffmanNode:
    freq: int
    order: int
    symbol: Hashable | None = field(compare=False, default=None)
    left: _HuffmanNode | None = field(compare=False, default=None)
    right: _HuffmanNode | None = field(compare=False, default=None)


def _build_huffman_from_counts(counts: Counter[Any]) -> dict[Any, str]:
    """Build prefix-free binary Huffman dictionary from symbol frequency counts."""
    if not counts:
        raise ValueError("Cannot build Huffman codebook from an empty sequence.")
    if len(counts) == 1:
        return {next(iter(counts)): "0"}

    heap: list[_HuffmanNode] = []
    uid = 0
    for sym, freq in sorted(counts.items(), key=lambda kv: (kv[1], str(kv[0]))):
        heapq.heappush(heap, _HuffmanNode(freq=freq, order=uid, symbol=sym))
        uid += 1

    while len(heap) > 1:
        left = heapq.heappop(heap)
        right = heapq.heappop(heap)
        heapq.heappush(
            heap,
            _HuffmanNode(freq=left.freq + right.freq, order=uid, left=left, right=right),
        )
        uid += 1

    codebook: dict[Any, str] = {}

    def _walk(node: _HuffmanNode, prefix: str) -> None:
        if node.symbol is not None:
            codebook[node.symbol] = prefix
            return
        if node.left is not None:
            _walk(node.left, prefix + "0")
        if node.right is not None:
            _walk(node.right, prefix + "1")

    _walk(heap[0], "")
    return codebook


def _huffman_bit_cost(tokens: Sequence[Any]) -> int:
    """Compute exact Huffman-encoded bit count for an arbitrary token stream."""
    counts = Counter(tokens)
    book = _build_huffman_from_counts(counts)
    return sum(cnt * len(book[tok]) for tok, cnt in counts.items())


def huffman_codebook(symbols: ArrayLike) -> dict[Any, str]:
    """Build an optimal prefix-free binary Huffman dictionary for discrete symbols."""
    arr = np.asarray(symbols).ravel()
    if arr.size == 0:
        raise ValueError("Cannot build Huffman codebook from an empty sequence.")
    return _build_huffman_from_counts(Counter(arr.tolist()))


def is_prefix_free(codebook: dict[Any, str]) -> bool:
    """Return True iff no codeword is a prefix of any other codeword."""
    codes = sorted(codebook.values())
    if len(set(codes)) != len(codes):
        return False
    return all(not codes[i + 1].startswith(codes[i]) for i in range(len(codes) - 1))


def average_code_length(symbols: ArrayLike, codebook: dict[Any, str]) -> float:
    """Compute empirical average codeword length in bits per symbol."""
    arr = np.asarray(symbols).ravel()
    if arr.size == 0:
        raise ValueError("Sequence cannot be empty.")
    counts = Counter(arr.tolist())
    total_bits = sum(freq * len(codebook[sym]) for sym, freq in counts.items())
    return float(total_bits) / float(arr.size)


def huffman_encode(
    symbols: ArrayLike,
    *,
    codebook: dict[Any, str] | None = None,
) -> tuple[str, dict[Any, str], tuple[int, ...]]:
    """Encode discrete N-D symbols into a binary string `(bitstring, codebook, shape)`."""
    arr = np.asarray(symbols)
    shape = arr.shape
    book = huffman_codebook(arr) if codebook is None else codebook
    bits = "".join(book[s] for s in arr.ravel().tolist())
    return bits, book, shape


def huffman_decode(
    bitstring: str,
    codebook: dict[Any, str],
    shape: tuple[int, ...],
    *,
    dtype: np.dtype[Any] | type = np.uint8,
) -> np.ndarray:
    """Losslessly decode a Huffman bitstring back to an array of `shape`."""
    if not codebook or not is_prefix_free(codebook):
        raise ValueError("Codebook must be non-empty and strictly prefix-free.")
    expected = int(np.prod(shape))
    if expected == 0:
        return np.empty(shape, dtype=dtype)

    if len(codebook) == 1:
        sym, code = next(iter(codebook.items()))
        n_syms = len(bitstring) // len(code)
        if n_syms != expected or bitstring != code * n_syms:
            raise ValueError("Corrupted single-symbol Huffman bitstream.")
        return np.full(shape, sym, dtype=dtype)

    # Walk binary trie for O(len(bitstring)) linear decoding
    trie: dict[str, Any] = {}
    for sym, code in codebook.items():
        node = trie
        for ch in code[:-1]:
            node = node.setdefault(ch, {})
        node[code[-1]] = sym

    decoded: list[Any] = []
    node = trie
    for bit in bitstring:
        if bit not in node:
            raise ValueError("Invalid bit encountered during Huffman decoding.")
        nxt = node[bit]
        if isinstance(nxt, dict):
            node = nxt
        else:
            decoded.append(nxt)
            node = trie
    if node is not trie or len(decoded) != expected:
        raise ValueError(f"Decoded {len(decoded)} symbols, expected {expected}.")
    return np.asarray(decoded, dtype=dtype).reshape(shape)


# ---------------------------------------------------------------------------
# 8.4 - 8.5 Run-Length Encoding (RLE) & LZW Dictionary Coding
# ---------------------------------------------------------------------------


def rle_encode(data: ArrayLike) -> list[tuple[Any, int]]:
    """Run-length encode any array in row-major order into `(value, run_length)` pairs."""
    flat = np.asarray(data).ravel().tolist()
    if not flat:
        return []
    runs: list[tuple[Any, int]] = []
    curr = flat[0]
    count = 1
    for item in flat[1:]:
        if item == curr:
            count += 1
        else:
            runs.append((curr, count))
            curr = item
            count = 1
    runs.append((curr, count))
    return runs


def rle_decode(
    runs: Sequence[tuple[Any, int]],
    *,
    shape: tuple[int, ...] | None = None,
    dtype: np.dtype[Any] | type = np.uint8,
) -> np.ndarray:
    """Reconstruct exact array from RLE `(value, count)` pairs."""
    out: list[Any] = []
    for val, count in runs:
        if count < 0:
            raise ValueError("Run length must be non-negative.")
        out.extend([val] * count)
    arr = np.asarray(out, dtype=dtype)
    return arr if shape is None else arr.reshape(shape)


def lzw_encode(image: ArrayLike) -> list[int]:
    """Compress uint8 byte stream losslessly with Welch LZW dictionary (0..255 base)."""
    flat = _require_2d_uint8(image).ravel().tolist()
    dictionary: dict[tuple[int, ...], int] = {(i,): i for i in range(256)}
    next_code = 256
    w: tuple[int, ...] = ()
    codes: list[int] = []
    for k in flat:
        wk = w + (k,)
        if wk in dictionary:
            w = wk
        else:
            codes.append(dictionary[w])
            dictionary[wk] = next_code
            next_code += 1
            w = (k,)
    if w:
        codes.append(dictionary[w])
    return codes


def lzw_decode(codes: Sequence[int], *, shape: tuple[int, int]) -> UInt8Array:
    """Losslessly invert `lzw_encode` back to a 2D uint8 array of `shape`."""
    if not codes:
        raise ValueError("Code stream cannot be empty.")
    dictionary: dict[int, tuple[int, ...]] = {i: (i,) for i in range(256)}
    next_code = 256
    w = dictionary[codes[0]]
    result: list[int] = list(w)
    for k in codes[1:]:
        if k in dictionary:
            entry = dictionary[k]
        elif k == next_code:
            entry = w + (w[0],)
        else:
            raise ValueError(f"Invalid LZW code encountered: {k}.")
        result.extend(entry)
        dictionary[next_code] = w + (entry[0],)
        next_code += 1
        w = entry
    return np.asarray(result, dtype=np.uint8).reshape(shape)


# ---------------------------------------------------------------------------
# 8.9 Lossless & Quantized Closed-Loop DPCM Predictive Coding
# ---------------------------------------------------------------------------


def _dpcm_encode_left(img_u8: UInt8Array, quant_step: int) -> NDArray[np.int16]:
    arr = img_u8.astype(np.int32)
    h, w = arr.shape
    rec = np.zeros((h, w), dtype=np.int32)
    q_res = np.zeros((h, w), dtype=np.int16)

    # Causal first column predicts downward from row r-1
    for r in range(h):
        pred = 0 if r == 0 else int(rec[r - 1, 0])
        err = arr[r, 0] - pred
        q = int(err) if quant_step == 1 else int(np.round(err / quant_step))
        q_res[r, 0] = q
        val = pred + q * quant_step
        rec[r, 0] = val if quant_step == 1 else int(np.clip(val, 0, 255))

    # Vectorized across all H rows column-by-column so closed-loop state matches decoder
    for c in range(1, w):
        pred_col = rec[:, c - 1]
        err_col = arr[:, c] - pred_col
        if quant_step == 1:
            q_col = err_col
            rec[:, c] = pred_col + q_col
        else:
            q_col = np.round(err_col / quant_step).astype(np.int32)
            rec[:, c] = np.clip(pred_col + q_col * quant_step, 0, 255)
        q_res[:, c] = q_col.astype(np.int16)
    return q_res


def _dpcm_decode_left(q_res: NDArray[np.int16], quant_step: int) -> UInt8Array:
    h, w = q_res.shape
    rec = np.zeros((h, w), dtype=np.int32)
    q_i32 = q_res.astype(np.int32)

    for r in range(h):
        pred = 0 if r == 0 else int(rec[r - 1, 0])
        val = pred + int(q_i32[r, 0]) * quant_step
        rec[r, 0] = val if quant_step == 1 else int(np.clip(val, 0, 255))

    for c in range(1, w):
        val_col = rec[:, c - 1] + q_i32[:, c] * quant_step
        rec[:, c] = val_col if quant_step == 1 else np.clip(val_col, 0, 255)
    return np.clip(rec, 0, 255).astype(np.uint8)


def dpcm_encode(
    image: ArrayLike,
    *,
    predictor: PredictorKind = "left",
    quant_step: int = 1,
) -> NDArray[np.int16]:
    """Encode 2D image via closed-loop causal DPCM (`quant_step=1` is bit-exact lossless)."""
    if quant_step < 1:
        raise ValueError("quant_step must be a positive integer.")
    img_u8 = _require_2d_uint8(image)
    if predictor == "left":
        return _dpcm_encode_left(img_u8, quant_step)
    if predictor == "top":
        return _dpcm_encode_left(img_u8.T, quant_step).T
    raise ValueError(f"Unsupported DPCM predictor: {predictor}.")


def dpcm_decode(
    residuals: ArrayLike,
    *,
    predictor: PredictorKind = "left",
    quant_step: int = 1,
) -> UInt8Array:
    """Decode DPCM residual array back to a 2D uint8 image."""
    if quant_step < 1:
        raise ValueError("quant_step must be a positive integer.")
    res = np.asarray(residuals, dtype=np.int16)
    if res.ndim != 2:
        raise ValueError(f"Expected 2D residual array, got shape {res.shape}.")
    if predictor == "left":
        return _dpcm_decode_left(res, quant_step)
    if predictor == "top":
        return _dpcm_decode_left(res.T, quant_step).T
    raise ValueError(f"Unsupported DPCM predictor: {predictor}.")


# ---------------------------------------------------------------------------
# 8.10 - 8.11 JPEG-Like 8x8 DCT Codec & Quantized 2-D Wavelet Codec
# ---------------------------------------------------------------------------


def jpeg_quantization_matrix(quality: int = 50) -> FloatArray:
    """Scale standard ITU-T T.81 luminance table `Q50` by quality in `[1, 100]`."""
    if not 1 <= quality <= 100:
        raise ValueError(f"quality must lie in [1, 100], got {quality}.")
    scale = 5000.0 / quality if quality < 50 else 200.0 - 2.0 * quality
    q_mat = np.floor((JPEG_LUMINANCE_Q50 * scale + 50.0) / 100.0)
    return np.clip(q_mat, 1.0, 255.0)


def zigzag_indices(n: int = 8) -> NDArray[np.int64]:
    """Return flattened row-major indices tracing an `n x n` matrix in zigzag order."""
    if n < 1:
        raise ValueError("n must be positive.")
    order: list[int] = []
    for diag in range(2 * n - 1):
        r_start = max(0, diag - n + 1)
        r_end = min(n - 1, diag)
        rows = range(r_start, r_end + 1)
        if diag % 2 == 0:
            rows = reversed(list(rows))
        for r in rows:
            c = diag - r
            order.append(r * n + c)
    return np.asarray(order, dtype=np.int64)


def jpeg_like_compress(image: ArrayLike, *, quality: int = 50) -> dict[str, Any]:
    """Compress grayscale image using Baseline JPEG stages and measure Huffman bpp."""
    img_u8 = _require_2d_uint8(image)
    h, w = img_u8.shape
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    padded = np.pad(img_u8, ((0, pad_h), (0, pad_w)), mode="edge")
    shifted = padded.astype(np.float64) - 128.0

    c8 = dct_matrix(8)
    dct_coeffs = block_transform(shifted, c8, block_size=8)
    q_table = jpeg_quantization_matrix(quality)
    ph, pw = padded.shape
    q_tiled = np.tile(q_table, (ph // 8, pw // 8))
    q_coeffs = np.round(dct_coeffs / q_tiled).astype(np.int32)

    # Zigzag flatten blocks -> DPCM DC + (zero_run, amplitude) AC symbols for entropy rate
    zz = zigzag_indices(8)
    blocks_flat = (
        q_coeffs.reshape(ph // 8, 8, pw // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)[:, zz]
    )

    dc_stream = blocks_flat[:, 0]
    dc_diffs = np.empty_like(dc_stream)
    dc_diffs[0] = dc_stream[0]
    if len(dc_stream) > 1:
        dc_diffs[1:] = dc_stream[1:] - dc_stream[:-1]

    ac_tokens: list[tuple[int, int]] = []
    for blk in blocks_flat:
        zeros = 0
        for coeff in blk[1:].tolist():
            if coeff == 0:
                zeros += 1
            else:
                ac_tokens.append((zeros, coeff))
                zeros = 0
        ac_tokens.append((0, 0))  # End-of-block marker

    encoded_bits = _huffman_bit_cost(dc_diffs.tolist()) + _huffman_bit_cost(ac_tokens)

    return {
        "quantized_blocks": q_coeffs,
        "quality": quality,
        "original_shape": (h, w),
        "padded_shape": (ph, pw),
        "encoded_bits": encoded_bits,
        "bpp": float(encoded_bits) / float(h * w),
        "nonzero_ratio": float(np.mean(q_coeffs != 0)),
    }


def jpeg_like_decompress(packet: dict[str, Any]) -> UInt8Array:
    """Decompress packet produced by `jpeg_like_compress` back to uint8 image."""
    q_coeffs = np.asarray(packet["quantized_blocks"], dtype=np.float64)
    quality = int(packet["quality"])
    h, w = packet["original_shape"]
    ph, pw = packet["padded_shape"]

    q_table = jpeg_quantization_matrix(quality)
    dequant = q_coeffs * np.tile(q_table, (ph // 8, pw // 8))
    rec = inverse_block_transform(dequant, dct_matrix(8), block_size=8) + 128.0
    return np.round(np.clip(rec[:h, :w], 0.0, 255.0)).astype(np.uint8)


def wavelet_compress_quantized(
    image: ArrayLike,
    *,
    step_size: float = 0.05,
    levels: int = 3,
) -> tuple[FloatArray, float]:
    """Uniformly quantize 2-D Haar subbands, compute RLE+Huffman bpp, and reconstruct."""
    if step_size <= 0.0:
        raise ValueError("step_size must be positive.")
    img_u8 = _require_2d_uint8(image)
    h, w = img_u8.shape
    coeffs = wavedec2_haar(img_u8, levels=levels)

    quant_coeffs: list[Any] = [np.round(coeffs[0] / step_size).astype(np.int32)]
    all_symbols: list[int] = quant_coeffs[0].ravel().tolist()
    for c_h, c_v, c_d in coeffs[1:]:
        qh = np.round(c_h / step_size).astype(np.int32)
        qv = np.round(c_v / step_size).astype(np.int32)
        qd = np.round(c_d / step_size).astype(np.int32)
        quant_coeffs.append((qh, qv, qd))
        for sub in (qh, qv, qd):
            all_symbols.extend(sub.ravel().tolist())

    # Zero-run + value pair entropy on quantized wavelet coefficients captures sparsity cleanly
    runs = rle_encode(all_symbols)
    total_bits = _huffman_bit_cost(runs)
    bpp = float(total_bits) / float(h * w)

    dequant: list[Any] = [quant_coeffs[0].astype(np.float64) * step_size]
    for qh, qv, qd in quant_coeffs[1:]:
        dequant.append(
            (
                qh.astype(np.float64) * step_size,
                qv.astype(np.float64) * step_size,
                qd.astype(np.float64) * step_size,
            )
        )
    rec = waverec2_haar(dequant, output_shape=(h, w))
    return np.clip(rec, 0.0, 1.0), bpp


# ---------------------------------------------------------------------------
# 8.12 Fragile LSB & Robust Mid-Band DCT Digital Watermarking
# ---------------------------------------------------------------------------


def _midband_dct_mask(shape: tuple[int, int]) -> NDArray[np.bool_]:
    h, w = shape
    if h % 8 != 0 or w % 8 != 0:
        raise ValueError(f"DCT watermarking requires dimensions divisible by 8, got {shape}.")
    mask = np.zeros(shape, dtype=bool)
    mask[3::8, 2::8] = True
    mask[2::8, 3::8] = True
    return mask


def embed_dct_watermark(
    image: ArrayLike,
    *,
    seed: int = 2026,
    alpha: float = 0.06,
) -> FloatArray:
    """Embed an invisible bipolar spread-spectrum watermark in 8x8 DCT mid-bands."""
    img_f = _require_2d_uint8(image).astype(np.float64) / 255.0
    c8 = dct_matrix(8)
    coeffs = block_transform(img_f, c8, block_size=8)
    mask = _midband_dct_mask(img_f.shape)
    rng = np.random.default_rng(seed)
    seq = rng.choice([-1.0, 1.0], size=int(np.sum(mask)))
    coeffs[mask] += alpha * seq
    rec = inverse_block_transform(coeffs, c8, block_size=8)
    return np.clip(rec, 0.0, 1.0)


def detect_dct_watermark(
    suspect: ArrayLike,
    *,
    seed: int = 2026,
    reference: ArrayLike | None = None,
) -> float:
    """Compute Pearson correlation with the spread-spectrum DCT watermark sequence."""
    sus_f = _require_2d_uint8(suspect).astype(np.float64) / 255.0
    if reference is not None:
        ref_f = _require_2d_uint8(reference).astype(np.float64) / 255.0
        target = sus_f - ref_f
    else:
        target = sus_f

    c8 = dct_matrix(8)
    vec = block_transform(target, c8, block_size=8)[_midband_dct_mask(sus_f.shape)]
    vec = vec - float(np.mean(vec))

    rng = np.random.default_rng(seed)
    seq = rng.choice([-1.0, 1.0], size=vec.size)
    seq = seq - float(np.mean(seq))
    denom = float(np.linalg.norm(vec) * np.linalg.norm(seq))
    return float(np.dot(vec, seq) / denom) if denom > 0.0 else 0.0


def embed_lsb_watermark(image: ArrayLike, watermark_bits: ArrayLike) -> UInt8Array:
    """Embed a 2D binary watermark payload `{0, 1}` into the LSB plane (fragile)."""
    img_u8 = _require_2d_uint8(image)
    bits = (np.asarray(watermark_bits) != 0).astype(np.uint8)
    if bits.shape != img_u8.shape:
        raise ValueError(f"Expected binary mask of shape {img_u8.shape}, got {bits.shape}.")
    return (img_u8 & np.uint8(0xFE)) | bits


def extract_lsb_watermark(image: ArrayLike) -> NDArray[np.uint8]:
    """Extract the LSB binary plane from a spatial image."""
    img_u8 = _require_2d_uint8(image)
    return (img_u8 & np.uint8(1)).astype(np.uint8)
