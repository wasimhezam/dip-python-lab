"""Unit tests for Chapter 8 (dip.compression) verifying entropy, codecs, and watermarking."""

import io

import numpy as np
from PIL import Image
from skimage import data

from dip.compression import (
    average_code_length,
    compression_metrics,
    detect_dct_watermark,
    dpcm_decode,
    dpcm_encode,
    embed_dct_watermark,
    embed_lsb_watermark,
    extract_lsb_watermark,
    huffman_codebook,
    huffman_decode,
    huffman_encode,
    image_entropy,
    is_prefix_free,
    jpeg_like_compress,
    jpeg_like_decompress,
    lzw_decode,
    lzw_encode,
    rle_decode,
    rle_encode,
    symbol_entropy,
    wavelet_compress_quantized,
    zigzag_indices,
)
from dip.utils import make_binary_shapes, psnr, to_float64


def test_entropy_and_huffman_shannon_bounds_and_lossless_roundtrip() -> None:
    # Constant array has zero entropy and handles single-symbol Huffman edge case
    const = np.full((16, 16), 42, dtype=np.uint8)
    assert image_entropy(const) == 0.0
    bits_c, book_c, shape_c = huffman_encode(const)
    assert is_prefix_free(book_c)
    assert np.array_equal(huffman_decode(bits_c, book_c, shape_c), const)

    # Known 4-symbol distribution [0.4, 0.3, 0.2, 0.1] -> optimal lengths [1, 2, 3, 3], L_avg = 1.9
    syms = np.array([0] * 40 + [1] * 30 + [2] * 20 + [3] * 10, dtype=np.uint8)
    book = huffman_codebook(syms)
    assert is_prefix_free(book)
    h_sym = symbol_entropy(syms)
    l_avg = average_code_length(syms, book)
    assert h_sym <= l_avg < h_sym + 1.0
    assert np.isclose(l_avg, 1.9, atol=1e-12)

    # Natural image lossless roundtrip and Shannon bound
    cam = data.camera()[:128, :128]
    bits, book_cam, shape_cam = huffman_encode(cam)
    assert is_prefix_free(book_cam)
    h_cam = image_entropy(cam)
    l_cam = len(bits) / cam.size
    assert h_cam <= l_cam < h_cam + 1.0
    assert np.array_equal(huffman_decode(bits, book_cam, shape_cam), cam)

    cr, rd = compression_metrics(cam.size * 8, len(bits))
    assert cr > 1.0 and 0.0 < rd < 1.0


def test_rle_and_lzw_lossless_roundtrip() -> None:
    binary = make_binary_shapes(64).astype(np.uint8) * 255
    runs = rle_encode(binary)
    assert len(runs) * 2 < binary.size
    assert np.array_equal(rle_decode(runs, shape=binary.shape), binary)

    cam = data.camera()[:128, :128]
    runs_cam = rle_encode(cam)
    assert np.array_equal(rle_decode(runs_cam, shape=cam.shape), cam)

    codes = lzw_encode(cam)
    assert len(codes) < cam.size
    assert np.array_equal(lzw_decode(codes, shape=cam.shape), cam)


def test_dpcm_lossless_entropy_reduction_and_closed_loop_lossy() -> None:
    cam = data.camera()[:128, :128]
    for pred in ("left", "top"):
        res = dpcm_encode(cam, predictor=pred, quant_step=1)
        assert symbol_entropy(res) < image_entropy(cam) - 1.5
        rec = dpcm_decode(res, predictor=pred, quant_step=1)
        assert np.array_equal(rec, cam)

    # Lossy closed-loop DPCM achieves good fidelity with significantly reduced residual range
    res_q8 = dpcm_encode(cam, predictor="left", quant_step=8)
    rec_q8 = dpcm_decode(res_q8, predictor="left", quant_step=8)
    assert psnr(to_float64(cam), to_float64(rec_q8)) > 38.0


def test_jpeg_like_codec_monotonicity_blocking_and_pil_benchmark() -> None:
    zz = zigzag_indices(8)
    assert zz[0] == 0 and zz[1] == 1 and zz[2] == 8 and zz[-1] == 63
    assert len(np.unique(zz)) == 64

    cam = data.camera()[128:384, 128:384]
    bpps: list[float] = []
    psnrs: list[float] = []
    recs: dict[int, np.ndarray] = {}
    for q in (10, 30, 60, 90):
        pkt = jpeg_like_compress(cam, quality=q)
        rec = jpeg_like_decompress(pkt)
        bpps.append(pkt["bpp"])
        psnrs.append(psnr(to_float64(cam), to_float64(rec)))
        recs[q] = to_float64(rec)

    assert all(bpps[i] < bpps[i + 1] for i in range(len(bpps) - 1))
    assert all(psnrs[i] < psnrs[i + 1] for i in range(len(psnrs) - 1))

    # Compare 8-pixel boundary discontinuity ratio at extreme q=10 vs q=90
    def _blocking_ratio(arr: np.ndarray) -> float:
        boundary_diff = float(np.mean(np.abs(arr[:, 8::8] - arr[:, 7:-1:8])))
        interior_diff = float(np.mean(np.abs(arr[:, 4::8] - arr[:, 3:-1:8])))
        return boundary_diff / (interior_diff + 1e-12)

    assert _blocking_ratio(recs[10]) > _blocking_ratio(recs[90]) * 1.4

    # Non-multiple-of-8 dimensions roundtrip cleanly
    odd = data.camera()[:73, :91]
    assert jpeg_like_decompress(jpeg_like_compress(odd, quality=50)).shape == odd.shape

    # Sanity benchmark against PIL JPEG encoder
    buf = io.BytesIO()
    Image.fromarray(cam).save(buf, format="JPEG", quality=80)
    pil_rec = np.array(Image.open(buf))
    assert psnr(to_float64(cam), to_float64(pil_rec)) > 30.0


def test_wavelet_codec_and_digital_watermarking() -> None:
    cam = data.camera()[:128, :128]
    rec_hi, bpp_hi = wavelet_compress_quantized(cam, step_size=0.02, levels=3)
    rec_lo, bpp_lo = wavelet_compress_quantized(cam, step_size=0.10, levels=3)
    assert bpp_hi > bpp_lo
    assert psnr(to_float64(cam), rec_hi) > psnr(to_float64(cam), rec_lo) + 4.0

    # Robust invisible spread-spectrum DCT watermark survives lossy JPEG compression
    wm = embed_dct_watermark(cam, seed=2026, alpha=0.06)
    assert psnr(to_float64(cam), wm) > 38.0
    assert detect_dct_watermark(wm, seed=2026) > 0.6
    assert abs(detect_dct_watermark(wm, seed=999)) < 0.15

    buf = io.BytesIO()
    Image.fromarray((wm * 255).round().astype(np.uint8)).save(buf, format="JPEG", quality=50)
    buf.seek(0)
    wm_jpeg = np.array(Image.open(buf))
    assert detect_dct_watermark(wm_jpeg, seed=2026) > 0.5

    # Fragile LSB watermark detects single-pixel tampering
    payload = (np.indices(cam.shape).sum(axis=0) % 2).astype(np.uint8)
    signed = embed_lsb_watermark(cam, payload)
    assert np.array_equal(extract_lsb_watermark(signed), payload)
    tampered = signed.copy()
    tampered[20, 30] ^= 1
    assert extract_lsb_watermark(tampered)[20, 30] != payload[20, 30]
