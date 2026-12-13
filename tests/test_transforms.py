"""Unit tests for Chapter 7 (dip.transforms) verifying orthogonal bases, KLT, and 2D FWT."""

import numpy as np
import pywt
from scipy import fft, linalg
from skimage import data

from dip.transforms import (
    apply_separable_transform,
    basis_images,
    block_transform,
    dct2_matrix,
    dct_matrix,
    dft_matrix,
    dst_matrix,
    dwt2_haar,
    haar_matrix,
    hadamard_matrix,
    idct2_matrix,
    idwt2_haar,
    iklt_blocks,
    inverse_block_transform,
    inverse_separable_transform,
    klt_blocks,
    pack_wavedec2,
    slant_matrix,
    wavedec2_haar,
    waverec2_haar,
    zonal_compact,
)
from dip.utils import psnr, to_float64


def test_orthogonal_and_unitary_basis_matrices_and_parity() -> None:
    n = 8
    eye = np.eye(n, dtype=np.float64)
    for name, mat in [
        ("DCT", dct_matrix(n)),
        ("DST", dst_matrix(n)),
        ("WHT_seq", hadamard_matrix(n, sequency_ordered=True)),
        ("WHT_nat", hadamard_matrix(n, sequency_ordered=False)),
        ("Haar", haar_matrix(n)),
        ("Slant", slant_matrix(n)),
    ]:
        assert np.allclose(mat @ mat.T, eye, atol=1e-12), f"{name} orthogonality failed"
        assert np.allclose(mat.T @ mat, eye, atol=1e-12), f"{name} transpose failed"

    u_dft = dft_matrix(n)
    assert np.allclose(u_dft @ u_dft.conj().T, eye, atol=1e-12)

    # Walsh sequency order must have strictly increasing zero-crossings 0..N-1
    wht_seq = hadamard_matrix(n, sequency_ordered=True)
    signs = wht_seq >= 0.0
    crossings = np.sum(signs[:, 1:] != signs[:, :-1], axis=1)
    assert np.array_equal(crossings, np.arange(n))

    # Natural Hadamard matches scipy.linalg.hadamard / sqrt(N)
    wht_nat = hadamard_matrix(n, sequency_ordered=False)
    assert np.allclose(wht_nat * np.sqrt(n), linalg.hadamard(n), atol=1e-12)

    # Slant row 1 exhibits exact linear ramp across samples
    sl = slant_matrix(n)
    diffs = np.diff(sl[1])
    assert np.allclose(diffs, diffs[0], atol=1e-12)

    # 2D DCT and DST parity against scipy.fft.dctn / dstn
    rng = np.random.default_rng(7)
    patch = rng.normal(size=(8, 12))
    assert np.allclose(dct2_matrix(patch), fft.dctn(patch, type=2, norm="ortho"), atol=1e-12)
    assert np.allclose(idct2_matrix(dct2_matrix(patch)), patch, atol=1e-12)

    sq = patch[:, :8]
    s8 = dst_matrix(8)
    assert np.allclose(
        apply_separable_transform(sq, s8),
        fft.dstn(sq, type=1, norm="ortho"),
        atol=1e-12,
    )


def test_separable_transform_basis_images_and_parseval_energy() -> None:
    rng = np.random.default_rng(14)
    f = rng.uniform(0.0, 1.0, size=(8, 8))
    energy_f = float(np.sum(f * f))

    for mat in [dct_matrix(8), hadamard_matrix(8), haar_matrix(8), slant_matrix(8), dft_matrix(8)]:
        coeffs = apply_separable_transform(f, mat)
        assert np.isclose(float(np.sum(np.abs(coeffs) ** 2)), energy_f, atol=1e-11)
        rec = inverse_separable_transform(coeffs, mat)
        assert np.allclose(rec, f, atol=1e-12)

    # Basis image expansion reconstruction on 4x4 DCT
    c4 = dct_matrix(4)
    phi = basis_images(c4)
    f4 = f[:4, :4]
    t4 = apply_separable_transform(f4, c4)
    reconstructed = np.einsum("uv,uvxy->xy", t4, phi)
    assert np.allclose(reconstructed, f4, atol=1e-12)

    # Gram matrix of 16 basis images equals I_16
    phi_flat = phi.reshape(16, 16)
    assert np.allclose(phi_flat @ phi_flat.T, np.eye(16), atol=1e-12)


def test_block_transform_klt_decorrelation_and_compaction_ranking() -> None:
    cam = to_float64(data.camera()[:256, :256])

    # 8x8 block DCT roundtrip
    c8 = dct_matrix(8)
    b_coeffs = block_transform(cam, c8, block_size=8)
    assert np.allclose(inverse_block_transform(b_coeffs, c8, block_size=8), cam, atol=1e-12)

    # KLT produces orthonormal basis, strictly diagonalized covariance, and exact roundtrip
    k_coeffs, basis, mean_vec, evals = klt_blocks(cam, block_size=8)
    assert np.allclose(basis @ basis.T, np.eye(64), atol=1e-12)
    cov_klt = np.cov(k_coeffs, rowvar=False)
    assert np.allclose(cov_klt, np.diag(evals), atol=1e-11)
    assert np.allclose(
        iklt_blocks(k_coeffs, basis, mean_vec, cam.shape, block_size=8),
        cam,
        atol=1e-12,
    )

    # Zonal energy compaction theorem: KLT >= DCT >= WHT >= Haar/DFT across bit budgets
    for frac in (0.05, 0.10, 0.25):
        p_klt = psnr(cam, zonal_compact(cam, frac, use_klt=True, block_size=8))
        p_dct = psnr(cam, zonal_compact(cam, frac, basis_1d=dct_matrix(8), block_size=8))
        p_wht = psnr(cam, zonal_compact(cam, frac, basis_1d=hadamard_matrix(8), block_size=8))
        p_haar = psnr(cam, zonal_compact(cam, frac, basis_1d=haar_matrix(8), block_size=8))
        p_dft = psnr(cam, zonal_compact(cam, frac, basis_1d=dft_matrix(8), block_size=8))
        assert p_klt >= p_dct - 1e-9
        assert p_dct > p_wht
        assert p_dct > p_haar
        assert p_dct > p_dft


def test_haar_2d_fwt_multilevel_reconstruction_and_pywt_parity() -> None:
    cam = to_float64(data.camera()[:128, :128])
    energy_in = float(np.sum(cam * cam))

    # 1-level parity with pywt.dwt2 and Parseval energy conservation
    ca, (ch, cv, cd) = dwt2_haar(cam)
    ca_ref, (ch_ref, cv_ref, cd_ref) = pywt.dwt2(cam, "haar", mode="symmetric")
    for ours, ref in [(ca, ca_ref), (ch, ch_ref), (cv, cv_ref), (cd, cd_ref)]:
        assert np.allclose(ours, ref, atol=1e-12)

    energy_sub = sum(float(np.sum(s * s)) for s in (ca, ch, cv, cd))
    assert np.isclose(energy_sub, energy_in, atol=1e-10)
    assert np.allclose(idwt2_haar((ca, (ch, cv, cd)), output_shape=cam.shape), cam, atol=1e-12)

    # Multi-level 3-scale decomposition & Mallat packing + odd-dimension reconstruction
    coeffs3 = wavedec2_haar(cam, levels=3)
    ref3 = pywt.wavedec2(cam, "haar", mode="symmetric", level=3)
    assert np.allclose(coeffs3[0], ref3[0], atol=1e-12)
    assert np.allclose(waverec2_haar(coeffs3, output_shape=cam.shape), cam, atol=1e-12)

    canvas = pack_wavedec2(coeffs3, normalize_details=True)
    assert canvas.shape == cam.shape

    odd_img = cam[:73, :91]
    coeffs_odd = wavedec2_haar(odd_img, levels=3)
    assert np.allclose(
        waverec2_haar(coeffs_odd, output_shape=odd_img.shape),
        odd_img,
        atol=1e-12,
    )
