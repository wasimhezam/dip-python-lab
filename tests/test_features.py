"""Invariant and library-parity tests for Chapter 11 (dip.features)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from skimage import data, draw
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import moments_central, moments_hu, moments_normalized
from sklearn.decomposition import PCA

from dip.features import (
    chain_first_difference,
    dog_scale_space_keypoints,
    fourier_descriptors,
    freeman_chain_code,
    glcm_features,
    glcm_matrix,
    harris_corners,
    hu_moments,
    log_hu_moments,
    pca_fit_transform,
    pca_reconstruct,
    reconstruct_from_fourier,
    region_descriptors,
    shape_number,
    trace_boundary,
)
from dip.utils import make_step_edge


def _asymmetric_gaussian_phantom(
    size: int = 160,
    *,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    shift_rc: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Render an asymmetric continuous multi-Gaussian blob for clean invariance tests."""
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    cy = size / 2.0 + shift_rc[0]
    cx = size / 2.0 + shift_rc[1]
    dy = (yy - cy) / scale
    dx = (xx - cx) / scale

    theta = np.deg2rad(angle_deg)
    u = np.cos(theta) * dy - np.sin(theta) * dx
    v = np.sin(theta) * dy + np.cos(theta) * dx

    blobs = [
        (1.0, 0.0, 0.0, 12.0, 6.0),
        (0.7, 14.0, -8.0, 7.0, 7.0),
        (0.5, -10.0, 14.0, 5.5, 9.0),
        (0.35, -16.0, -12.0, 4.5, 4.5),
    ]
    out = np.zeros((size, size), dtype=np.float64)
    for amp, u0, v0, su, sv in blobs:
        out += amp * np.exp(-0.5 * (((u - u0) / su) ** 2 + ((v - v0) / sv) ** 2))
    return out / np.max(out)


def test_boundary_chain_code_and_shape_number_rotation_invariance() -> None:
    """Moore contour, Freeman chain, first difference, and 90-deg rotation shape number."""
    mask = np.zeros((32, 32), dtype=bool)
    mask[6:22, 8:16] = True
    mask[14:22, 8:24] = True

    contour = trace_boundary(mask)
    assert contour.ndim == 2 and contour.shape[1] == 2
    assert np.all(mask[contour[:, 0], contour[:, 1]])
    # Every consecutive step is 8-connected and closed back to start
    code = freeman_chain_code(contour)
    assert np.all((code >= 0) & (code <= 7))
    diffs = np.roll(contour, -1, axis=0) - contour
    assert np.sum(diffs, axis=0).tolist() == [0, 0]

    # Shape number must be invariant to 90-deg rotation and arbitrary start-point roll
    sn_orig = shape_number(code)
    sn_rolled = shape_number(np.roll(code, 7))
    np.testing.assert_array_equal(sn_orig, sn_rolled)

    contour_rot = trace_boundary(np.rot90(mask))
    sn_rot90 = shape_number(freeman_chain_code(contour_rot))
    np.testing.assert_array_equal(sn_orig, sn_rot90)

    # Empty mask raises clean ValueError
    with pytest.raises(ValueError, match="empty"):
        trace_boundary(np.zeros((8, 8), dtype=bool))
    assert chain_first_difference(code).shape == code.shape


def test_fourier_descriptors_normalization_and_harmonic_reconstruction() -> None:
    """Normalized FD resists similarity transforms; low harmonics smoothly approximate shape."""
    t = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    r = 64.0 + 22.0 * np.sin(t) + 6.0 * np.sin(3.0 * t)
    c = 64.0 + 30.0 * np.cos(t) + 5.0 * np.cos(2.0 * t)
    contour = np.column_stack([r, c])

    desc = fourier_descriptors(contour, normalize=False)
    full_rec = reconstruct_from_fourier(desc)
    np.testing.assert_allclose(full_rec, contour, atol=1e-10)

    err_4 = float(
        np.sqrt(np.mean((reconstruct_from_fourier(desc, num_harmonics=4) - contour) ** 2))
    )
    err_16 = float(
        np.sqrt(np.mean((reconstruct_from_fourier(desc, num_harmonics=16) - contour) ** 2))
    )
    err_full = float(np.sqrt(np.mean((full_rec - contour) ** 2)))
    assert err_4 > err_16 > err_full
    assert err_full < 1e-10

    # Translate, uniformly scale, rotate by 37 deg, and roll start point by 29 samples
    z = c + 1j * r
    z_tx = (z * 2.3) * np.exp(1j * np.deg2rad(37.0)) + (45.0 - 30.0j)
    contour_tx = np.roll(np.column_stack([np.imag(z_tx), np.real(z_tx)]), 29, axis=0)

    fd_base = fourier_descriptors(contour, normalize=True)
    fd_tx = fourier_descriptors(contour_tx, normalize=True)
    np.testing.assert_allclose(fd_base, fd_tx, atol=1e-10)


def test_region_descriptors_geometry_and_euler_number() -> None:
    """Region circularity, eccentricity, and Euler number distinguish disc, ring, and bar."""
    disc = np.zeros((64, 64), dtype=bool)
    rr, cc = draw.disk((32, 32), 20, shape=disc.shape)
    disc[rr, cc] = True

    ring = disc.copy()
    rr_in, cc_in = draw.disk((32, 32), 7, shape=ring.shape)
    ring[rr_in, cc_in] = False

    bar = np.zeros((64, 64), dtype=bool)
    bar[28:35, 8:56] = True

    d_disc = region_descriptors(disc)
    d_ring = region_descriptors(ring)
    d_bar = region_descriptors(bar)

    assert d_disc["circularity"] > 0.85
    assert d_disc["eccentricity"] < 0.15
    assert d_disc["euler_number"] == 1.0

    assert d_ring["euler_number"] == 0.0
    assert d_ring["area"] < d_disc["area"]

    assert d_bar["eccentricity"] > 0.95
    assert d_bar["circularity"] < 0.6


def test_hu_moments_parity_and_similarity_invariance() -> None:
    """Hu 7 moments match skimage parity and remain invariant under rot90, rotation, and scale."""
    base = _asymmetric_gaussian_phantom(160)
    mu_sk = moments_central(base, order=3)
    hu_sk = moments_hu(moments_normalized(mu_sk))
    hu_ours = hu_moments(base)
    np.testing.assert_allclose(hu_ours, hu_sk, atol=1e-12)

    # Discrete 90-degree rotation invariance (exact grid permutation)
    np.testing.assert_allclose(hu_moments(np.rot90(base)), hu_ours, atol=1e-11)

    # Continuous rotation + scale + translation similarity check via log-modulus
    rot_scaled = _asymmetric_gaussian_phantom(160, angle_deg=42.0, scale=1.4, shift_rc=(5.3, -4.1))
    log_base = log_hu_moments(base)
    log_rs = log_hu_moments(rot_scaled)
    np.testing.assert_allclose(log_rs, log_base, atol=0.05)

    # Reflection flips sign of 7th moment (skew invariant) while keeping magnitudes of 1..6
    hu_flip = hu_moments(np.fliplr(base))
    np.testing.assert_allclose(hu_flip[:6], hu_ours[:6], atol=1e-11)
    assert np.sign(hu_flip[6]) == -np.sign(hu_ours[6])


def test_glcm_matrix_and_features_parity_with_skimage() -> None:
    """GLCM co-occurrence counts and all 6 Haralick properties match scikit-image."""
    rng = np.random.default_rng(11)
    img_q = rng.integers(0, 16, size=(48, 48), dtype=np.uint8)
    angles_deg = (0.0, 45.0, 90.0, 135.0)
    angles_rad = [np.deg2rad(a) for a in angles_deg]

    glcm_ours = glcm_matrix(
        img_q, distances=(1, 2), angles_deg=angles_deg, levels=16, symmetric=True, normed=True
    )
    glcm_sk = graycomatrix(
        img_q, distances=[1, 2], angles=angles_rad, levels=16, symmetric=True, normed=True
    )
    np.testing.assert_allclose(glcm_ours, glcm_sk, atol=1e-12)

    glcm_asym_ours = glcm_matrix(
        img_q, distances=(1,), angles_deg=angles_deg, levels=16, symmetric=False, normed=False
    )
    glcm_asym_sk = graycomatrix(
        img_q, distances=[1], angles=angles_rad, levels=16, symmetric=False, normed=False
    )
    np.testing.assert_allclose(glcm_asym_ours, glcm_asym_sk, atol=1e-12)

    props_ours = glcm_features(glcm_ours)
    for name in ("contrast", "dissimilarity", "homogeneity", "energy", "ASM", "correlation"):
        np.testing.assert_allclose(props_ours[name], graycoprops(glcm_sk, name), atol=1e-12)

    # Also confirm float [0, 1] input auto-quantizes cleanly and sums to 1 per (dist, angle)
    glcm_f = glcm_matrix(img_q.astype(np.float64) / 15.0, distances=(1,), angles_deg=(0.0,))
    np.testing.assert_allclose(np.sum(glcm_f[:, :, 0, 0]), 1.0, atol=1e-12)


def test_pca_fit_transform_and_reconstruction_parity_with_sklearn() -> None:
    """PCA explained variances match sklearn and full subspace recovers input exactly."""
    rng = np.random.default_rng(42)
    latent = rng.normal(size=(120, 4))
    mixing = rng.normal(size=(4, 12))
    samples = latent @ mixing + 0.05 * rng.normal(size=(120, 12))

    proj, comps, mu, evar = pca_fit_transform(samples, n_components=4)
    sk_pca = PCA(n_components=4).fit(samples)

    np.testing.assert_allclose(evar, sk_pca.explained_variance_, atol=1e-10)
    rec_ours = pca_reconstruct(proj, comps, mu)
    rec_sk = sk_pca.inverse_transform(sk_pca.transform(samples))
    np.testing.assert_allclose(rec_ours, rec_sk, atol=1e-10)

    proj_all, comps_all, mu_all, _ = pca_fit_transform(samples, n_components=None)
    np.testing.assert_allclose(pca_reconstruct(proj_all, comps_all, mu_all), samples, atol=1e-12)


def test_harris_corners_detects_vertices_and_suppresses_edges() -> None:
    """Harris corner detector localizes square vertices and gives negative straight-edge R."""
    flat = np.full((32, 32), 0.5)
    r_flat, peaks_flat = harris_corners(flat)
    assert peaks_flat.shape == (0, 2)
    np.testing.assert_allclose(r_flat, 0.0, atol=1e-12)

    # Pure step edge must have no positive corners (lambda_1 > 0, lambda_2 == 0 => R < 0)
    edge_img = make_step_edge(48)
    _, peaks_edge = harris_corners(edge_img, threshold_ratio=0.05)
    assert len(peaks_edge) == 0

    # White square corners near (20, 20), (20, 59), (59, 20), (59, 59)
    square = np.zeros((80, 80), dtype=np.float64)
    square[20:60, 20:60] = 1.0
    resp, peaks = harris_corners(square, sigma=1.5, threshold_ratio=0.1, min_distance=10)
    assert len(peaks) == 4
    expected_corners = np.array([[20, 20], [20, 59], [59, 20], [59, 59]])
    for corner in expected_corners:
        dists = np.linalg.norm(peaks - corner[None, :], axis=1)
        assert float(np.min(dists)) <= 2.5
    # Midpoint of straight edge has strictly negative Harris response
    assert resp[40, 20] < 0.0
    assert resp[20, 40] < 0.0


def test_dog_scale_space_and_opencv_sift_ransac_matching() -> None:
    """DoG localizes synthetic blob extrema and OpenCV SIFT+RANSAC aligns rotated camera."""
    yy, xx = np.mgrid[:64, :64].astype(np.float64)
    blob_img = np.exp(-((yy - 24.0) ** 2 + (xx - 24.0) ** 2) / (2.0 * 1.8**2)) - 0.8 * np.exp(
        -((yy - 44.0) ** 2 + (xx - 44.0) ** 2) / (2.0 * 2.5**2)
    )
    kps = dog_scale_space_keypoints(blob_img, contrast_thresh=0.01)
    assert kps.ndim == 2 and kps.shape[1] == 3 and len(kps) >= 2
    d1 = np.min(np.hypot(kps[:, 0] - 24.0, kps[:, 1] - 24.0))
    d2 = np.min(np.hypot(kps[:, 0] - 44.0, kps[:, 1] - 44.0))
    assert d1 <= 1.5 and d2 <= 1.5

    # OpenCV SIFT + BFMatcher + RANSAC affine/homography check on rotated+scaled camera()
    cam = data.camera()[::2, ::2].copy()
    h, w = cam.shape
    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle=18.0, scale=0.88)
    cam_warped = cv2.warpAffine(cam, rot_mat, (w, h), borderMode=cv2.BORDER_REFLECT)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(cam, None)
    kp2, des2 = sift.detectAndCompute(cam_warped, None)
    assert des1 is not None and des2 is not None

    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    assert len(good) >= 25

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
    assert homography is not None and mask is not None
    assert int(np.sum(mask)) >= 20

    # Verify recovered homography matches true similarity warp on interior points
    pts_in = np.array([[[64.0, 64.0]], [[192.0, 64.0]], [[128.0, 192.0]]], dtype=np.float32)
    pred_out = cv2.perspectiveTransform(pts_in, homography)[:, 0, :]
    true_out = (rot_mat[:, :2] @ pts_in[:, 0, :].T + rot_mat[:, 2:3]).T
    np.testing.assert_allclose(pred_out, true_out, atol=2.5)
