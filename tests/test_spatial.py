"""Unit tests for Chapter 3 (dip.spatial) verified against SciPy, OpenCV, and scikit-image."""

import cv2
import numpy as np
import pytest
from scipy import ndimage, signal
from skimage import data

from dip.spatial import (
    convolve2d,
    convolve2d_separable,
    correlate2d,
    gamma_transform,
    gaussian_kernel,
    histogram_equalize,
    histogram_match,
    is_separable,
    laplacian_kernel,
    log_transform,
    negative,
    separate_kernel,
    sobel_gradients,
    unsharp_mask,
)
from dip.utils import make_step_edge, to_float64


def test_intensity_transforms_invariants() -> None:
    img = to_float64(data.camera()[:64, :64])
    assert np.allclose(negative(negative(img)), img)
    assert np.allclose(gamma_transform(img, gamma=1.0), img)
    assert np.allclose(log_transform(np.zeros_like(img)), 0.0)


def test_histogram_equalization_increases_spread_and_handles_constant() -> None:
    low_contrast = 0.4 + 0.1 * to_float64(data.camera()[:128, :128])
    eq = histogram_equalize(low_contrast)
    assert eq.std() > low_contrast.std()
    assert 0.0 <= eq.min() and eq.max() <= 1.0

    # Constant image should not produce NaNs
    const = np.full((16, 16), 0.5, dtype=np.float64)
    eq_const = histogram_equalize(const)
    assert np.all(np.isfinite(eq_const))


def test_histogram_match_aligns_distribution_toward_reference() -> None:
    rng = np.random.default_rng(42)
    dark = np.clip(rng.normal(loc=0.25, scale=0.05, size=(128, 128)), 0.0, 1.0)
    bright = np.clip(rng.normal(loc=0.75, scale=0.08, size=(128, 128)), 0.0, 1.0)
    matched = histogram_match(dark, bright)
    assert abs(matched.mean() - bright.mean()) < abs(dark.mean() - bright.mean())


def test_correlate2d_and_convolve2d_match_scipy_and_opencv() -> None:
    img = to_float64(data.camera()[:64, :64])
    asym_kernel = np.array([[1.0, 2.0, 0.0], [-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]])

    # Zero-padded convolution parity with scipy.signal.convolve2d
    our_conv = convolve2d(img, asym_kernel, padding="zero")
    ref_conv = signal.convolve2d(img, asym_kernel, mode="same", boundary="fill", fillvalue=0.0)
    assert np.allclose(our_conv, ref_conv, atol=1e-12)

    # Zero-padded correlation parity with scipy.ndimage.correlate
    our_corr = correlate2d(img, asym_kernel, padding="zero")
    ref_corr = ndimage.correlate(img, asym_kernel, mode="constant", cval=0.0)
    assert np.allclose(our_corr, ref_corr, atol=1e-12)

    # Replicate-padded correlation parity with cv2.filter2D
    our_corr_rep = correlate2d(img, asym_kernel, padding="replicate")
    cv_corr_rep = cv2.filter2D(
        img, ddepth=cv2.CV_64F, kernel=asym_kernel, borderType=cv2.BORDER_REPLICATE
    )
    assert np.allclose(our_corr_rep, cv_corr_rep, atol=1e-12)


def test_separable_svd_decomposition_and_convolution_equivalence() -> None:
    gk = gaussian_kernel(size=7, sigma=1.4)
    assert np.isclose(gk.sum(), 1.0)
    assert is_separable(gk)

    col_vec, row_vec = separate_kernel(gk)
    assert np.allclose(np.outer(col_vec, row_vec), gk, atol=1e-12)

    img = to_float64(data.camera()[:64, :64])
    full = convolve2d(img, gk, padding="reflect")
    sep = convolve2d_separable(img, gk, padding="reflect")
    assert np.allclose(full, sep, atol=1e-12)

    lap = laplacian_kernel(diagonal=True)
    assert not is_separable(lap)
    with pytest.raises(ValueError, match="not separable"):
        separate_kernel(lap)


def test_sobel_and_unsharp_behavior_on_step_edge() -> None:
    edge = make_step_edge(64, low=0.2, high=0.8)
    gx, gy, mag = sobel_gradients(edge, padding="replicate")
    assert np.allclose(gy, 0.0)
    assert gx[:, 32].mean() > 0.0
    assert mag[:, 31:33].max() > 0.0

    # Constant image remains unchanged under unsharp / highboost filtering
    const = np.full((32, 32), 0.35, dtype=np.float64)
    assert np.allclose(unsharp_mask(const, k=2.0), const, atol=1e-12)
