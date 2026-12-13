"""Unit tests for Chapter 3 (dip.spatial) verified against SciPy, OpenCV, and scikit-image."""

import cv2
import numpy as np
import pytest
from scipy import ndimage, signal
from skimage import data

from dip.spatial import (
    bit_plane_slice,
    combine_spatial_enhancement,
    contrast_stretch,
    convolve2d,
    convolve2d_separable,
    correlate2d,
    dog_bandpass_kernel,
    gamma_transform,
    gaussian_kernel,
    histogram_equalize,
    histogram_match,
    is_separable,
    laplacian_kernel,
    local_histogram_equalize,
    local_statistics_enhance,
    log_transform,
    negative,
    order_statistic_filter,
    reconstruct_from_bit_planes,
    separate_kernel,
    sobel_gradients,
    unsharp_mask,
)
from dip.utils import make_step_edge, psnr, to_float64, to_uint8


def test_intensity_transforms_invariants() -> None:
    img = to_float64(data.camera()[:64, :64])
    assert np.allclose(negative(negative(img)), img)
    assert np.allclose(gamma_transform(img, gamma=1.0), img)
    assert np.allclose(log_transform(np.zeros_like(img)), 0.0)


def test_contrast_stretch_identity_and_threshold_limit() -> None:
    img = to_float64(data.camera()[:64, :64])
    assert np.allclose(contrast_stretch(img, 0.25, 0.25, 0.75, 0.75), img, atol=1e-12)

    ramp = np.array([[0.1, 0.4, 0.5, 0.8]], dtype=np.float64)
    thresh = contrast_stretch(ramp, 0.5, 0.0, 0.5, 1.0)
    assert np.array_equal(thresh, np.array([[0.0, 0.0, 1.0, 1.0]]))

    with pytest.raises(ValueError, match="r1 <= r2"):
        contrast_stretch(ramp, 0.7, 0.2, 0.3, 0.8)


def test_bit_plane_slicing_and_lossless_reconstruction() -> None:
    img = to_float64(data.camera()[:64, :64])
    quantized_ref = to_float64(to_uint8(img))
    planes = bit_plane_slice(img)
    assert planes.shape == (8, 64, 64)
    assert set(np.unique(planes)).issubset({0, 1})

    full_rec = reconstruct_from_bit_planes(planes)
    assert np.allclose(full_rec, quantized_ref, atol=1e-12)

    msb_rec = reconstruct_from_bit_planes(planes, bits=range(4, 8))
    lsb_rec = reconstruct_from_bit_planes(planes, bits=range(4))
    assert psnr(quantized_ref, msb_rec) > psnr(quantized_ref, lsb_rec)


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


def test_local_histogram_and_local_statistics_enhance_dark_features() -> None:
    # Bright frame with a low-contrast pattern hidden in a dark 32x32 square
    img = np.full((96, 96), 0.85, dtype=np.float64)
    rr, cc = np.indices((32, 32))
    dark_patch = 0.04 + 0.03 * ((rr + cc) % 2)
    img[32:64, 32:64] = dark_patch

    glob_eq = histogram_equalize(img)
    loc_eq = local_histogram_equalize(img, window_size=15)
    assert loc_eq[36:60, 36:60].std() > glob_eq[36:60, 36:60].std()

    loc_stat = local_statistics_enhance(img, window_size=3, k1=0.25, k3=0.1, c=5.0)
    assert loc_stat[40:56, 40:56].mean() > img[40:56, 40:56].mean()
    assert np.isclose(loc_stat[5, 5], img[5, 5])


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


def test_order_statistic_filters_match_scipy_and_beat_gaussian_on_impulse_noise() -> None:
    img = to_float64(data.camera()[:96, :96])

    # np.pad(..., mode="reflect") corresponds to scipy.ndimage mode="mirror"
    assert np.allclose(
        order_statistic_filter(img, 3, stat="median", padding="reflect"),
        ndimage.median_filter(img, size=3, mode="mirror"),
        atol=1e-12,
    )
    assert np.allclose(
        order_statistic_filter(img, 3, stat="min", padding="reflect"),
        ndimage.minimum_filter(img, size=3, mode="mirror"),
        atol=1e-12,
    )
    assert np.allclose(
        order_statistic_filter(img, 3, stat="max", padding="reflect"),
        ndimage.maximum_filter(img, size=3, mode="mirror"),
        atol=1e-12,
    )
    assert np.allclose(
        order_statistic_filter(img, 3, stat="median", padding="replicate"),
        ndimage.median_filter(img, size=3, mode="nearest"),
        atol=1e-12,
    )

    # Salt-and-pepper noise test: median preserves edges & removes spikes far better than Gaussian
    rng = np.random.default_rng(7)
    noisy = img.copy()
    p = rng.random(img.shape)
    noisy[p < 0.05] = 0.0
    noisy[p > 0.95] = 1.0

    med_restored = order_statistic_filter(noisy, 3, stat="median")
    gauss_restored = convolve2d_separable(noisy, gaussian_kernel(3, sigma=1.0), padding="reflect")
    assert psnr(img, med_restored) > psnr(img, gauss_restored)


def test_dog_bandpass_and_combined_spatial_enhancement() -> None:
    dog = dog_bandpass_kernel(11, sigma_low=1.0, sigma_high=2.5)
    assert np.isclose(dog.sum(), 0.0, atol=1e-12)
    const = np.full((32, 32), 0.35, dtype=np.float64)
    assert np.allclose(convolve2d(const, dog, padding="reflect"), 0.0, atol=1e-12)

    with pytest.raises(ValueError, match="sigma_low < sigma_high"):
        dog_bandpass_kernel(9, sigma_low=2.0, sigma_high=1.0)

    # Combined pipeline reduces flat-region Laplacian noise relative to unmasked Laplacian
    rng = np.random.default_rng(99)
    edge = make_step_edge(64, low=0.2, high=0.7) + rng.normal(0.0, 0.015, size=(64, 64))
    edge = np.clip(edge, 0.0, 1.0)
    stages = combine_spatial_enhancement(edge, gamma=0.5, smooth_size=5)
    expected_keys = {
        "original",
        "laplacian",
        "laplacian_sharpened",
        "sobel",
        "smoothed_sobel",
        "masked_laplacian",
        "sharpened",
        "final",
    }
    assert set(stages.keys()) == expected_keys
    assert stages["masked_laplacian"][:, :16].std() < stages["laplacian"][:, :16].std()


def test_sobel_and_unsharp_behavior_on_step_edge() -> None:
    edge = make_step_edge(64, low=0.2, high=0.8)
    gx, gy, mag = sobel_gradients(edge, padding="replicate")
    assert np.allclose(gy, 0.0)
    assert gx[:, 32].mean() > 0.0
    assert mag[:, 31:33].max() > 0.0

    # Constant image remains unchanged under unsharp / highboost filtering
    const = np.full((32, 32), 0.35, dtype=np.float64)
    assert np.allclose(unsharp_mask(const, k=2.0), const, atol=1e-12)
