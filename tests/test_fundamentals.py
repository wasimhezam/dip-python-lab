"""Unit tests for Chapter 2 (dip.fundamentals) verified against skimage/scipy/cv2."""

import cv2
import numpy as np
import pytest
from scipy import ndimage
from skimage import data, measure, transform

from dip.fundamentals import (
    affine_transform,
    average_images,
    connected_components,
    distance_map,
    downsample,
    quantize,
    resize_bicubic,
    resize_bilinear,
    resize_nearest,
    rotation_matrix,
)
from dip.utils import make_binary_shapes, make_step_edge, make_zone_plate, mse, psnr, to_float64


def test_quantize_levels_and_bounds() -> None:
    ramp = np.linspace(0.0, 1.0, 256, dtype=np.float64)[None, :]
    q4 = quantize(ramp, levels=4)
    unique_vals = np.unique(np.round(q4, 12))
    assert len(unique_vals) == 4
    assert np.allclose(unique_vals, [0.0, 1 / 3, 2 / 3, 1.0])


def test_downsample_reduces_dimensions_without_filtering() -> None:
    zp = make_zone_plate(128)
    sub = downsample(zp, 4)
    assert sub.shape == (32, 32)
    assert np.allclose(sub, zp[::4, ::4])


def test_resize_nearest_and_bilinear_match_reference_libraries() -> None:
    gray = to_float64(data.camera()[:120, :140])
    target = (75, 95)

    # Pixel-center aligned nearest-neighbor matches scikit-image order=0 (edge mode)
    our_near = resize_nearest(gray, target)
    sk_near = transform.resize(gray, target, order=0, mode="edge", anti_aliasing=False)
    assert np.allclose(our_near, sk_near, atol=1e-12)

    # Pixel-center aligned bilinear matches both OpenCV INTER_LINEAR and scikit-image order=1
    our_lin = resize_bilinear(gray, target)
    cv_lin = cv2.resize(gray, (target[1], target[0]), interpolation=cv2.INTER_LINEAR)
    sk_lin = transform.resize(gray, target, order=1, mode="edge", anti_aliasing=False)
    assert np.allclose(our_lin, cv_lin, atol=1e-12)
    assert np.allclose(our_lin, sk_lin, atol=1e-12)

    rgb = to_float64(data.astronaut()[:96, :96])
    our_rgb = resize_bilinear(rgb, (64, 80))
    sk_rgb = transform.resize(rgb, (64, 80, 3), order=1, mode="edge", anti_aliasing=False)
    assert np.allclose(our_rgb, sk_rgb, atol=1e-12)


def test_resize_bicubic_invariants_and_smooth_reconstruction() -> None:
    const_gray = np.full((24, 30), 0.42, dtype=np.float64)
    assert np.allclose(resize_bicubic(const_gray, (40, 50)), 0.42, atol=1e-12)

    rgb = to_float64(data.astronaut()[:64, :64])
    out_rgb = resize_bicubic(rgb, (96, 96), clip=True)
    assert out_rgb.shape == (96, 96, 3)
    assert 0.0 <= out_rgb.min() and out_rgb.max() <= 1.0

    # Smooth-image upsampling after downsampling outperforms nearest-neighbor
    cam = to_float64(data.camera()[:256, :256])
    small = downsample(cam, 2)
    up_near = resize_nearest(small, cam.shape)
    up_bicubic = resize_bicubic(small, cam.shape, clip=True)
    assert psnr(cam, up_bicubic) > psnr(cam, up_near)


def test_affine_transform_inverse_mapping_and_scipy_parity() -> None:
    gray = to_float64(data.camera()[:128, :128])
    assert np.allclose(affine_transform(gray, np.eye(3)), gray, atol=1e-12)

    rot = rotation_matrix(25.0, center=(64.0, 64.0))
    trans = np.array([[1.0, 0.0, 4.5], [0.0, 1.0, -3.25], [0.0, 0.0, 1.0]])
    mat = trans @ rot
    inv_mat = np.linalg.inv(mat)

    our_warp = affine_transform(gray, mat, fill_value=0.0)
    scipy_warp = ndimage.affine_transform(
        gray, inv_mat[:2, :2], offset=inv_mat[:2, 2], order=1, mode="constant", cval=0.0
    )
    # Interior pixels match scipy.ndimage.affine_transform(order=1) exactly
    assert np.allclose(our_warp[25:-25, 25:-25], scipy_warp[25:-25, 25:-25], atol=1e-12)

    # Rotating a solid bright square produces zero interior holes (inverse mapping guarantee)
    solid = np.ones((64, 64), dtype=np.float64)
    rotated_solid = affine_transform(solid, rotation_matrix(37.0, center=(32.0, 32.0)))
    assert np.allclose(rotated_solid[24:40, 24:40], 1.0, atol=1e-12)

    with pytest.raises(ValueError, match="invertible"):
        affine_transform(gray, np.zeros((3, 3)))


def test_average_images_reduces_noise_variance_by_factor_k() -> None:
    clean = make_step_edge(128, low=0.25, high=0.75)
    rng = np.random.default_rng(123)
    sigma = 0.1
    k = 16
    noisy_frames = [clean + rng.normal(0.0, sigma, size=clean.shape) for _ in range(k)]

    avg = average_images(noisy_frames)
    single_mse = mse(clean, noisy_frames[0])
    avg_mse = mse(clean, avg)
    assert avg_mse < single_mse / 10.0
    assert abs(avg_mse - (sigma**2) / k) < 2e-4

    with pytest.raises(ValueError, match="at least one frame"):
        average_images([])
    with pytest.raises(ValueError, match="share shape"):
        average_images([np.zeros((8, 8)), np.zeros((8, 9))])


def test_connected_components_4_vs_8_matches_skimage() -> None:
    mask = make_binary_shapes(48)

    labels4, count4 = connected_components(mask, connectivity=4)
    sk_labels4, sk_count4 = measure.label(mask, connectivity=1, return_num=True)
    assert count4 == sk_count4 == 4
    assert np.array_equal(labels4 > 0, mask)
    assert np.array_equal(labels4, sk_labels4)

    labels8, count8 = connected_components(mask, connectivity=8)
    sk_labels8, sk_count8 = measure.label(mask, connectivity=2, return_num=True)
    assert count8 == sk_count8 == 3
    assert np.array_equal(labels8, sk_labels8)


def test_distance_map_ordering_and_euclidean_parity() -> None:
    shape = (25, 31)
    center = (12, 15)
    d4 = distance_map(shape, center, metric="cityblock")
    d8 = distance_map(shape, center, metric="chessboard")
    de = distance_map(shape, center, metric="euclidean")

    # D8 <= De <= D4 everywhere on a discrete lattice
    assert np.all(d8 <= de + 1e-12)
    assert np.all(de <= d4 + 1e-12)

    grid = np.ones(shape, dtype=bool)
    grid[center] = False
    scipy_edt = ndimage.distance_transform_edt(grid)
    assert np.allclose(de, scipy_edt, atol=1e-12)
