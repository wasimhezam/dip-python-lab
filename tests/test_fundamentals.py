"""Unit tests for Chapter 2 (dip.fundamentals) verified against skimage/scipy/cv2."""

import cv2
import numpy as np
from scipy import ndimage
from skimage import data, measure, transform

from dip.fundamentals import (
    connected_components,
    distance_map,
    downsample,
    quantize,
    resize_bilinear,
    resize_nearest,
)
from dip.utils import make_binary_shapes, make_zone_plate, to_float64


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
