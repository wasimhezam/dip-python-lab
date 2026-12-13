"""Unit tests for dip.utils (dtype contracts, distortion metrics, synthetic phantoms)."""

import math

import numpy as np
import pytest

from dip.utils import (
    make_binary_shapes,
    make_step_edge,
    make_zone_plate,
    mse,
    psnr,
    to_float64,
    to_uint8,
)


def test_to_float64_and_to_uint8_roundtrip() -> None:
    arr = np.array([[0, 128, 255], [10, 200, 42]], dtype=np.uint8)
    f = to_float64(arr)
    assert f.dtype == np.float64
    assert np.isclose(f[0, 0], 0.0)
    assert np.isclose(f[0, 2], 1.0)
    assert np.array_equal(to_uint8(f), arr)


def test_to_float64_scales_uint16_to_unit_interval() -> None:
    arr = np.array([[0, 65535]], dtype=np.uint16)
    f = to_float64(arr)
    assert np.allclose(f, [[0.0, 1.0]])


def test_to_uint8_clips_out_of_range_floats() -> None:
    arr = np.array([[-0.5, 0.5, 1.5]], dtype=np.float64)
    u8 = to_uint8(arr)
    assert u8.dtype == np.uint8
    assert np.array_equal(u8, np.array([[0, 128, 255]], dtype=np.uint8))


def test_mse_and_psnr_invariants() -> None:
    img = make_step_edge(32)
    assert mse(img, img) == 0.0
    assert math.isinf(psnr(img, img))

    noisy = img + 0.1
    assert np.isclose(mse(img, noisy), 0.01)
    assert np.isclose(psnr(img, noisy, data_range=1.0), 20.0)


def test_mse_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="Shape mismatch"):
        mse(np.zeros((4, 4)), np.zeros((4, 5)))


def test_synthetic_phantoms_bounds_and_shapes() -> None:
    zp = make_zone_plate(64)
    assert zp.shape == (64, 64)
    assert 0.0 <= zp.min() and zp.max() <= 1.0

    edge = make_step_edge(32)
    assert edge.shape == (32, 32)
    assert np.allclose(edge[:, :16], 0.2)
    assert np.allclose(edge[:, 16:], 0.8)

    b = make_binary_shapes(48)
    assert b.dtype == bool and b.shape == (48, 48)
