"""Unit tests for Chapter 9 (dip.morphology) verifying algebraic laws and skimage parity."""

import numpy as np
from scipy import ndimage
from skimage import data
from skimage import morphology as sk_morph
from skimage import segmentation as sk_seg

from dip.morphology import (
    binary_close,
    binary_dilate,
    binary_erode,
    binary_open,
    black_top_hat,
    clear_border,
    cross_se,
    diamond_se,
    disk_se,
    extract_boundary,
    fill_holes,
    geodesic_dilate,
    geodesic_erode,
    grayscale_close,
    grayscale_dilate,
    grayscale_erode,
    grayscale_open,
    hit_or_miss,
    morphological_gradient,
    morphological_reconstruction,
    morphological_skeleton,
    reconstruct_from_skeleton,
    square_se,
    white_top_hat,
)
from dip.utils import make_binary_shapes, to_float64


def test_binary_morphology_algebraic_laws_duality_and_skimage_parity() -> None:
    assert np.array_equal(disk_se(2), sk_morph.disk(2, dtype=bool))
    assert np.array_equal(diamond_se(2), sk_morph.diamond(2, dtype=bool))

    rng = np.random.default_rng(11)
    raw = rng.uniform(0.0, 1.0, size=(24, 24)) > 0.45
    # Interior foreground mask ensures boundary effects do not obscure set inclusion
    interior = np.zeros((28, 28), dtype=bool)
    interior[2:-2, 2:-2] = raw

    asym_se = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=bool)
    for se in (square_se(3), cross_se(3), disk_se(2), asym_se):
        # Symmetric padding preserves exact erosion-dilation complement duality globally
        er = binary_erode(raw, se, border="symmetric")
        di = binary_dilate(raw, se, border="symmetric")
        op = binary_open(raw, se, border="symmetric")
        cl = binary_close(raw, se, border="symmetric")

        assert np.array_equal(er, sk_morph.erosion(raw, se))
        assert np.array_equal(di, sk_morph.dilation(raw, se[::-1, ::-1]))
        assert np.array_equal(op, sk_morph.opening(raw, se))
        assert np.array_equal(
            binary_close(raw, se[::-1, ::-1], border="symmetric"), sk_morph.closing(raw, se)
        )
        assert np.array_equal(~di, binary_erode(~raw, se[::-1, ::-1], border="symmetric"))
        assert np.array_equal(~cl, binary_open(~raw, se[::-1, ::-1], border="symmetric"))

        # Opening anti-extensivity, closing extensivity, and idempotence on zero-padded interior
        op_int = binary_open(interior, se, border="zero")
        cl_int = binary_close(interior, se, border="zero")
        assert np.all(op_int <= interior)
        assert np.all(interior <= cl_int)
        assert np.array_equal(binary_open(op_int, se, border="zero"), op_int)
        assert np.array_equal(binary_close(cl_int, se, border="zero"), cl_int)


def test_hit_or_miss_boundary_and_lantuejoul_skeleton() -> None:
    # Isolated foreground pixel and corner template matching
    img = make_binary_shapes(32)
    img[28, 6] = True  # isolated foreground pixel away from rectangles and diagonals
    iso_tmpl = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=int)
    hits = hit_or_miss(img, iso_tmpl)
    assert hits[28, 6]
    assert np.sum(hits) == 1

    # Boundary extraction around a solid rectangle gives 1-pixel perimeter
    rect = np.zeros((16, 16), dtype=bool)
    rect[4:12, 4:12] = True
    bnd = extract_boundary(rect, square_se(3))
    assert np.sum(bnd) == 28
    assert not np.any(bnd[5:11, 5:11])

    # Lantuejoul morphological skeleton reconstructs original set A exactly
    skel, subsets = morphological_skeleton(rect, square_se(3))
    assert np.sum(skel) < np.sum(rect)
    assert np.array_equal(reconstruct_from_skeleton(subsets, square_se(3)), rect)


def test_geodesic_reconstruction_hole_fill_and_clear_border_parity() -> None:
    # Image with edge-touching bars AND enclosed hollow square
    mask = np.zeros((24, 24), dtype=bool)
    mask[0:6, 2:6] = True  # touches top border
    mask[10:20, 10:20] = True
    mask[13:17, 13:17] = False  # enclosed hole

    filled = fill_holes(mask)
    assert np.array_equal(filled, ndimage.binary_fill_holes(mask))
    assert np.all(filled[13:17, 13:17])

    cleared = clear_border(mask)
    assert np.array_equal(cleared, sk_seg.clear_border(mask))
    assert not np.any(cleared[0:6, 2:6])
    assert np.any(cleared[10:20, 10:20])

    # Geodesic single-step bounds and grayscale reconstruction parity against skimage
    coins = to_float64(data.coins()[:96, :96])
    marker_d = coins * 0.6
    marker_e = np.minimum(coins + 0.3, 1.0)
    assert np.all(geodesic_dilate(marker_d, coins) <= coins)
    assert np.all(geodesic_erode(marker_e, coins) >= coins)

    rec_d = morphological_reconstruction(marker_d, coins, method="dilation")
    rec_e = morphological_reconstruction(marker_e, coins, method="erosion")
    sk_rec_d = sk_morph.reconstruction(marker_d, coins, method="dilation", footprint=square_se(3))
    sk_rec_e = sk_morph.reconstruction(marker_e, coins, method="erosion", footprint=square_se(3))
    assert np.allclose(rec_d, sk_rec_d, atol=1e-12)
    assert np.allclose(rec_e, sk_rec_e, atol=1e-12)


def test_grayscale_morphology_top_hat_and_skimage_parity() -> None:
    coins = to_float64(data.coins()[:128, :128])
    se = disk_se(4)

    er = grayscale_erode(coins, se)
    di = grayscale_dilate(coins, se)
    op = grayscale_open(coins, se)
    cl = grayscale_close(coins, se)
    wth = white_top_hat(coins, se)
    bth = black_top_hat(coins, se)
    grad = morphological_gradient(coins, square_se(3))

    assert np.allclose(er, sk_morph.erosion(coins, se), atol=1e-12)
    assert np.allclose(di, sk_morph.dilation(coins, se), atol=1e-12)
    assert np.allclose(op, sk_morph.opening(coins, se), atol=1e-12)
    assert np.allclose(cl, sk_morph.closing(coins, se), atol=1e-12)
    assert np.allclose(wth, sk_morph.white_tophat(coins, se), atol=1e-12)
    assert np.allclose(bth, sk_morph.black_tophat(coins, se), atol=1e-12)
    assert np.all(grad >= -1e-12) and np.all(wth >= -1e-12) and np.all(bth >= -1e-12)
