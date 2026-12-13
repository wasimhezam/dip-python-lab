"""Unit tests for Chapter 10 (dip.segmentation) verifying Canny, Hough, Otsu, and clustering."""

import cv2
import numpy as np
from scipy import ndimage
from skimage import data
from skimage import feature as sk_feat
from skimage import filters as sk_filters
from skimage import segmentation as sk_seg
from skimage import transform as sk_tf

from dip.fundamentals import connected_components
from dip.segmentation import (
    adaptive_threshold,
    basic_global_threshold,
    canny_edge_detector,
    hough_accumulator,
    hough_lines,
    kmeans_segment,
    log_kernel,
    marr_hildreth_edges,
    otsu_threshold,
    otsu_threshold_with_variance,
    region_growing,
)
from dip.utils import to_float64


def test_canny_and_marr_hildreth_edge_invariants() -> None:
    # Constant input must produce empty edges and zero LoG kernel sum
    assert np.isclose(np.sum(log_kernel(7, 1.4)), 0.0, atol=1e-12)
    const = np.full((32, 32), 0.5, dtype=np.float64)
    assert not np.any(canny_edge_detector(const))
    assert not np.any(marr_hildreth_edges(const))

    # Solid axis-aligned box: Canny yields 1-pixel thin closed perimeter with all 4 stages
    box = np.zeros((64, 64), dtype=np.float64)
    box[16:48, 16:48] = 1.0
    stages = canny_edge_detector(box, sigma=1.0, return_stages=True)
    assert set(stages.keys()) == {
        "smoothed",
        "magnitude",
        "angle",
        "nms",
        "strong",
        "weak",
        "edges",
    }
    edges = stages["edges"]
    assert np.sum(edges[32, :]) == 2
    assert np.sum(edges[:, 32]) == 2
    _, n_comp = connected_components(edges, connectivity=8)
    assert n_comp == 1

    # Diagonal step edge exercises 45-deg / 135-deg NMS direction thinning
    rr, cc = np.indices((48, 48))
    diag_box = (rr > cc).astype(np.float64)
    diag_edges = canny_edge_detector(diag_box, sigma=1.2)
    assert np.sum(diag_edges[20, :]) in (1, 2)
    assert np.sum(diag_edges) > 25

    # Natural image comparison with Marr-Hildreth, skimage, and OpenCV Canny
    cam_u8 = data.camera()[128:256, 128:256]
    e_ours = canny_edge_detector(cam_u8, sigma=1.4)
    e_mh = marr_hildreth_edges(cam_u8, sigma=1.4)
    e_sk = sk_feat.canny(cam_u8 / 255.0, sigma=1.4)
    e_cv = cv2.Canny(cam_u8, 60, 150) > 0
    assert 0.01 < np.mean(e_ours) < 0.25
    assert 0.01 < np.mean(e_mh) < 0.35
    assert e_sk.shape == e_cv.shape == e_ours.shape


def test_hough_lines_recovers_exact_synthetic_angles_and_offsets() -> None:
    canvas = np.zeros((96, 96), dtype=bool)
    canvas[:, 25] = True  # Vertical x=25 -> rho=+25, theta=0 deg
    canvas[60, :] = True  # Horizontal y=60 -> rho=-60, theta=-90 deg
    np.fill_diagonal(canvas, True)  # x=y -> rho=0, theta=-45 deg

    peaks = hough_lines(canvas, theta_step_deg=1.0, rho_step=1.0, threshold_ratio=0.4, num_peaks=5)
    assert len(peaks) >= 3

    detected = [(rho, th) for rho, th, _ in peaks]
    # Check each planted line is matched within 2 px in rho and 2 deg in theta
    assert any(abs(rho - 25.0) <= 2.0 and abs(th - 0.0) <= 2.0 for rho, th in detected)
    assert any(abs(rho + 60.0) <= 2.0 and abs(th + 90.0) <= 2.0 for rho, th in detected)
    assert any(abs(rho - 0.0) <= 2.0 and abs(th + 45.0) <= 2.0 for rho, th in detected)

    # Check accumulator angle parity against skimage.transform.hough_line
    acc, thetas_deg, rhos = hough_accumulator(canvas, theta_step_deg=1.0, rho_step=1.0)
    sk_acc, _, _ = sk_tf.hough_line(canvas, theta=np.deg2rad(thetas_deg))
    assert acc.shape[1] == sk_acc.shape[1]
    assert np.isclose(np.max(acc), np.max(sk_acc), atol=2)


def test_otsu_global_and_adaptive_threshold_parity() -> None:
    # Bimodal separation check
    rng = np.random.default_rng(10)
    bimodal = np.full((64, 64), 0.2, dtype=np.float64)
    bimodal[16:48, 16:48] = 0.8
    noisy_bimodal = np.clip(bimodal + rng.normal(0.0, 0.04, size=bimodal.shape), 0.0, 1.0)

    t_otsu, eta = otsu_threshold_with_variance(noisy_bimodal)
    t_basic = basic_global_threshold(noisy_bimodal)
    assert abs(t_otsu - 0.5) < 0.06
    assert abs(t_basic - 0.5) < 0.06
    assert eta > 0.85

    # Otsu parity with skimage.filters.threshold_otsu on real photographs
    for img in (data.camera(), data.coins()):
        arr = to_float64(img)
        assert abs(otsu_threshold(arr) - sk_filters.threshold_otsu(arr)) <= (1.0 / 255.0 + 1e-6)

    # Under uneven ramp shading, global Otsu degrades badly while adaptive succeeds
    h, w = 128, 128
    yy, xx = np.mgrid[:h, :w]
    gt = np.zeros((h, w), dtype=bool)
    for cy, cx in ((30, 30), (30, 96), (96, 30), (96, 96)):
        gt |= ((yy - cy) ** 2 + (xx - cx) ** 2) <= 14**2
    shaded = np.clip(0.35 * gt.astype(np.float64) + 0.55 * (xx / w), 0.0, 1.0)

    global_mask = shaded > otsu_threshold(shaded)
    adap_mask = adaptive_threshold(shaded, window_size=35, method="gaussian", offset=-0.04)
    iou_global = np.sum(global_mask & gt) / np.sum(global_mask | gt)
    iou_adap = np.sum(adap_mask & gt) / np.sum(adap_mask | gt)
    assert iou_adap > 0.85
    assert iou_adap > iou_global + 0.25


def test_region_growing_kmeans_and_tier2_watershed_slic() -> None:
    # Region growing stops strictly outside boundary jump
    patch = np.full((32, 32), 0.2, dtype=np.float64)
    patch[8:24, 8:24] = 0.8
    grown_seed = region_growing(patch, seeds=[(15, 15)], threshold=0.1, reference="seed")
    grown_mean = region_growing(patch, seeds=[(15, 15)], threshold=0.1, reference="mean")
    expected = patch > 0.5
    assert np.array_equal(grown_seed, expected)
    assert np.array_equal(grown_mean, expected)

    # K-means recovers 3 distinct intensity bands accurately and supports RGB input
    tri = np.zeros((60, 60), dtype=np.float64)
    tri[20:40, :] = 0.5
    tri[40:, :] = 0.9
    labels, centers = kmeans_segment(tri, k=3, seed=42)
    assert sorted(np.round(centers.ravel(), 2).tolist()) == [0.0, 0.5, 0.9]
    assert len(np.unique(labels)) == 3

    astro = to_float64(data.astronaut()[:64, :64])
    labels_rgb, centers_rgb = kmeans_segment(astro, k=4, spatial_weight=0.25, seed=0)
    assert labels_rgb.shape == (64, 64) and centers_rgb.shape == (4, 3)

    # Marker-controlled watershed splits two touching overlapping discs cleanly
    yy, xx = np.ogrid[:64, :64]
    blobs = (((yy - 32) ** 2 + (xx - 24) ** 2) <= 13**2) | (
        ((yy - 32) ** 2 + (xx - 40) ** 2) <= 13**2
    )
    dist = ndimage.distance_transform_edt(blobs)
    markers = np.zeros_like(blobs, dtype=np.int32)
    markers[32, 22] = 1
    markers[32, 42] = 2
    ws = sk_seg.watershed(-dist, markers=markers, mask=blobs)
    assert len(np.unique(ws[blobs])) == 2

    sp = sk_seg.slic(astro, n_segments=20, compactness=10.0, start_label=0)
    assert sp.shape == (64, 64) and np.max(sp) >= 5
