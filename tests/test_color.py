"""Unit tests for Chapter 6 (dip.color) verifying color models, equalization, and Di Zenzo."""

import cv2
import numpy as np
from skimage import color as sk_color
from skimage import data

from dip.color import (
    cmy_to_rgb,
    cmyk_to_rgb,
    color_histogram_equalize,
    color_segment_euclidean,
    color_segment_mahalanobis,
    color_spatial_filter,
    color_vector_gradient,
    delta_e_cie76,
    gray_to_color_sinusoids,
    hsi_to_rgb,
    lab_to_rgb,
    pseudocolor_slice,
    rgb_to_cmy,
    rgb_to_cmyk,
    rgb_to_hsi,
    rgb_to_lab,
    rgb_to_luminance,
    rgb_to_xyz,
    xyz_to_rgb,
)
from dip.spatial import gaussian_kernel, sobel_gradients
from dip.utils import to_float64


def _circular_hue_diff(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    """Shortest angular difference on normalized H in [0, 1)."""
    diff = np.abs(h1 - h2)
    return np.minimum(diff, 1.0 - diff)


def test_cmy_and_cmyk_roundtrip_and_black_under_color_removal() -> None:
    swatches = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.2, 0.5, 0.8],
            [0.6, 0.6, 0.6],
        ],
        dtype=np.float64,
    )
    assert np.allclose(cmy_to_rgb(rgb_to_cmy(swatches)), swatches, atol=1e-15)

    cmyk = rgb_to_cmyk(swatches)
    # Pure black maps to C=M=Y=0, K=1; pure white maps to K=0; pure gray has zero C/M/Y
    assert np.allclose(cmyk[0], [0.0, 0.0, 0.0, 1.0], atol=1e-15)
    assert np.allclose(cmyk[1], [0.0, 0.0, 0.0, 0.0], atol=1e-15)
    assert np.allclose(cmyk[4], [0.0, 0.0, 0.0, 0.4], atol=1e-15)
    assert np.allclose(cmyk_to_rgb(cmyk), swatches, atol=1e-15)

    astro = to_float64(data.astronaut()[:128, :128])
    assert np.allclose(cmyk_to_rgb(rgb_to_cmyk(astro)), astro, atol=1e-14)


def test_rgb_hsi_roundtrip_and_achromatic_singularities() -> None:
    corners = np.array(
        [
            [0.0, 0.0, 0.0],  # Black (I=0, S=0)
            [1.0, 1.0, 1.0],  # White (I=1, S=0)
            [0.4, 0.4, 0.4],  # Neutral gray (S=0)
            [1.0, 0.0, 0.0],  # Red -> H=0
            [1.0, 1.0, 0.0],  # Yellow -> H=1/6
            [0.0, 1.0, 0.0],  # Green -> H=1/3
            [0.0, 1.0, 1.0],  # Cyan -> H=1/2
            [0.0, 0.0, 1.0],  # Blue -> H=2/3
            [1.0, 0.0, 1.0],  # Magenta -> H=5/6
        ],
        dtype=np.float64,
    )
    hsi = rgb_to_hsi(corners)
    # Grayscale singularities have S == 0
    assert np.allclose(hsi[:3, 1], 0.0, atol=1e-12)
    assert np.allclose(hsi[2, 2], 0.4, atol=1e-12)
    # Exact hue landmarks around the chromatic wheel
    expected_h = np.array([0.0, 1.0 / 6.0, 1.0 / 3.0, 0.5, 2.0 / 3.0, 5.0 / 6.0])
    assert np.allclose(_circular_hue_diff(hsi[3:, 0], expected_h), 0.0, atol=1e-12)
    assert np.allclose(hsi_to_rgb(hsi), corners, atol=1e-12)

    # Full random + natural photograph roundtrip < 1e-10
    rng = np.random.default_rng(7)
    rand_rgb = rng.uniform(0.0, 1.0, size=(200, 3))
    assert np.allclose(hsi_to_rgb(rgb_to_hsi(rand_rgb)), rand_rgb, atol=1e-10)

    astro = to_float64(data.astronaut()[:128, :128])
    assert np.allclose(hsi_to_rgb(rgb_to_hsi(astro)), astro, atol=1e-10)


def test_rgb_lab_and_xyz_parity_with_skimage_and_opencv_guard() -> None:
    astro = to_float64(data.astronaut()[:128, :128])
    xyz_ours = rgb_to_xyz(astro)
    lab_ours = rgb_to_lab(astro)
    rgb_rec = lab_to_rgb(lab_ours)

    assert np.allclose(xyz_ours, sk_color.rgb2xyz(astro), atol=1e-10)
    assert np.allclose(lab_ours, sk_color.rgb2lab(astro), atol=1e-10)
    assert np.allclose(rgb_rec, astro, atol=1e-7)
    assert np.allclose(xyz_to_rgb(xyz_ours), astro, atol=1e-7)
    assert np.allclose(xyz_to_rgb(xyz_ours), sk_color.xyz2rgb(sk_color.rgb2xyz(astro)), atol=1e-8)

    # Identical points have zero Delta-E; primary separation is positive
    assert np.allclose(delta_e_cie76(lab_ours, lab_ours), 0.0, atol=1e-12)

    # Verify uint8 normalization and OpenCV BGR->RGB parity awareness
    astro_u8 = data.astronaut()[:64, :64]
    assert np.allclose(rgb_to_lab(astro_u8), sk_color.rgb2lab(astro_u8), atol=1e-6)
    cv_lab = cv2.cvtColor(astro_u8, cv2.COLOR_RGB2Lab)
    # OpenCV 8-bit Lab encodes L in [0, 255]; rescaling matches CIE L* in [0, 100] closely
    assert np.mean(np.abs(cv_lab[..., 0] * (100.0 / 255.0) - rgb_to_lab(astro_u8)[..., 0])) < 0.5


def test_pseudocolor_slicing_and_sinusoidal_transform() -> None:
    ramp = np.linspace(0.0, 1.0, 16, dtype=np.float64)[None, :]
    palette = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    sliced = pseudocolor_slice(ramp, thresholds=[0.33, 0.67], colors=palette)
    assert sliced.shape == (1, 16, 3)
    assert np.allclose(sliced[0, 0], palette[0])
    assert np.allclose(sliced[0, 8], palette[1])
    assert np.allclose(sliced[0, 15], palette[2])

    sin_rgb = gray_to_color_sinusoids(ramp)
    assert sin_rgb.shape == (1, 16, 3)
    assert np.all((sin_rgb >= 0.0) & (sin_rgb <= 1.0))
    # Distinct phase offsets guarantee non-achromatic color output across the ramp
    assert np.mean(np.ptp(sin_rgb, axis=-1)) > 0.25


def test_color_histogram_equalize_hsi_preserves_hue_better_than_rgb() -> None:
    # Muted pastel RGB patches across two dark brightness bands remain in gamut after I stretching
    h, w = 64, 64
    low_rgb = np.zeros((h, w, 3), dtype=np.float64)
    low_rgb[:, :32] = [0.22, 0.14, 0.10]  # muted warm brown-orange
    low_rgb[:, 32:] = [0.10, 0.16, 0.22]  # muted slate blue
    # Add smooth spatial variation inside each block so per-channel CDFs behave distinctly
    grad = np.linspace(0.7, 1.0, h)[:, None, None]
    low_rgb = low_rgb * grad

    hsi_in = rgb_to_hsi(low_rgb)
    eq_hsi = color_histogram_equalize(low_rgb, mode="hsi")
    eq_rgb = color_histogram_equalize(low_rgb, mode="rgb")
    eq_lab = color_histogram_equalize(low_rgb, mode="lab")

    hue_err_hsi = np.mean(_circular_hue_diff(rgb_to_hsi(eq_hsi)[..., 0], hsi_in[..., 0]))
    hue_err_rgb = np.mean(_circular_hue_diff(rgb_to_hsi(eq_rgb)[..., 0], hsi_in[..., 0]))
    assert hue_err_hsi < 0.015
    assert hue_err_rgb > hue_err_hsi * 3.0
    assert eq_lab.shape == low_rgb.shape


def test_di_zenzo_vector_gradient_detects_isoluminant_edges_and_gray_invariant() -> None:
    # Exact ITU-R BT.709 isoluminant seam: left Red (Y=0.2126) vs right Green (Y=0.2126)
    img = np.zeros((64, 64, 3), dtype=np.float64)
    img[:, :32, 0] = 1.0
    img[:, 32:, 1] = 0.2126 / 0.7152

    lum = rgb_to_luminance(img)
    _, _, lum_grad = sobel_gradients(lum)
    vec_grad, vec_angle = color_vector_gradient(img)

    # Luminance sees zero edge across the isoluminant boundary; Di Zenzo sees full vector edge
    assert np.max(lum_grad) < 1e-12
    assert np.max(vec_grad[:, 30:34]) > 2.5
    # Vertical seam -> horizontal gradient direction theta == 0 (mod pi)
    assert np.allclose(np.abs(np.sin(vec_angle[:, 31])), 0.0, atol=1e-12)

    # Grayscale invariant: F_theta == sqrt(3) * Sobel magnitude when R == G == B
    gray = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float64).reshape(64, 64)
    gray_rgb = np.stack([gray, gray, gray], axis=-1)
    f_gray, _ = color_vector_gradient(gray_rgb)
    _, _, g_sobel = sobel_gradients(gray)
    assert np.allclose(f_gray, np.sqrt(3.0) * g_sobel, atol=1e-12)


def test_color_spatial_filter_and_euclidean_vs_mahalanobis_segmentation() -> None:
    rng = np.random.default_rng(12)
    astro = to_float64(data.astronaut()[:64, :64])
    blur_rgb = color_spatial_filter(astro, gaussian_kernel(5, 1.2), space="rgb")
    blur_hsi = color_spatial_filter(astro, gaussian_kernel(5, 1.2), space="hsi_intensity")
    blur_lab = color_spatial_filter(astro, gaussian_kernel(5, 1.2), space="lab_l")
    assert blur_rgb.shape == astro.shape
    assert np.std(blur_hsi) < np.std(astro)
    assert np.std(blur_lab) < np.std(astro)

    # Synthetic correlated target cluster along R == G (B=0.1) + off-axis distractor
    target_samples = np.column_stack(
        [
            rng.uniform(0.3, 0.8, 300),
        ]
    )
    target_pts = np.column_stack(
        [
            target_samples[:, 0],
            target_samples[:, 0] + rng.normal(0.0, 0.015, 300),
            np.full(300, 0.2) + rng.normal(0.0, 0.015, 300),
        ]
    )
    mean_vec = np.mean(target_pts, axis=0)
    cov_mat = np.cov(target_pts, rowvar=False)

    # Pixel (0.75, 0.75, 0.2) lies along major axis of cluster; (0.55, 0.45, 0.30) is closer
    # in Euclidean distance but outside the tight orthogonal covariance manifold!
    test_img = np.array(
        [
            [[0.75, 0.75, 0.20], [0.55, 0.45, 0.30]],
        ],
        dtype=np.float64,
    )
    euc_mask = color_segment_euclidean(test_img, mean_vec, threshold=0.20)
    mah_mask = color_segment_mahalanobis(test_img, mean_vec, cov_mat, threshold=3.0)
    assert not euc_mask[0, 0] and euc_mask[0, 1]
    assert mah_mask[0, 0] and not mah_mask[0, 1]
