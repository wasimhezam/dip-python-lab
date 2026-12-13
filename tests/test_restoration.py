"""Unit tests for Chapter 5 (dip.restoration) verifying noise, deblurring, and Radon FBP."""

import numpy as np
from scipy import ndimage
from skimage import data
from skimage import restoration as sk_rest
from skimage import transform as sk_tf

from dip.frequency import spatial_kernel_to_otf
from dip.restoration import (
    adaptive_median_filter,
    add_noise,
    alpha_trimmed_mean_filter,
    backproject,
    cls_filter,
    contraharmonic_mean_filter,
    degrade_image,
    geometric_mean_filter,
    geometric_mean_restoration_filter,
    inverse_filter,
    motion_blur_otf,
    radon_transform,
    turbulence_otf,
    wiener_filter,
)
from dip.utils import psnr, to_float64


def test_noise_models_match_theoretical_moments() -> None:
    zero = np.zeros((256, 256), dtype=np.float64)
    rng = np.random.default_rng(10)

    g = add_noise(zero, "gaussian", rng=rng, mean=0.1, std=0.05)
    assert abs(g.mean() - 0.1) < 2e-3
    assert abs(g.std() - 0.05) < 2e-3

    u = add_noise(zero, "uniform", rng=rng, a=-0.2, b=0.4)
    assert abs(u.mean() - 0.1) < 3e-3
    assert abs(u.var() - ((0.6**2) / 12.0)) < 2e-3

    sp = add_noise(np.full((128, 128), 0.5), "salt_pepper", rng=rng, p_salt=0.1, p_pepper=0.1)
    assert 0.07 < np.mean(sp == 1.0) < 0.13
    assert 0.07 < np.mean(sp == 0.0) < 0.13

    # Rayleigh mean = a + sqrt(pi * b / 4), Exponential mean = scale
    ray = add_noise(zero, "rayleigh", rng=rng, a=0.0, b=0.04)
    assert abs(ray.mean() - np.sqrt(np.pi * 0.04 / 4.0)) < 3e-3

    exp_n = add_noise(zero, "exponential", rng=rng, scale=0.05)
    assert abs(exp_n.mean() - 0.05) < 3e-3

    gam = add_noise(zero, "gamma", rng=rng, shape_param=3.0, scale=0.02)
    assert abs(gam.mean() - 0.06) < 3e-3


def test_spatial_restoration_filters_and_adaptive_median() -> None:
    cam = to_float64(data.camera()[:96, :96])
    rng = np.random.default_rng(21)

    # Contraharmonic q=0 equals arithmetic mean; q>0 suppresses pepper, q<0 suppresses salt
    arith = ndimage.uniform_filter(cam, size=3, mode="mirror")
    assert np.allclose(contraharmonic_mean_filter(cam, 3, q=0.0), arith, atol=1e-12)

    pepper_only = add_noise(cam, "salt_pepper", rng=rng, p_salt=0.0, p_pepper=0.08)
    assert psnr(cam, contraharmonic_mean_filter(pepper_only, 3, q=1.5)) > psnr(cam, pepper_only)

    salt_only = add_noise(cam, "salt_pepper", rng=rng, p_salt=0.08, p_pepper=0.0)
    assert psnr(cam, contraharmonic_mean_filter(salt_only, 3, q=-1.5)) > psnr(cam, salt_only)

    # Alpha-trimmed mean (d=0 -> arithmetic mean, d=8 -> median for 3x3)
    assert np.allclose(alpha_trimmed_mean_filter(cam, 3, d=0), arith, atol=1e-12)
    assert np.allclose(
        alpha_trimmed_mean_filter(cam, 3, d=8), ndimage.median_filter(cam, size=3, mode="mirror")
    )

    # Geometric mean filter preserves constants
    assert np.allclose(geometric_mean_filter(np.full((16, 16), 0.4), 3), 0.4, atol=1e-12)

    # High-density (30%) impulse noise: adaptive median beats fixed 3x3 median
    heavy_sp = add_noise(cam, "salt_pepper", rng=rng, p_salt=0.15, p_pepper=0.15)
    fixed_med = ndimage.median_filter(heavy_sp, size=3, mode="mirror")
    adapt_med = adaptive_median_filter(heavy_sp, max_size=7)
    assert psnr(cam, adapt_med) > psnr(cam, fixed_med)


def test_noiseless_inverse_and_noisy_wiener_cls_deblurring() -> None:
    cam = to_float64(data.camera()[128:384, 128:384])
    otf = turbulence_otf(cam.shape, k=0.004)

    # Noise-free case: inverse, Wiener(k=0), and CLS(gamma=0) recover exact image
    blurred = degrade_image(cam, otf, noise_sigma=0.0)
    assert psnr(cam, inverse_filter(blurred, otf)) > 55.0
    assert np.allclose(wiener_filter(blurred, otf, k=0.0), cam, atol=1e-10)
    assert np.allclose(cls_filter(blurred, otf, gamma=0.0), cam, atol=1e-10)

    # Noisy case: direct inverse blows up while Wiener, CLS, and geometric mean stabilize
    rng = np.random.default_rng(5)
    noisy_blur = degrade_image(cam, otf, noise_sigma=0.005, rng=rng)
    inv_bad = inverse_filter(noisy_blur, otf)
    inv_lim = inverse_filter(noisy_blur, otf, cutoff_radius=40.0)
    wie_rec = wiener_filter(noisy_blur, otf, k=0.002)
    cls_rec = cls_filter(noisy_blur, otf, gamma=0.0005)
    geo_rec = geometric_mean_restoration_filter(noisy_blur, otf, alpha=0.0, k=0.002)

    assert psnr(cam, inv_bad) < 0.0
    assert psnr(cam, inv_lim) > psnr(cam, noisy_blur) + 2.0
    assert psnr(cam, wie_rec) > psnr(cam, noisy_blur) + 3.0
    assert psnr(cam, cls_rec) > psnr(cam, noisy_blur) + 3.0
    assert np.allclose(geo_rec, wie_rec, atol=1e-12)

    # Verify skimage.restoration.wiener (Laplacian reg=None) equals cls_filter to machine precision
    psf = np.zeros((9, 9), dtype=np.float64)
    psf[4, :] = 1.0 / 9.0
    blurred_sp = ndimage.convolve(cam, psf, mode="wrap")
    noisy_sp = add_noise(blurred_sp, "gaussian", std=0.01, rng=rng)
    sk_wie = sk_rest.wiener(noisy_sp, psf, balance=0.02, clip=False)
    psf_otf = spatial_kernel_to_otf(psf, cam.shape, centered=True)
    cls_parity = cls_filter(noisy_sp, psf_otf, gamma=0.02)
    assert np.allclose(cls_parity, sk_wie, atol=1e-12)

    # Motion OTF should strongly restore linear motion blur
    m_otf = motion_blur_otf(cam.shape, a=0.06, b=0.06, t=1.0)
    m_blur = degrade_image(cam, m_otf, noise_sigma=0.005, rng=rng)
    assert psnr(cam, wiener_filter(m_blur, m_otf, k=0.002)) > psnr(cam, m_blur) + 5.0
    assert psnr(cam, cls_filter(m_blur, m_otf, gamma=0.001)) > psnr(cam, m_blur) + 5.0


def test_radon_and_filtered_backprojection_on_asymmetric_phantom() -> None:
    # Off-center asymmetric disk verifies coordinate signs and ramp-filter sharpening
    phantom = np.zeros((64, 64), dtype=np.float64)
    rr, cc = np.indices((64, 64))
    phantom[((rr - 20) ** 2 + (cc - 42) ** 2) <= 64] = 1.0

    theta = np.linspace(0.0, 180.0, 90, endpoint=False)
    sino = radon_transform(phantom, theta=theta)
    assert sino.shape == (64, 90)

    unfiltered = backproject(sino, theta=theta, filter_name=None)
    fbp_ramp = backproject(sino, theta=theta, filter_name="ramp")
    fbp_hann = backproject(sino, theta=theta, filter_name="hann")

    # Asymmetric center of mass must be reconstructed in the top-right quadrant (row < 32, col > 32)
    peak_r, peak_c = np.unravel_index(np.argmax(fbp_ramp), fbp_ramp.shape)
    assert peak_r < 30 and peak_c > 34

    # Ramp FBP matches sharp disk dramatically better than unfiltered 1/r laminogram
    assert (
        psnr(phantom, np.clip(fbp_ramp, 0.0, 1.0))
        > psnr(phantom, np.clip(unfiltered / max(unfiltered.max(), 1e-12), 0.0, 1.0)) + 5.0
    )
    assert fbp_hann.shape == (64, 64)

    # Compare against skimage Shepp-Logan phantom structure correlation
    sl = sk_tf.resize(data.shepp_logan_phantom(), (64, 64), anti_aliasing=True)
    sl_sino = radon_transform(sl, theta=theta)
    sl_fbp = backproject(sl_sino, theta=theta, filter_name="hamming")
    corr = float(np.corrcoef(sl.ravel(), sl_fbp.ravel())[0, 1])
    assert corr > 0.90
