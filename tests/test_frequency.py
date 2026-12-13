"""Unit tests for Chapter 4 (dip.frequency) verifying DFT invariants and spatial parity."""

import numpy as np
import pytest
from skimage import data

from dip.frequency import (
    butterworth_highpass,
    butterworth_lowpass,
    fft1d_radix2,
    fft2_centered,
    frequency_filter,
    gaussian_highpass,
    gaussian_lowpass,
    high_frequency_emphasis,
    homomorphic_filter,
    ideal_highpass,
    ideal_lowpass,
    ifft1d_radix2,
    ifft2_centered,
    laplacian_freq_filter,
    log_magnitude_spectrum,
    notch_reject_filter,
    padded_shape,
    sharpen_laplacian_freq,
    spatial_kernel_to_otf,
)
from dip.spatial import convolve2d, gaussian_kernel
from dip.utils import make_step_edge, psnr, to_float64


def test_dft_parseval_dc_and_roundtrip_invariants() -> None:
    img = to_float64(data.camera()[:64, :64])
    spec = fft2_centered(img, padded=False)
    # DC at centered origin equals spatial sum
    assert np.isclose(spec[32, 32], img.sum(), atol=1e-10)

    # Parseval energy conservation: sum(|f|^2) == (1 / MN) * sum(|F|^2)
    spatial_energy = np.sum(img**2)
    freq_energy = np.sum(np.abs(spec) ** 2) / img.size
    assert np.isclose(spatial_energy, freq_energy, atol=1e-10)

    # Exact inverse DFT recovery
    rec = ifft2_centered(spec)
    assert np.max(np.abs(np.imag(rec))) < 1e-12
    assert np.allclose(np.real(rec), img, atol=1e-12)

    log_spec = log_magnitude_spectrum(spec)
    assert 0.0 <= log_spec.min() and log_spec.max() <= 1.0


def test_spatial_vs_frequency_convolution_and_odd_dimension_symmetry() -> None:
    for shape in ((64, 64), (63, 65)):
        img = to_float64(data.camera()[: shape[0], : shape[1]])
        asym_kernel = np.array([[1.0, 2.0, -0.5], [0.0, 3.0, 1.0], [-1.0, 0.5, 2.0]]) / 8.0
        p_shape = padded_shape(shape)
        otf = spatial_kernel_to_otf(asym_kernel, p_shape, centered=True)

        freq_out, imag_max = frequency_filter(img, otf, pad=True, return_imaginary_max=True)
        spatial_out = convolve2d(img, asym_kernel, padding="zero")

        assert imag_max < 1e-12
        assert np.allclose(freq_out, spatial_out, atol=1e-11)

        # Verify radial filters preserve exact Hermitian symmetry even on odd-sized unpadded grids
        glp = gaussian_lowpass(shape, cutoff=10.0)
        _, odd_imag_max = frequency_filter(img, glp, pad=False, return_imaginary_max=True)
        assert odd_imag_max < 1e-12


def test_unpadded_filtering_causes_wraparound_error_near_borders() -> None:
    # Bright vertical border strip next to dark opposite border triggers wraparound without padding
    img = np.zeros((64, 64), dtype=np.float64)
    img[:, -4:] = 1.0
    gk = gaussian_kernel(9, sigma=2.0)

    padded_out = frequency_filter(img, spatial_kernel_to_otf(gk, padded_shape(img.shape)), pad=True)
    unpadded_out = frequency_filter(img, spatial_kernel_to_otf(gk, img.shape), pad=False)

    # Left column [:, 0] should remain zero under linear convolution, but wraps around without pad
    assert np.allclose(padded_out[:, 0], 0.0, atol=1e-12)
    assert unpadded_out[:, 0].mean() > 0.05


def test_lp_hp_complements_constant_invariance_and_ideal_ringing() -> None:
    shape = (128, 128)
    for lp_fn, hp_fn in (
        (ideal_lowpass, ideal_highpass),
        (butterworth_lowpass, butterworth_highpass),
        (gaussian_lowpass, gaussian_highpass),
    ):
        h_lp = lp_fn(shape, cutoff=20.0)
        h_hp = hp_fn(shape, cutoff=20.0)
        assert np.allclose(h_lp + h_hp, 1.0, atol=1e-15)

    const = np.full((64, 64), 0.45, dtype=np.float64)
    assert np.allclose(
        frequency_filter(const, gaussian_lowpass(const.shape, 15.0), pad=False), const, atol=1e-12
    )
    assert np.allclose(
        frequency_filter(const, butterworth_highpass(const.shape, 15.0), pad=False),
        0.0,
        atol=1e-12,
    )
    # Zero-padding introduces boundary roll-off near zero borders while keeping center near 0.45
    padded_lp_const = frequency_filter(
        const, gaussian_lowpass(padded_shape(const.shape), 15.0), pad=True
    )
    assert np.isclose(padded_lp_const[32, 32], 0.45, atol=1e-4)
    assert padded_lp_const[0, 0] < 0.25

    # Ideal LPF introduces visible Gibbs ringing overshoot beyond [0.2, 0.8] on a step edge
    edge = make_step_edge(64, low=0.2, high=0.8)
    ideal_out = frequency_filter(edge, ideal_lowpass(padded_shape(edge.shape), cutoff=12.0))
    gauss_out = frequency_filter(edge, gaussian_lowpass(padded_shape(edge.shape), cutoff=12.0))
    assert ideal_out.max() > 0.82
    assert gauss_out.max() <= 0.800001


def test_homomorphic_identity_and_illumination_compression() -> None:
    img = to_float64(data.camera()[:64, :64])
    identity = homomorphic_filter(img, gamma_l=1.0, gamma_h=1.0, c=2.0, cutoff=20.0)
    assert np.allclose(identity, img, atol=1e-12)

    # Strong multiplicative left-to-right shadow ramp over checkerboard reflectance
    rr, cc = np.indices((64, 64), dtype=np.float64)
    illumination = 0.15 + 0.85 * (cc / 63.0)
    reflectance = 0.4 + 0.4 * ((rr // 8 + cc // 8) % 2)
    shaded = illumination * reflectance

    enhanced = homomorphic_filter(shaded, gamma_l=0.35, gamma_h=1.6, c=2.0, cutoff=12.0)
    # Illumination compression narrows the left-vs-right mean brightness gap
    left_right_gap_before = abs(shaded[:, 48:].mean() - shaded[:, :16].mean())
    left_right_gap_after = abs(enhanced[:, 48:].mean() - enhanced[:, :16].mean())
    assert left_right_gap_after < left_right_gap_before


def test_notch_reject_removes_periodic_sinusoidal_interference() -> None:
    clean = to_float64(data.camera()[:128, :128])
    rr, cc = np.indices(clean.shape, dtype=np.float64)
    u0, v0 = 14.0, 9.0
    sine_noise = 0.22 * np.cos(2.0 * np.pi * (u0 * rr / 128.0 + v0 * cc / 128.0))
    corrupted = clean + sine_noise

    h_nr = notch_reject_filter(
        clean.shape, centers=[(u0, v0)], radii=4.0, kind="butterworth", order=3
    )
    restored, imag_max = frequency_filter(corrupted, h_nr, pad=False, return_imaginary_max=True)
    assert imag_max < 1e-12
    assert psnr(clean, restored) > psnr(clean, corrupted) + 8.0


def test_laplacian_high_emphasis_and_radix2_fft_parity() -> None:
    h_lap = laplacian_freq_filter((32, 32))
    assert h_lap[16, 16] == 0.0
    assert np.all(h_lap <= 0.0)

    blur_edge = frequency_filter(make_step_edge(64), gaussian_lowpass((128, 128), cutoff=16.0))
    sharp_edge = sharpen_laplacian_freq(blur_edge)
    assert np.max(np.abs(np.diff(sharp_edge, axis=1))) > np.max(np.abs(np.diff(blur_edge, axis=1)))

    hfe = high_frequency_emphasis(gaussian_highpass((16, 16), cutoff=4.0), k1=0.5, k2=0.75)
    assert np.isclose(hfe[8, 8], 0.5)

    rng = np.random.default_rng(7)
    for n in (1, 2, 8, 64, 256):
        sig = rng.normal(size=n) + 1j * rng.normal(size=n)
        our_fft = fft1d_radix2(sig)
        assert np.allclose(our_fft, np.fft.fft(sig), atol=1e-11)
        assert np.allclose(ifft1d_radix2(our_fft), sig, atol=1e-11)

    with pytest.raises(ValueError, match="power of 2"):
        fft1d_radix2(np.ones(12))
