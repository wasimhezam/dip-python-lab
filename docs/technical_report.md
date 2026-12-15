# Technical Architecture & Chapter-by-Chapter Implementation Report

> **Project:** [`wasimhezam/dip-python-lab`](https://github.com/wasimhezam/dip-python-lab) (`Python 3.11+`, MIT License)  
> **Primary Spine:** Rafael C. Gonzalez & Richard E. Woods, *Digital Image Processing* (4th ed., Global Edition, 2018)  
> **Companion Literature:** Anil K. Jain (1989); Milan Sonka, Václav Hlaváč & Roger Boyle (4th ed., 2015); Gonzalez, Woods & Eddins (3rd ed., 2020, conceptual reference only)

---

## 1. Executive Summary & Engineering Methodology

This project delivers a clean-room, modular Python 3.11+ software library and verifiable mathematical curriculum covering **Chapters 1–12** of *Digital Image Processing* (`NumPy`, `SciPy`, `scikit-image`, `OpenCV`, `PyWavelets`, `scikit-learn`, `PyTorch`, `Matplotlib`) without relying on proprietary runtime toolboxes.

### Verified Repository Metrics (`origin/main`)
| Artifact Layer | Scope & Count | Verification Status |
| :--- | :--- | :--- |
| **Clean-Room Modules (`src/dip/`)** | `12` chapter modules (`5,383` LOC, `203` exported symbols) | Ruff formatted & lint-clean; type-annotated |
| **Quantitative Test Suite (`tests/`)** | `12` pytest suites (`2,153` LOC, `73` automated tests) | **73/73 passing** (mathematical invariants + library parity) |
| **Reproducible Notebooks (`experiments/`)** | `12` Jupyter notebooks (`ch02`–`ch12` + combined Ch. 2–3 lab) | Ruff formatted & lint-clean; CI-checked |
| **Visual Benchmark Grids (`experiments/figures/`)** | `12` high-resolution diagnostic PNG panels | Embedded in `README.md` and chapter PDFs |
| **Study Compendium & LaTeX Pack (`docs/latex/`)** | `26` `.tex`/`.sty` sources + `Makefile` (`Ch. 1–12` + cover) | **24 PDFs** + 2 printable master booklets (`0` overfull warnings) |
| **Packaging, CI & Attribution** | `Dockerfile`, `CITATION.cff`, `CHANGELOG.md`, `ATTRIBUTION.md`, GitHub Actions CI | MIT-licensed clean-room code; Release `v1.1.0` published |

### Four-Stage Engineering Workflow Per Chapter (Stage A $\rightarrow$ Stage D)
Every chapter follows a standardized development and verification lifecycle ([`docs/MASTER_PLAN.md`](MASTER_PLAN.md)):
1. **Stage A — Theoretical Formulation:** Study Gonzalez & Woods derivations, cross-verify mathematical proofs in Jain (1989) and Sonka et al. (2015), and validate small analytical test cases by hand.
2. **Stage B — Clean-Room Python (`src/dip/<module>.py`):** Implement foundational algorithms directly from mathematical principles in pure NumPy/SciPy (Tier 1), paired with benchmarks against established open-source imaging libraries (Tier 2). Zero proprietary MATLAB source code is reproduced ([`ATTRIBUTION.md`](../ATTRIBUTION.md)).
3. **Stage C — Invariant & Cross-Library Verification (`tests/test_<module>.py`):** Complement visual inspection with deterministic numerical assertions—conservation laws, algebraic duality, linearity, residuals (`< 1e-12`), finite-difference checks, and `np.allclose` parity tests.
4. **Stage D — Analytical Notebooks, Visual Benchmarks & LaTeX Guides:** Document canonical failure modes (aliasing, circular wraparound, Gibbs ringing, inverse noise amplification, RGB hue shift, global Otsu shading collapse, linear vs. quadratic decision boundaries), export quantitative PNG grids, compile LaTeX study guides and single-page reference sheets, and commit verified milestones to GitHub.

---

## 2. Core Engineering Decisions & Methodology Rationale

1. **Clean-Room Open-Source Portability:**
   - Standardizing on open-source Python ensures cross-platform reproducibility via Conda, `pip`, and Docker (`environment.yml`, `Dockerfile`), eliminates proprietary toolbox licensing constraints, and integrates seamlessly with modern scientific computing (`SciPy`, `scikit-image`, `OpenCV`, `PyWavelets`) and deep learning (`PyTorch`) frameworks under automated GitHub Actions CI.
2. **Boundary Numerical Contracts & Library Alignment (`docs/matlab_to_python_pitfalls.md`):**
   - **Canonical Dtype & Range Normalization:** Enforced normalized `float64` `[0.0, 1.0]` mathematical computation across module boundaries (`to_float64` / `to_uint8`) so integer array casts never silently leave unscaled `[0, 255]` errors.
   - **Cross-Library Convention Safeguards:** Isolated and tested subtle ecosystem divergences: 0-based `(row, col)` vs. OpenCV `(x, y)` coordinates and `BGR` ordering; `np.pad(..., mode="reflect")` matching `scipy.ndimage` `mode="mirror"` rather than `mode="reflect"`; `fftfreq`-centered 2-D frequency grids preventing odd-dimension imaginary artifacts; `cv2.INTER_NEAREST` top-left indexing vs. half-pixel centers; and `skimage.restoration.wiener(..., reg=None)` implementing CLS Laplacian regularization rather than scalar-$K$ Wiener filtering.
3. **End-to-End 12-Chapter Pipeline Progression:**
   - **Low-Level Foundations & Enhancement (Ch. 1–4):** Interpolation & inverse affine mapping without forward-splat holes, SVD rank-1 separable convolution optimization, Section 3.8 multi-stage enhancement, $2M\times 2N$ zero-padded frequency filtering, conjugate Butterworth notches, homomorphic filtering, and a custom 1-D radix-2 Cooley–Tukey FFT.
   - **Restoration, Color, Transforms & Compression (Ch. 5–8):** Noise PDFs, Wiener/CLS deconvolution, asymmetric-phantom-validated Radon transform & FBP, hue-preserving HSI/$L^*$ equalization, Di Zenzo isoluminant vector edges, optimal KLT vs. DCT zonal compaction, 2-D Haar FWT parity with `pywt`, closed-loop DPCM, JPEG-like DCT rate-distortion, and JPEG-robust spread-spectrum DCT watermarking.
   - **Mid-to-High Vision & Deep Learning (Ch. 9–12):** De Morgan morphological duality & geodesic hole filling, Lantuéjoul skeletons, Canny/Hough/Otsu/adaptive shading recovery & marker watershed, scale/rotation-invariant Fourier descriptors, Hu 7 moments & Haralick GLCM, Harris corners & DoG/SIFT+RANSAC alignment, Bayesian LDA/QDA/Naive Bayes boundaries, from-scratch NumPy MLPs + `im2col` `conv2d`/`maxpool2d` backpropagation matched to double-precision PyTorch autograd (`< 1e-12`), and a trained PyTorch CNN.
4. **Continuous Integration & Reproducible Documentation:**
   - Every commit is validated by GitHub Actions CI (`.github/workflows/ci.yml`: `ruff format --check`, `ruff check`, and `73/73` `pytest` tests), while tagged releases automate PyPI-format package builds, GHCR container publishing, compiled chapter PDFs, and printable master booklets.

---

## 3. Detailed Chapter-by-Chapter Technical Report (Chapters 1–12)

### Chapter 1 — Introduction & Engineering Architecture
- **Scope & Sources:** Gonzalez & Woods (4e) Sec. 1.1–1.5 — image representation $f(x,y)$, low/mid/high vision tiers, EM & non-EM imaging physics, fundamental processing loop (Fig. 1.23), storage scaling.
- **Module & Metrics:** [`src/dip/utils.py`](../src/dip/utils.py) (`104` LOC, `7` exports: `to_float64`, `to_uint8`, `mse`, `psnr`, `make_zone_plate`, `make_step_edge`, `make_binary_shapes`).
- **Core Math & Design Contract:** Standardizes normalized float arithmetic (`uint8` `[0, 255]` and `uint16` `[0, 65535]` scaled cleanly to `[0.0, 1.0]`, clipped rounding back to `uint8`), defensive shape checks in MSE/PSNR ($10\log_{10}(D^2/\text{MSE})$), and deterministic analytical phantoms including diagonal connectivity edge cases in `make_binary_shapes`.
- **Verification ([`tests/test_utils.py`](../tests/test_utils.py) — 6/6 tests):** Bijective 256-level `uint8` round-trip, exact `uint16` scaling, clamping without wraparound (`-0.5 -> 0`, `1.5 -> 255`), analytical `PSNR(0, 0.5; D=1) = 10*log10(4)`, shape mismatch `ValueError`, and phantom bounds.
- **Documentation & Study Assets:** [`docs/ch01_system_overview.md`](ch01_system_overview.md), [`docs/matlab_to_python_pitfalls.md`](matlab_to_python_pitfalls.md), [`ch01_summary.tex`](latex/ch01_summary.tex), [`ch01_cheatsheet.tex`](latex/ch01_cheatsheet.tex).

### Chapter 2 — Digital Image Fundamentals
- **Scope & Sources:** Gonzalez & Woods (4e) Sec. 2.1–2.6 (perception, sampling, quantization, interpolation, topology, affine geometry) + Jain Ch. 4 (2-D Nyquist sampling & Lloyd-Max).
- **Module & Metrics:** [`src/dip/fundamentals.py`](../src/dip/fundamentals.py) (`307` LOC, `10` exports: `quantize`, `downsample`, `resize_nearest`, `resize_bilinear`, `resize_bicubic`, `rotation_matrix`, `affine_transform`, `average_images`, `connected_components`, `distance_map`).
- **Core Mathematics & Engineering Safeguards:** Keys Catmull-Rom cubic kernel ($a = -0.5$) with optional overshoot clipping; inverse homogeneous mapping $M^{-1}(r', c', 1)^T$ eliminating forward-splat interior holes; BFS 4-/8-connected labeling; and Euclidean/cityblock/chessboard metrics obeying $D_8 \le D_e \le D_4$. Resolved OpenCV `cv2.INTER_NEAREST` top-left coordinate convention vs. half-pixel center-aligned resampling in `skimage`.
- **Verification ([`tests/test_fundamentals.py`](../tests/test_fundamentals.py) — 8/8 tests):** 4-level ramp $\{0, 1/3, 2/3, 1\}$, `::4` decimation aliasing, `1e-12` nearest/bilinear parity vs. `skimage` & `cv2.INTER_LINEAR`, bicubic constant invariance & PSNR gain, `1e-12` SciPy interior affine parity + singular-matrix guard, $K=16$ noise variance drop $\sigma^2/16$, exact `4` vs. `3` connectivity parity vs. `skimage.measure.label`, and `1e-12` EDT parity.
- **Visual & Study Assets:** [`ch02_fundamentals.ipynb`](../experiments/ch02_fundamentals.ipynb), [`ch02_sampling_quantization_interpolation.png`](../experiments/figures/ch02_sampling_quantization_interpolation.png), [`ch02_summary.tex`](latex/ch02_summary.tex), [`ch02_cheatsheet.tex`](latex/ch02_cheatsheet.tex).

### Chapter 3 — Intensity Transformations & Spatial Filtering
- **Scope & Sources:** Gonzalez & Woods (4e) Sec. 3.2–3.8 + DIPUM3E Ch. 3 concepts (point ops, histogram processing, convolution/correlation, separability, derivatives, composite pipeline).
- **Module & Metrics:** [`src/dip/spatial.py`](../src/dip/spatial.py) (`408` LOC, `24` exports covering point/bit-plane ops, global/matched/local histogram & local-statistics enhancement, `correlate2d`/`convolve2d`, SVD rank-1 separable decomposition, Gaussian/DoG/Laplacian/Sobel/order-statistics filters, and 8-stage `combine_spatial_enhancement`).
- **Core Mathematics & Engineering Safeguards:** Exploits SVD rank-1 factorization $W = \sigma_0 u_0 v_0^T$ reducing $O(mn)$ 2-D MACs to $O(m+n)$ while rejecting rank-$\ge 2$ kernels like 8-neighbor Laplacian cleanly; implements Gonzalez Sec. 3.3.4 local mean/std gating and all 8 Sec. 3.8 enhancement stages (`5x5`-smoothed Sobel masking Laplacian sharpening). Resolved the exact SciPy `mode="reflect"` (`d c b a | a b c d`) vs. NumPy `np.pad(..., mode="reflect")` (`d c b | a b c d`, SciPy `mirror`) border divergence.
- **Verification ([`tests/test_spatial.py`](../tests/test_spatial.py) — 11/11 tests):** Involution/threshold limits, lossless 8-bit plane recovery (`1e-12`), MSB vs. LSB PSNR gap, histogram spread & dark-region local-stat lift, `1e-12` correlation/convolution parity vs. `scipy.signal`/`scipy.ndimage`/`cv2.filter2D`, SVD separable equivalence vs. Laplacian `ValueError`, order-stat impulse PSNR superiority, and all 8 Sec. 3.8 stage invariants.
- **Visual & Study Assets:** [`ch03_spatial_filtering.ipynb`](../experiments/ch03_spatial_filtering.ipynb), [`ch03_spatial_enhancement.png`](../experiments/figures/ch03_spatial_enhancement.png), [`ch03_summary.tex`](latex/ch03_summary.tex), [`ch03_cheatsheet.tex`](latex/ch03_cheatsheet.tex).

### Chapter 4 — Filtering in the Frequency Domain
- **Scope & Sources:** Gonzalez & Woods (4e) Sec. 4.1–4.11 + Jain Ch. 2 & 5 (2-D DFT, convolution theorem, zero-padding, Ideal/Butterworth/Gaussian LP/HP, Laplacian, homomorphic, periodic notches, 1-D radix-2 FFT).
- **Module & Metrics:** [`src/dip/frequency.py`](../src/dip/frequency.py) (`306` LOC, `20` exports).
- **Core Mathematics & Engineering Safeguards:** Implements Gonzalez $1/(MN)$ IDFT Parseval scaling, $2M\times 2N$ linear-convolution zero-padding (`padded_shape`), `spatial_kernel_to_otf` centering roll `(-(kh//2), -(kw//2))` to origin `[0, 0]`, `fftfreq`-centered distance grids preserving exact Hermitian symmetry even on odd $(63, 65)$ images ($\max|\operatorname{Im}(g)| < 10^{-12}$), Nyquist-wrapped conjugate notch pairs, `log1p`/`expm1` homomorphic shadow compression, and recursive Cooley-Tukey `fft1d_radix2`.
- **Verification ([`tests/test_frequency.py`](../tests/test_frequency.py) — 7/7 tests):** Parseval identity (`1e-10`), `1e-11` frequency-vs-spatial equivalence on even and odd shapes, proof of $> 0.05$ circular wraparound error without padding vs. `1e-12` exactness with $2M\times 2N$ padding, $H_{\text{LP}} + H_{\text{HP}} = 1$ (`1e-15`), ILPF Gibbs overshoot (`> 0.82`) vs. bounded Gaussian (`<= 0.800001`), homomorphic `1e-12` identity at $\gamma_L=\gamma_H=1$, $> 8\,\text{dB}$ periodic notch PSNR recovery, and `1e-11` radix-2 FFT parity across $N \in \{1..256\}$.
- **Visual & Study Assets:** [`ch04_frequency_filtering.ipynb`](../experiments/ch04_frequency_filtering.ipynb), [`ch04_wraparound_and_ringing.png`](../experiments/figures/ch04_wraparound_and_ringing.png), [`ch04_summary.tex`](latex/ch04_summary.tex), [`ch04_cheatsheet.tex`](latex/ch04_cheatsheet.tex).

### Chapter 5 — Image Restoration and Reconstruction
- **Scope & Sources:** Gonzalez & Woods (4e) Sec. 5.1–5.11 + Jain Ch. 8 & 10 (noise PDFs, spatial order/mean filters, turbulence/motion OTFs, Inverse/Wiener/CLS/Geometric Mean deconvolution, Radon transform & FBP).
- **Module & Metrics:** [`src/dip/restoration.py`](../src/dip/restoration.py) (`460` LOC, `14` exports).
- **Core Mathematics & Design Highlights:** Analytic moment-accurate noise generators (Gaussian, Uniform, Rayleigh, Gamma, Exponential, Salt-and-Pepper); $\epsilon$-clamped contraharmonic & geometric mean filters ($Q>0$ pepper vs. $Q<0$ salt); two-stage adaptive median window expansion; Inverse, Wiener, CLS, and parametric Eq. 5-94 geometric-mean filters; and parallel-beam Radon sinogram + FFT ramp/Hamming/Hann FBP zero-padded to $P \ge 2N_{\text{rays}}$. Verified two subtle library conventions: (1) `skimage.restoration.wiener(..., reg=None)` matches `cls_filter` (Laplacian regularization) to `1e-12` rather than scalar-$K$ Wiener; (2) symmetric disk phantoms mask sign mismatches between forward Radon rotation and backprojection, requiring verification on off-center asymmetric phantoms.
- **Verification ([`tests/test_restoration.py`](../tests/test_restoration.py) — 4/4 tests):** Theoretical PDF mean/variance parity, contraharmonic/alpha-trimmed/adaptive-median superiority at 30% impulse noise, noiseless $> 55\,\text{dB}$ inversion + noisy inverse blow-up vs. stabilized Wiener/CLS (`1e-12` match with `skimage.restoration.wiener`), asymmetric off-center CT peak check, and $> 0.90$ Shepp-Logan Hamming FBP correlation.
- **Visual & Study Assets:** [`ch05_restoration.ipynb`](../experiments/ch05_restoration.ipynb), [`ch05_deblurring_benchmark.png`](../experiments/figures/ch05_deblurring_benchmark.png), [`ch05_radon_fbp.png`](../experiments/figures/ch05_radon_fbp.png), [`ch05_summary.tex`](latex/ch05_summary.tex), [`ch05_cheatsheet.tex`](latex/ch05_cheatsheet.tex).

### Chapter 6 — Color Image Processing
- **Scope & Sources:** Gonzalez & Woods (4e) Sec. 6.1–6.7 + Sonka Ch. 2.4 (CMY/CMYK under-color removal, cylindrical HSI, CIE XYZ/Lab, pseudocolor, intensity-only equalization, Di Zenzo color tensor, Euclidean/Mahalanobis segmentation).
- **Module & Metrics:** [`src/dip/color.py`](../src/dip/color.py) (`402` LOC, `19` exports).
- **Core Mathematics & Engineering Safeguards:** Exact sector-wise HSI transformations guarding $R=G=B$ achromatic singularities cleanly; D65 sRGB $\leftrightarrow$ XYZ $\leftrightarrow L^*a^*b^*$ transforms + CIE76 $\Delta E$; luminance-preserving HSI/$L^*$ histogram equalization (avoiding the hue skew caused by independent RGB CDF stretching); Di Zenzo structure tensor catching **isoluminant** chromatic edges invisible to BT.709 grayscale gradients; and covariance-whitened Mahalanobis ellipsoid segmentation. Documents OpenCV's quantized $L^* \in [0, 255]$, $+128$ $a^*, b^*$ offset, and $H \in [0, 179]$ convention.
- **Verification ([`tests/test_color.py`](../tests/test_color.py) — 7/7 tests):** `1e-15` CMY/CMYK bijection, HSI corner & `< 1e-10` random round-trip, `1e-10` parity vs. `skimage.color.rgb2lab`/`rgb2xyz`, pseudocolor mapping, $> 3\times$ smaller circular Hue drift in HSI vs. RGB equalization, isoluminant edge detection (`> 2.5` vs. `< 1e-12` scalar gradient) + $\sqrt{3}\,|\nabla g|$ grayscale identity (`1e-12`), and Mahalanobis vs. Euclidean elongated cluster discrimination.
- **Visual & Study Assets:** [`ch06_color_processing.ipynb`](../experiments/ch06_color_processing.ipynb), [`ch06_color_spaces_and_eq.png`](../experiments/figures/ch06_color_spaces_and_eq.png), [`ch06_summary.tex`](latex/ch06_summary.tex), [`ch06_cheatsheet.tex`](latex/ch06_cheatsheet.tex).

### Chapter 7 — Wavelet and Other Image Transforms
- **Scope & Sources:** Gonzalez & Woods (4e) Sec. 7.1–7.10 + Jain Ch. 5 (separable orthogonal transforms DCT-II/DST-I/DFT/WHT/Haar/Slant, KLT optimal decorrelation & zonal compaction, Mallat 2-D Haar FWT filter bank).
- **Module & Metrics:** [`src/dip/transforms.py`](../src/dip/transforms.py) (`484` LOC, `24` exports).
- **Core Mathematics & Engineering Safeguards:** Exact $A A^T = I$ basis builders including Kronecker natural vs. zero-crossing **sequency**-ordered Walsh-Hadamard matrices and Slant linear ramp modes; separable forward/inverse matrix products & outer-product basis image reconstruction $\sum T[u,v]\Phi_{u,v}$; covariance-diagonalizing block KLT demonstrating theoretical optimal compaction $\text{PSNR}_{\text{KLT}} \ge \text{PSNR}_{\text{DCT}} > \text{PSNR}_{\text{WHT}}, \text{Haar}, \text{DFT}$; and odd-dimension symmetric-boundary multilevel Haar FWT trimming each level back to `coeffs[idx+1][0].shape`.
- **Verification ([`tests/test_transforms.py`](../tests/test_transforms.py) — 4/4 tests):** `1e-12` orthonormality + `scipy.fft.dctn`/`dstn` & `scipy.linalg.hadamard` parity, Parseval (`1e-11`) & $I_{16}$ Gram matrix check, KLT `1e-11` diagonalized covariance & 5/10/25% compaction ranking, and `1e-12` multi-level odd `(73, 91)` parity with `pywt.wavedec2(..., mode="symmetric")`.
- **Visual & Study Assets:** [`ch07_transforms_and_wavelets.ipynb`](../experiments/ch07_transforms_and_wavelets.ipynb), [`ch07_basis_and_compaction.png`](../experiments/figures/ch07_basis_and_compaction.png), [`ch07_summary.tex`](latex/ch07_summary.tex), [`ch07_cheatsheet.tex`](latex/ch07_cheatsheet.tex).

### Chapter 8 — Image Compression and Watermarking
- **Scope & Sources:** Gonzalez & Woods (4e) Sec. 8.1–8.12 + Jain Ch. 11 (Shannon entropy, Huffman coding, RLE, Welch LZW, lossless/closed-loop DPCM, JPEG-like $8\times 8$ DCT codec, wavelet coding, spatial/DCT watermarking).
- **Module & Metrics:** [`src/dip/compression.py`](../src/dip/compression.py) (`606` LOC, `23` exports).
- **Core Mathematics & Engineering Safeguards:** Enforces prefix-free Huffman edge cases (including constant single-symbol `"0"` code); Welch LZW handling the `k == next_code` `w + w[0]` corner case cleanly; closed-loop quantized DPCM feedback preventing prediction drift between encoder and decoder; T.81 baseline $Q_{50}$ quantization scaling, EOB run-length coding, and edge padding on odd dimensions; plus bipolar seeded spread-spectrum DCT mid-band `(3,2)/(2,3)` watermarking vs. fragile spatial LSB tampering flags.
- **Verification ([`tests/test_compression.py`](../tests/test_compression.py) — 5/5 tests):** Constant entropy $H=0$ & analytical $L_{\text{avg}} = 1.9$ matching $H \le L_{\text{avg}} < H+1$, lossless RLE/LZW round-trips, DPCM $> 1.5\,\text{bpp}$ lossless drop & $> 38\,\text{dB}$ at $\Delta=8$, JPEG rate-distortion monotonicity across $q \in \{10,30,60,90\}$ + $> 1.4\times$ boundary blocking spike at $q=10$, wavelet R-D monotonicity, and DCT watermark robustness (`> 0.5` correlation even after PIL JPEG `q=50`).
- **Visual & Study Assets:** [`ch08_compression_and_watermarking.ipynb`](../experiments/ch08_compression_and_watermarking.ipynb), [`ch08_rate_distortion_curve.png`](../experiments/figures/ch08_rate_distortion_curve.png), [`ch08_summary.tex`](latex/ch08_summary.tex), [`ch08_cheatsheet.tex`](latex/ch08_cheatsheet.tex).

### Chapter 9 — Morphological Image Processing
- **Scope & Sources:** Gonzalez & Woods (4e) Sec. 9.1–9.8 + Sonka Ch. 13 (structuring elements, binary & grayscale erosion/dilation/opening/closing, De Morgan duality, Hit-or-Miss, Lantuéjoul skeleton, geodesic reconstruction, top-hat/bottom-hat).
- **Module & Metrics:** [`src/dip/morphology.py`](../src/dip/morphology.py) (`505` LOC, `24` exports).
- **Core Mathematics & Engineering Safeguards:** Enforces reflection $\hat{B}$ inside dilation (`B[::-1, ::-1]`) so De Morgan duality $(A \oplus B)^c = A^c \ominus \hat{B}$ holds strictly even for asymmetric SEs (explicitly bridging `skimage.morphology.dilation`'s unreflected convention); ternary Hit-or-Miss (`1` FG, `0` BG, `-1` don't-care); lossless multi-scale Lantuéjoul skeleton subset reconstruction; 4-connected `cross_se(3)` complement border flooding in `fill_holes` preventing diagonal leaks across 8-connected boundaries; and grayscale white/black top-hat background-ramp removal.
- **Verification ([`tests/test_morphology.py`](../tests/test_morphology.py) — 4/4 tests):** Disk/diamond parity, asymmetric reflection duality, opening anti-extensivity / closing extensivity / idempotence, Hit-or-Miss + 28-px boundary + exact skeleton round-trip, exact `fill_holes`/`clear_border` parity vs. `scipy.ndimage` & `skimage`, and `1e-12` grayscale reconstruction & top-hat parity on `coins`.
- **Visual & Study Assets:** [`ch09_morphology.ipynb`](../experiments/ch09_morphology.ipynb), [`ch09_morphology_pipeline.png`](../experiments/figures/ch09_morphology_pipeline.png), [`ch09_summary.tex`](latex/ch09_summary.tex), [`ch09_cheatsheet.tex`](latex/ch09_cheatsheet.tex).

### Chapter 10 — Image Segmentation
- **Scope & Sources:** Gonzalez & Woods (4e) Sec. 10.1–10.7 + Sonka Ch. 6–7 (Marr-Hildreth LoG, Canny 4-stage detector, Hough lines, basic/Otsu/adaptive thresholding, region growing, K-means++, Tier-2 watershed & SLIC).
- **Module & Metrics:** [`src/dip/segmentation.py`](../src/dip/segmentation.py) (`536` LOC, `11` exports).
- **Core Mathematics & Engineering Safeguards:** Zero-sum LoG kernels & 4-pair opposite-sign crossings; full Canny pipeline exposing all 7 intermediate stages (`1e-12` quantized gradients preventing diagonal NMS tie-breaking jitter); atomic `np.add.at` voting in Hough $(r, c)$ accumulator recovering vertical, horizontal, and diagonal lines; maximum-between-class-variance Otsu matching `skimage` by tie-averaging max-$\sigma_B^2$ bins; and local Gaussian/mean/Niblack/Sauvola adaptive thresholding paired with $-\text{EDT}$ marker-controlled watershed to split touching blobs cleanly without over-segmentation.
- **Verification ([`tests/test_segmentation.py`](../tests/test_segmentation.py) — 4/4 tests):** `1e-12` LoG zero-sum, 1-px thin Canny loop parity vs. `skimage`/`cv2`, planted vertical/horizontal/diagonal Hough lines within $\pm 2\,\text{px}, \pm 2^\circ$, Otsu $\le 1/255$ parity vs. `skimage`, adaptive Gaussian IoU $> 0.85$ defeating ramp-corrupted Otsu by $> +0.25$, region growing, exact 3-band K-means centers, and 2-blob marker watershed + SLIC.
- **Visual & Study Assets:** [`ch10_segmentation.ipynb`](../experiments/ch10_segmentation.ipynb), [`ch10_segmentation_failures.png`](../experiments/figures/ch10_segmentation_failures.png), [`ch10_summary.tex`](latex/ch10_summary.tex), [`ch10_cheatsheet.tex`](latex/ch10_cheatsheet.tex).

### Chapter 11 — Feature Extraction
- **Scope & Sources:** Gonzalez & Woods (4e) Sec. 11.1–11.7 + Sonka Ch. 8 & 10 (Moore boundary tracing, chain codes, Fourier descriptors, region/Euler topology, Hu 7 moments, Haralick GLCM, SVD PCA, Harris corners, DoG scale space & SIFT+RANSAC benchmark).
- **Module & Metrics:** [`src/dip/features.py`](../src/dip/features.py) (`528` LOC, `15` exports).
- **Core Mathematics & Engineering Safeguards:** Moore-Neighbor tracing with Jacob's stopping rule and `(idx+4)%8` diagonal corner guard; modulo-8 rotation-invariant first differences & start-invariant shape number; complex Fourier descriptor normalization ($a(0)\!\leftarrow\!0$, modulus $/|a(1)|$) strictly invariant to translation, uniform scaling, rotation, and start shift; Euler $C_8 - H_4$; Hu's 7 central moments ($\phi_1..\phi_6$ similarity+mirror invariant vs. reflection sign-flipping $\phi_7$); `skimage`-aligned `(dr = round(d*sin), dc = round(d*cos))` GLCM coordinates; `svd_flip` sign-aligned SVD PCA; Harris $R = \det(M) - k(\operatorname{tr}M)^2$ separating corners ($R \gg 0$) from straight edges ($R < 0$); and vectorized 26-neighbor 3-D DoG extrema paired with `cv2.SIFT_create` + Lowe ratio + RANSAC alignment.
- **Verification ([`tests/test_features.py`](../tests/test_features.py) — 8/8 tests):** Closed contours & shape-number invariance, Fourier harmonic convergence & `1e-10` similarity invariance, disc/ring/bar Euler & eccentricity, `1e-12` `moments_hu` + $\phi_7$ reflection flip, `1e-12` GLCM/6 Haralick parity, `1e-10` `sklearn` PCA parity, zero edge false positives on Harris, and DoG/SIFT+RANSAC alignment within $\le 2.5\,\text{px}$.
- **Visual & Study Assets:** [`ch11_feature_extraction.ipynb`](../experiments/ch11_feature_extraction.ipynb), [`ch11_invariance_and_matching.png`](../experiments/figures/ch11_invariance_and_matching.png), [`ch11_summary.tex`](latex/ch11_summary.tex), [`ch11_cheatsheet.tex`](latex/ch11_cheatsheet.tex).

### Chapter 12 — Image Pattern Classification
- **Scope & Sources:** Gonzalez & Woods (4e) Sec. 12.1–12.7 + DIPUM3E Ch. 14 & Sonka Ch. 9 (zero-mean NCC, Minimum Distance Eq. 12-6, Optimum Bayes Gaussian LDA/QDA/Naive Bayes, analytical-backprop NumPy MLP + Adam, vectorized `im2col` `conv2d` & `maxpool2d` layers, PyTorch CNN, confusion matrix & macro-F1).
- **Module & Metrics:** [`src/dip/classification.py`](../src/dip/classification.py) (`737` LOC, `12` exports).
- **Core Mathematics & Engineering Safeguards:** Affine illumination-invariant NCC; Minimum Distance vs. covariance-aware `"pooled"` LDA (hyperplane $\mathbf{W}=\mathbf{M}\Sigma^{-1}$) and `"full"` QDA (`slogdet` + Mahalanobis quadratic boundaries) + shifted softmax stability; He/Xavier NumPy `MLPClassifierNumPy` trained with Adam; vectorized `sliding_window_view` (`im2col`) 4-D `conv2d` & argmax-routed `maxpool2d` backward passes; `CompactCNN` (`train_torch_cnn`) and `confusion_matrix_metrics` (`cm[y_true, y_pred]`, unweighted `macro_f1`).
- **Verification ([`tests/test_classification.py`](../tests/test_classification.py) — 5/5 tests):** `1e-9` NCC parity vs. `skimage` + `0.7*tpl+0.18` gain invariance, spherical MDC ($> 96\%$) vs. tilted LDA (cosine sim $> 0.995$, beating MDC by $> 0.15$) vs. concentric QDA ($> 90\%$, beating pooled by $> 0.30$) + `GaussianNB`, double-precision MLP central finite-difference gradient parity (`atol=1e-8, rtol=1e-7`) + $> 94\%$ `load_digits` test accuracy, `< 1e-8` finite diff AND `< 1e-12` PyTorch autograd parity (`stride=2, padding=1`) on `dx, dw, db` + `maxpool2d`, and PyTorch CNN `val_acc > 0.88` & `macro_f1 > 0.85`.
- **Visual & Study Assets:** [`ch12_classification_and_cnn.ipynb`](../experiments/ch12_classification_and_cnn.ipynb), [`ch12_classical_vs_cnn.png`](../experiments/figures/ch12_classical_vs_cnn.png), [`ch12_summary.tex`](latex/ch12_summary.tex), [`ch12_cheatsheet.tex`](latex/ch12_cheatsheet.tex).

---

## 4. Methodological Defense & Technical Q&A

1. **Q: Why implement from scratch in Python rather than using proprietary MATLAB toolboxes?**  
   *A:* Open-source Python removes proprietary runtime lock-in, builds reproducibly via Conda/`pip`/Docker (`environment.yml`, `Dockerfile`), enforces uniform 0-based C-order NumPy conventions across both scientific imaging (`SciPy`, `scikit-image`, `OpenCV`) and deep learning (`PyTorch`) stacks, and enables full CI testing on every commit under the MIT License.
2. **Q: How is the mathematical correctness of the clean-room implementations verified?**  
   *A:* Every module pairs deterministic mathematical invariants (Parseval energy, $H_{\text{LP}}+H_{\text{HP}}=1$, De Morgan duality, $D_8\le D_e\le D_4$, central finite differences $< 10^{-8}$) with direct cross-library parity assertions against `scipy`, `skimage`, `cv2`, `pywt`, `sklearn`, and double-precision `torch` autograd at $10^{-10}$ to $10^{-12}$ tolerances.
3. **Q: Which cross-library divergences proved most critical to document and test explicitly?**  
   *A:* Automated tests directly uncovered multiple convention mismatches: `scipy.ndimage` `mode="reflect"` duplicates border pixels (`mirror` matches `np.pad`), `skimage.restoration.wiener` performs Laplacian CLS regularization rather than scalar-$K$ Wiener, `skimage.morphology.dilation` omits $\hat{B}$ reflection, asymmetric Radon/FBP angle polarity errors cancel out on centered symmetric disks, and naive `np.arange(-P//2, P//2)` DFT grids break Hermitian symmetry on odd image dimensions.
4. **Q: How are deep learning architectures covered without relying solely on high-level framework calls?**  
   *A:* `MLPClassifierNumPy`, `conv2d_forward`/`conv2d_backward`, and `maxpool2d_forward`/`maxpool2d_backward` are derived and implemented directly in vectorized NumPy (`im2col` matrix products + Adam optimizer + argmax gradient routing), verified to `< 10^{-8}` against double-precision central finite differences and `< 10^{-12}` against PyTorch autograd alongside `train_torch_cnn`.

---

## 5. Reproducible Verification & Compilation Sequence

To reproduce the automated test suite, formatting checks, and printable LaTeX study booklets cleanly from `/home/wasim/dip-python-lab`:

```bash
conda activate dip

# 1. Execute full 12-chapter verification suite & static checks (~10s)
pytest -v
ruff format --check src tests experiments/*.ipynb
ruff check src tests experiments/*.ipynb

# 2. Rebuild individual chapter PDFs, printable master booklets & Overleaf bundle
make -C docs/latex all booklets zip
```

Comparative failure-mode visual benchmarks are available under `experiments/figures/` (including `ch04_wraparound_and_ringing.png`, `ch05_radon_fbp.png`, `ch06_color_spaces_and_eq.png`, `ch10_segmentation_failures.png`, and `ch12_classical_vs_cnn.png`), paired with the compiled chapter summaries and 1-page landscape reference sheets under `docs/latex/`.
