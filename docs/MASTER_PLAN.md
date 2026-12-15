# Master Execution Plan — Digital Image Processing in Python (Chapters 1–12)

> **Primary Spine:** Rafael C. Gonzalez & Richard E. Woods, *Digital Image Processing* (4th ed., Global Edition, 2018)  
> **Companion References:** Anil K. Jain (1989); Milan Sonka, Václav Hlaváč & Roger Boyle (2015); Gonzalez, Woods & Eddins (2020, conceptual/project spec only)  
> **Repository:** `/home/wasim/dip-python-lab` (`Python 3.11`, `dip` conda env, MIT License)

---

## 0. How Each Chapter Is Built (Standard 4-Stage Workflow)

Every chapter follows the exact same engineering loop so learning, verification, and GitHub portfolio output happen together:

1. **Stage A — Theory & Blank-Paper Derivation:** Read the chapter sections, derive core equations from first principles (consult Jain 1989 when Gonzalez skips proofs), and trace small numerical examples ($4\times 4$ matrices) by hand.
2. **Stage B — Clean-Room Module (`src/dip/<chapter>.py`):** Implement **Tier 1** core operators in pure NumPy/SciPy (with `to_float64` / `to_uint8` dtype safety, type hints, and docstrings); implement **Tier 2** key stages + benchmark against `scipy` / `skimage` / `cv2` / `pywt` / `sklearn` / `torch`.
3. **Stage C — Invariant & Parity Testing (`tests/test_<chapter>.py`):** Verify mathematical invariants (linearity, energy conservation, symmetry, residuals, bounds) and numerical parity (`np.allclose`) against reference libraries using `pytest` and `ruff`.
4. **Stage D — Experiment Notebook & GitHub Artifact (`experiments/`):** Build a reproducible notebook demonstrating failure cases, quantitative comparisons (PSNR/SSIM/MSE/runtime), export curated PNG figures to `experiments/figures/`, update `README.md`, commit, and `git push`.

---

## 1. Detailed Chapter-by-Chapter Blueprint (Chapters 1–12)

### Chapter 1 — Introduction & Engineering System Architecture
- **Status:** **Complete** ([docs/ch01_system_overview.md](ch01_system_overview.md), [src/dip/utils.py](../src/dip/utils.py))
- **Gonzalez 4e Scope (pp. 17–46):** Sec. 1.1–1.5 — $f(x, y)$ image model; low/mid/high-level processing; EM and non-EM imaging modalities; fundamental steps (Fig. 1.23); hardware/software components & storage budgets (Fig. 1.24).
- **Already Built:** Package structure (`pyproject.toml`, `environment.yml`, `LICENSE`, `ATTRIBUTION.md`), `dip` conda env + VS Code testing/Jupyter setup, `dip.utils` (`to_float64`, `to_uint8`, `mse`, `psnr`, synthetic phantoms), and [ch01_system_overview.md](ch01_system_overview.md) (Fig. 1.23 Mermaid diagram + storage budget).

---

### Chapter 2 — Digital Image Fundamentals
- **Status:** **Complete** ([src/dip/fundamentals.py](../src/dip/fundamentals.py), [tests/test_fundamentals.py](../tests/test_fundamentals.py), [ch02_fundamentals.ipynb](../experiments/ch02_fundamentals.ipynb))
- **Gonzalez 4e Scope (pp. 47–118):**
  - Sec. 2.1–2.3: Visual perception (Weber ratio, Mach bands, simultaneous contrast), EM spectrum, sensing & acquisition.
  - Sec. 2.4: Uniform sampling & quantization, spatial/intensity resolution, nearest/bilinear/bicubic interpolation.
  - Sec. 2.5: Pixel adjacency (4-, 8-, $m$-adjacency), connected components, distance metrics ($D_e, D_4, D_8$).
  - Sec. 2.6: Basic mathematical tools (array vs. matrix ops, linear vs. nonlinear, image arithmetic/averaging, set/logic ops, affine geometric transforms, forward vs. inverse mapping).
- **Companion Depth:** Jain Ch. 4 (2D sampling theorem, Nyquist/aliasing, Lloyd-Max optimal quantizer).
- **Implemented Module (`src/dip/fundamentals.py`):** `quantize`, `downsample`, `resize_nearest`, `resize_bilinear`, `resize_bicubic` (Catmull-Rom Keys kernel), `rotation_matrix`, `affine_transform` (inverse mapping eliminating forward-splat holes), `average_images`, `connected_components` (4/8 BFS), and `distance_map` ($D_e, D_4, D_8$).
- **Verified `pytest` Invariants (`8/8` passing):** Quantization bounds, raw decimation aliasing, `1e-12` nearest/bilinear parity vs. `skimage` & `cv2.INTER_LINEAR`, bicubic invariance/PSNR superiority, `1e-12` SciPy interior affine parity + singular-matrix guard, $K=16$ Gaussian noise variance reduction ($\sigma^2/16$), 4/8 component label parity, and $D_8 \le D_e \le D_4$ EDT parity.
- **Visual Output (`experiments/figures/`):**
  - `ch02_sampling_quantization_interpolation.png`: Zone-plate aliasing grid + 8-bit→2-bit false-contouring PSNR table + nearest vs. bilinear vs. bicubic zoom crop + inverse vs. forward rotation hole comparison.

---

### Chapter 3 — Intensity Transformations & Spatial Filtering
- **Status:** **Complete** ([src/dip/spatial.py](../src/dip/spatial.py), [tests/test_spatial.py](../tests/test_spatial.py), [ch03_spatial_filtering.ipynb](../experiments/ch03_spatial_filtering.ipynb))
- **Gonzalez 4e Scope (pp. 119–202):**
  - Sec. 3.2: Negative, log, power-law (gamma), piecewise linear contrast stretching, intensity-level & bit-plane slicing.
  - Sec. 3.3: Global histogram equalization, histogram matching (specification), local histogram processing, local mean/variance enhancement.
  - Sec. 3.4: Spatial correlation vs. convolution, border padding, separable kernels via SVD rank-1 decomposition.
  - Sec. 3.5: Smoothing filters (box, Gaussian, order-statistic: median, min, max).
  - Sec. 3.6–3.8: Sharpening (Laplacian, unsharp masking, highboost, Sobel gradient), DoG/bandpass spatial filters from lowpass, combined spatial enhancement pipeline.
- **Companion Depth:** DIPUM3E Ch. 3 (conceptual project specs only).
- **Implemented Module (`src/dip/spatial.py`, 24 exports):** `negative`, `log_transform`, `gamma_transform`, `contrast_stretch`, `bit_plane_slice`, `reconstruct_from_bit_planes`, `histogram_equalize`, `histogram_match`, `local_histogram_equalize`, `box_kernel`, `local_statistics_enhance`, `pad_image`, `correlate2d`, `convolve2d`, `separate_kernel`, `is_separable`, `convolve2d_separable`, `order_statistic_filter`, `gaussian_kernel`, `dog_bandpass_kernel`, `laplacian_kernel`, `sobel_gradients`, `unsharp_mask`, and `combine_spatial_enhancement` (all 8 Gonzalez Sec. 3.8 stages).
- **Verified `pytest` Invariants (`11/11` passing):** Transform identities, threshold boundaries, lossless 8-plane recovery, MSB vs. LSB PSNR bounds, local HE / local-stat dark-feature lift, `1e-12` parity vs. `scipy.signal` / `scipy.ndimage` / `cv2.filter2D`, SVD separable equivalence vs. non-separable Laplacian guard, order-statistic impulse PSNR superiority, and all Sec. 3.8 intermediate outputs.
- **Visual Output (`experiments/figures/`):**
  - `ch03_spatial_enhancement.png`: Global vs. local histogram equalization, salt-and-pepper noise (Gaussian blur failure vs. median filter success), and full Sec. 3.8 multi-step enhancement pipeline.

---

### Chapter 4 — Filtering in the Frequency Domain
- **Status:** **Complete** ([src/dip/frequency.py](../src/dip/frequency.py), [tests/test_frequency.py](../tests/test_frequency.py), [ch04_frequency_filtering.ipynb](../experiments/ch04_frequency_filtering.ipynb))
- **Gonzalez 4e Scope (pp. 203–316):**
  - Sec. 4.1–4.6: Sampling & continuous/discrete Fourier transforms, 2-D DFT & IDFT, properties (periodicity, conjugate symmetry, centering $(-1)^{x+y}$, convolution theorem, Parseval energy).
  - Sec. 4.7: Zero-padding to $P \ge A + C - 1, Q \ge B + D - 1$ (typical $2M \times 2N$), wraparound error elimination, spatial-vs-frequency kernel conversion (`freqz2`-style centering).
  - Sec. 4.8–4.9: Ideal, Butterworth, and Gaussian lowpass & highpass filters; frequency-domain Laplacian; unsharp/highboost; **homomorphic filtering** ($f = i \cdot r$ illumination/reflectance separation).
  - Sec. 4.10–4.11: Bandreject, bandpass, and notch filtering (periodic interference removal); Cooley–Tukey 1D radix-2 FFT + row-column 2D FFT prototype.
- **Companion Depth:** Jain Ch. 2 & 5 (circulant matrix diagonalization by DFT, unitary DFT properties).
- **Build Strategy (Tier 1 Core + Tier 2 Radix-2 FFT):**
  - **From-Scratch:** `fft2_centered` / `ifft2_centered`, `padded_shape` ($2M\times 2N$), `frequency_filter(image, H, pad=True)`, `ideal_lowpass`, `butterworth_lowpass`, `gaussian_lowpass` + `highpass` complements, `laplacian_freq_filter`, `homomorphic_filter`, `notch_reject_filter`, and an educational 1D radix-2 Cooley-Tukey `fft1d_radix2` (for $N = 2^k$).
  - **Reference Benchmark:** `numpy.fft.fft2` / `scipy.fft.fft2`, and `dip.spatial.convolve2d` (for convolution theorem equivalence!).
- **Required `pytest` Invariants:**
  - `fft1d_radix2` matches `np.fft.fft` to `1e-12` on power-of-2 signals.
  - Parseval theorem: $\sum |f|^2 \approx \frac{1}{MN} \sum |F|^2$.
  - Real-input Hermitian symmetry: filtered spatial output imaginary residual `< 1e-10`.
  - **Spatial-vs-Frequency Equivalence:** `frequency_filter` with zero-padded spatial Gaussian kernel equals `dip.spatial.convolve2d` (`atol=1e-10`), while `pad=False` reproduces circular wraparound error!
- **GitHub Visual Output (`experiments/figures/`):**
  - `ch04_wraparound_and_ringing.png`: Unpadded circular wraparound vs. $2M\times 2N$ zero-padded output + Ideal vs. Butterworth ($n=2$) vs. Gaussian Gibbs ringing comparison + periodic moire notch removal + homomorphic illumination flattening.

---

### Chapter 5 — Image Restoration and Reconstruction
- **Status:** **Complete** ([src/dip/restoration.py](../src/dip/restoration.py), [tests/test_restoration.py](../tests/test_restoration.py), [ch05_restoration.ipynb](../experiments/ch05_restoration.ipynb))
- **Gonzalez 4e Scope (pp. 317–398):**
  - Sec. 5.1–5.2: Degradation model $g = H f + \eta$; noise PDFs (Gaussian, Rayleigh, Erlang/Gamma, Exponential, Uniform, Impulse/salt-and-pepper).
  - Sec. 5.3: Spatial noise restoration (arithmetic, geometric, harmonic, contraharmonic mean; median, max, min, midpoint, alpha-trimmed mean; adaptive local noise reduction & adaptive median).
  - Sec. 5.4–5.6: Periodic noise reduction; linear position-invariant degradations; atmospheric turbulence & uniform linear motion blur PSF estimation.
  - Sec. 5.7–5.10: Direct inverse filtering (and radius-limited cutoff), **Wiener (MMSE) filter**, **Constrained Least Squares (Tikhonov/Laplacian regularized) filter**, Geometric Mean filter.
  - Sec. 5.11: Computed tomography (CT), **Radon transform**, **Fourier-Slice Theorem**, and **Filtered Backprojection (FBP)** with Ram-Lak / Hann windowing.
- **Companion Depth:** Jain Ch. 8 (Wiener orthogonality principle, CLS linear algebra, iterative/Lucy-Richardson/Kalman overview) & Jain Ch. 10 (Radon transform & projection theorem rigor).
- **Build Strategy (Tier 1 Core + Tier 2 Radon/FBP):**
  - **From-Scratch:** All noise generators (`add_noise`), nonlinear spatial filters (`contraharmonic_mean`, `alpha_trimmed_mean`, `adaptive_median_filter`), degradation PSFs (`motion_blur_psf`, `turbulence_otf`), `inverse_filter`, `wiener_filter`, `cls_filter`, and parallel-beam `radon_transform` + `filtered_backprojection` on Shepp-Logan phantom.
  - **Reference Benchmark:** `skimage.util.random_noise`, `skimage.restoration.wiener` / `richardson_lucy`, `skimage.transform.radon` / `iradon`.
- **Required `pytest` Invariants:**
  - Empirical sample mean/variance of generated noise arrays match theoretical PDF moments within statistical tolerance.
  - Contraharmonic filter ($Q > 0$ removes pepper, $Q < 0$ removes salt); adaptive median preserves sharp details better than fixed large median.
  - Noise-free deconvolution ($K=0$ / $\gamma=0$) recovers exact image (`PSNR > 50 dB`); noisy inverse filter diverges while Wiener & CLS remain bounded and monotonically improve PSNR at tuned $K / \gamma$.
  - FBP with ramp filter eliminates $1/r$ blurring seen in unfiltered backprojection on `skimage.data.shepp_logan_phantom()`.
- **GitHub Visual Output (`experiments/figures/`):**
  - `ch05_deblurring_benchmark.png`: Inverse blow-up vs. Wiener vs. CLS across SNR levels (`10 dB, 20 dB, 30 dB`) with quantitative PSNR/SSIM table.
  - `ch05_radon_fbp.png`: Shepp-Logan sinogram $\rightarrow$ Unfiltered Backprojection vs. Ramp-Filtered Backprojection.

---

### Chapter 6 — Color Image Processing
- **Status:** **Complete** ([src/dip/color.py](../src/dip/color.py), [tests/test_color.py](../tests/test_color.py), [ch06_color_processing.ipynb](../experiments/ch06_color_processing.ipynb))
- **Gonzalez 4e Scope (pp. 399–462):**
  - Sec. 6.1–6.3: Color fundamentals (CIE tristimulus, chromaticity), color models (**RGB**, **CMY/CMYK**, **HSI**, **CIE $L^*a^*b^*$**), pseudocolor intensity slicing & gray-to-color mapping.
  - Sec. 6.4–6.8: Full-color transformations, tone/color balance, **histogram equalization in HSI intensity vs. per-channel RGB**, smoothing/sharpening in HSI vs. RGB, Di Zenzo **RGB vector-space color gradient**, color segmentation (Euclidean/Mahalanobis in RGB), noise in color channels.
- **Companion Depth:** Sonka Ch. 2.4 (color spaces, palette images, color constancy).
- **Build Strategy (Tier 1 Core + Library Benchmark):**
  - **From-Scratch:** `rgb_to_hsi` / `hsi_to_rgb` (Gonzalez exact trigonometric formulas!), `rgb_to_cmy` / `rgb_to_cmyk`, `rgb_to_lab` (via CIE XYZ D65), `pseudocolor_slice`, `color_histogram_equalize` (preserving hue/saturation via HSI), and `color_vector_gradient` (Di Zenzo tensor eigenvalues).
  - **Reference Benchmark:** `skimage.color` (`rgb2hsv`, `rgb2lab`, `lab2rgb`), `cv2.cvtColor` (explicitly guarding against OpenCV `BGR` ordering and `H in [0, 179]`!).
- **Required `pytest` Invariants:**
  - `hsi_to_rgb(rgb_to_hsi(img))` round-trip error `< 1e-10` (including edge cases: pure gray $R=G=B$, pure black $I=0$, pure primaries).
  - `rgb_to_lab` matches `skimage.color.rgb2lab` (`atol=1e-4`).
  - Histogram equalization on HSI intensity preserves exact Hue channel (no false color shifts unlike naive per-channel RGB equalization!).
- **GitHub Visual Output (`experiments/figures/`):**
  - `ch06_color_spaces_and_eq.png`: Naive per-channel RGB equalization (hue shift failure) vs. HSI intensity equalization + Di Zenzo color gradient vs. grayscale luminance gradient.

---

### Chapter 7 — Wavelet and Other Image Transforms
- **Status:** **Complete** ([src/dip/transforms.py](../src/dip/transforms.py), [tests/test_transforms.py](../tests/test_transforms.py), [ch07_transforms_and_wavelets.ipynb](../experiments/ch07_transforms_and_wavelets.ipynb))
- **Gonzalez 4e Scope (pp. 463–538):**
  - Sec. 7.1–7.5: Matrix-based separable unitary transforms ($T = A F B$), basis images, correlation, time-frequency tiling.
  - Sec. 7.6–7.9: Discrete Cosine Transform (**DCT**), Discrete Sine Transform (**DST**), **Walsh-Hadamard Transform (WHT)**, **Slant Transform**, **Haar Transform** (matrix form).
  - Sec. 7.10: Subband coding, multiresolution scaling/wavelet basis, **2-D Fast Wavelet Transform (FWT / DWT)** and inverse reconstruction.
- **Companion Depth:** Jain Ch. 5 (Karhunen–Loève Transform / KLT optimality, SVD outer-product expansion, unitary energy compaction proofs).
- **Build Strategy (Tier 1 Matrix Transforms + Tier 2 2D DWT):**
  - **From-Scratch:** `dct2_matrix`, `hadamard_matrix`, `haar_matrix`, `klt_blocks` (data-driven covariance eigenvectors on $8\times 8$ patches!), and 1-level / $L$-level 2-D Haar filter-bank `dwt2_haar` / `idwt2_haar`.
  - **Reference Benchmark:** `scipy.fft.dctn` / `idctn`, `scipy.linalg.hadamard`, `pywt.dwt2` / `pywt.wavedec2` (including `db4`/`sym4` comparisons).
- **Required `pytest` Invariants:**
  - Orthogonality/unitarity: $A A^T = I$ to `< 1e-12` for DCT, Hadamard, Haar, and KLT basis matrices.
  - Perfect reconstruction: inverse transforms recover input to `< 1e-12`, and `dct2_matrix` matches `scipy.fft.dctn(..., norm="ortho")`.
  - Energy conservation (Parseval) and monotonic compaction ranking (KLT $\ge$ DCT $\ge$ Haar/WHT on natural images when keeping top $k\%$ coefficients!).
- **GitHub Visual Output (`experiments/figures/`):**
  - `ch07_basis_and_compaction.png`: $8\times 8$ basis image grids (DCT, WHT, Haar, KLT) + Energy Compaction PSNR curve (retaining 5%, 10%, 25% coefficients across KLT, DCT, DFT, Haar).

---

### Chapter 8 — Image Compression and Watermarking
- **Status:** **Complete** ([src/dip/compression.py](../src/dip/compression.py), [tests/test_compression.py](../tests/test_compression.py), [ch08_compression_and_watermarking.ipynb](../experiments/ch08_compression_and_watermarking.ipynb))
- **Gonzalez 4e Scope (pp. 539–634):**
  - Sec. 8.1: Coding, spatial/temporal, and psychovisual redundancy; Shannon entropy $H = -\sum p_k \log_2 p_k$; fidelity criteria.
  - Sec. 8.2–8.8: **Huffman coding**, Golomb coding, **Arithmetic coding** (concept/prototype), LZW, **Run-Length Encoding (RLE)**, bit-plane coding.
  - Sec. 8.9–8.12: **Block Transform Coding (JPEG-like $8\times 8$ DCT + luminance quantization matrix + zigzag + RLE/Huffman)**, Predictive coding (**DPCM**), Wavelet coding (quantized DWT subbands), basic spatial/DCT **digital watermarking** (invisible robust vs. fragile).
- **Companion Depth:** Jain Ch. 11 (Rate-distortion theory, bit allocation, DPCM analysis).
- **Build Strategy (Tier 1 Core Coders + Tier 2 JPEG Block Codec):**
  - **From-Scratch:** `image_entropy`, `huffman_encode` / `huffman_decode`, `rle_encode` / `rle_decode`, `lzw_encode` / `lzw_decode`, `dpcm_encode` / `dpcm_decode`, `jpeg_like_compress` / `jpeg_like_decompress` ($8\times 8$ DCT + standard JPEG luminance quantization table scaled by quality factor + zigzag scan), `wavelet_compress_quantized`, and DCT/LSB digital watermark embed/detect helpers.
  - **Reference Benchmark:** `PIL` JPEG encoder across quality factors (`q=10..95`) for empirical Rate-Distortion comparison.
- **Required `pytest` Invariants:**
  - Prefix-free property of generated Huffman codes + average bit length satisfies Shannon bounds $H \le L_{\text{avg}} < H + 1$.
  - **Lossless Round-Trip:** Huffman, RLE, and lossless DPCM decode bit-for-bit identically to input (`np.array_equal`).
  - JPEG-like codec monotonicity: higher quality factor $\rightarrow$ higher bitrate (bpp) and higher PSNR/SSIM; blocking artifact visibility at extreme compression ($q=10$).
- **GitHub Visual Output (`experiments/figures/`):**
  - `ch08_rate_distortion_curve.png`: Bitrate (bpp) vs. PSNR/SSIM curves comparing $8\times 8$ DCT block coding vs. Wavelet coefficient thresholding vs. DPCM, plus $8\times 8$ blocking-artifact zoom grid.

---

### Chapter 9 — Morphological Image Processing
- **Status:** **Complete** ([src/dip/morphology.py](../src/dip/morphology.py), [tests/test_morphology.py](../tests/test_morphology.py), [ch09_morphology.ipynb](../experiments/ch09_morphology.ipynb))
- **Gonzalez 4e Scope (pp. 635–698):**
  - Sec. 9.1–9.4: Structuring elements, set reflection/translation, **binary erosion & dilation**, duality, **opening & closing**, **Hit-or-Miss transform**.
  - Sec. 9.5–9.7: Boundary extraction ($A - (A \ominus B)$), region/hole filling, connected components via iterative dilation, convex hull, thinning/thickening, skeletons, pruning.
  - Sec. 9.6: **Morphological reconstruction** (geodesic dilation/erosion, opening by reconstruction, clearing border objects, automatic hole fill).
  - Sec. 9.8: **Grayscale morphology** (grayscale erosion/dilation/opening/closing, morphological smoothing, morphological gradient, **top-hat & bottom-hat** transforms for uneven-background normalization, granulometry).
- **Companion Depth:** Sonka Ch. 13 (four morphological principles, skeletons/SKIZ, granulometry).
- **Build Strategy (Tier 1 Core + Reconstruction):**
  - **From-Scratch:** `binary_erode`, `binary_dilate`, `binary_open`, `binary_close`, `hit_or_miss`, `extract_boundary`, `fill_holes`, `geodesic_dilate` / `morphological_reconstruction`, `grayscale_erode` / `grayscale_dilate`, `top_hat` / `bottom_hat`.
  - **Reference Benchmark:** `skimage.morphology` (`binary_erosion`, `binary_dilation`, `reconstruction`, `white_tophat`, `black_tophat`) and `cv2.morphologyEx`.
- **Required `pytest` Invariants:**
  - Exact parity (`np.array_equal` / `np.allclose`) with `skimage.morphology` on arbitrary structuring elements (`square`, `cross`, `disk`).
  - Algebraic properties: opening idempotence ($(A \circ B) \circ B = A \circ B$), anti-extensivity of opening ($A \circ B \subseteq A$), extensivity of closing ($A \subseteq A \bullet B$), and erosion-dilation duality.
- **GitHub Visual Output (`experiments/figures/`):**
  - `ch09_morphology_pipeline.png`: Noisy binary mask cleanup (opening/closing + hole fill + border clearing) + grayscale white top-hat correcting severe uneven background illumination on `skimage.data.coins()` / `rice`-style objects.

---

### Chapter 10 — Image Segmentation
- **Status:** **Complete** ([src/dip/segmentation.py](../src/dip/segmentation.py), [tests/test_segmentation.py](../tests/test_segmentation.py), [ch10_segmentation.ipynb](../experiments/ch10_segmentation.ipynb))
- **Gonzalez 4e Scope (pp. 699–810):**
  - Sec. 10.1–10.2: Point/line/edge detection, **Marr-Hildreth (LoG zero-crossings)**, **Canny edge detector** (Gaussian smooth $\rightarrow$ gradient magnitude/angle $\rightarrow$ non-maximum suppression $\rightarrow$ double threshold & hysteresis linking), **Hough transform** (parameter-space line detection).
  - Sec. 10.3: Basic global thresholding, **Otsu's optimum global thresholding** (maximizing between-class variance $\sigma_B^2$), variable/local & moving-average thresholding.
  - Sec. 10.4–10.7: Region growing, split & merge, **K-means clustering & SLIC superpixels**, **Graph cuts**, **Morphological watersheds** (distance transform + marker-controlled watershed to fix over-segmentation).
- **Companion Depth:** Sonka Ch. 6 & Ch. 7 (active contours / Snakes, Level Sets, Mean Shift, Graph Cut energy minimization — crucial MSc *Advanced Image Processing* depth!).
- **Build Strategy (Tier 1 Core Detectors/Otsu/Hough + Tier 2/3 Advanced Segmentation):**
  - **From-Scratch:** `canny_edge_detector` (all 4 stages cleanly exposed!), `hough_lines`, `otsu_threshold` (histogram variance maximization), `adaptive_threshold`, `region_growing`, `kmeans_segment`.
  - **Library-First + Comparative Benchmark (Tier 2/3):** `skimage.segmentation` (`slic`, `watershed`, `active_contour`, `chan_vese`, `morphological_chan_vese`), `cv2.Canny` / `cv2.HoughLines`.
- **Required `pytest` Invariants:**
  - `otsu_threshold` matches `skimage.filters.threshold_otsu` (exact bin or $\pm 1/255$ tolerance) and verifies bimodal synthetic separation.
  - `canny_edge_detector` produces 1-pixel-thin connected edges on synthetic step/box edges with zero response on constant images.
  - `hough_lines` recovers exact synthetic line angles $\theta$ and offsets $\rho$ within grid resolution.
- **GitHub Visual Output (`experiments/figures/`):**
  - `ch10_segmentation_failures.png`: Global Otsu failing under uneven illumination vs. adaptive/top-hat + Otsu; naive watershed over-segmentation vs. marker-controlled watershed on overlapping coins/cells; SLIC/active contour comparison.

---

### Chapter 11 — Feature Extraction
- **Status:** **Complete** (`src/dip/features.py`, `tests/test_features.py`, `experiments/ch11_feature_extraction.ipynb`, `experiments/figures/ch11_invariance_and_matching.png`) (`src/dip/features.py`, `tests/test_features.py`)
- **Gonzalez 4e Scope (pp. 811–902):**
  - Sec. 11.1–11.3: Boundary tracing, Freeman **chain codes** (first difference for rotation invariance), polygonal approximation, **Fourier descriptors** (translation/scale/rotation normalization).
  - Sec. 11.4–11.5: Region descriptors (area, perimeter, compactness, circularity, eccentricity, Euler number), **GLCM texture descriptors** (contrast, homogeneity, energy, correlation), **Hu's 7 moment invariants**, **PCA** eigen-image projection & reconstruction.
  - Sec. 11.6–11.7: **Harris-Stephens corner detector**, MSER, **Scale-Invariant Feature Transform (SIFT)** (DoG scale-space extrema, keypoint orientation, 128-D descriptor).
- **Companion Depth:** Sonka Ch. 8 (Shape representation & description) & Ch. 10.2–10.3 (SIFT + RANSAC geometric verification!).
- **Build Strategy (Tier 1 Descriptors/PCA/Harris + Tier 2 DoG/SIFT + RANSAC):**
  - **From-Scratch:** `freeman_chain_code`, `fourier_descriptors`, `hu_moments`, `glcm_features`, `pca_fit_transform`, `harris_corners`, plus a clean **DoG scale-space detector** stage for SIFT intuition.
  - **Reference Benchmark:** `skimage.measure.moments_hu`, `skimage.feature.graycomatrix` / `corner_harris`, `sklearn.decomposition.PCA`, `cv2.SIFT_create` + BFMatcher + RANSAC homography.
- **Required `pytest` Invariants:**
  - `hu_moments` match `skimage.measure.moments_hu` (`atol=1e-10`) and remain invariant (in log-abs form) across rotation and uniform scaling.
  - `pca_fit_transform` explains variance matching `sklearn.decomposition.PCA` eigenvalues (`atol=1e-10`) and reconstructs cleanly as $k \to d$.
  - `harris_corners` detects exact synthetic checkerboard/square corners and suppresses straight edges ($\lambda_1 \gg \lambda_2$).
- **GitHub Visual Output (`experiments/figures/`):**
  - `ch11_invariance_and_matching.png`: Fourier descriptor reconstruction as harmonic count $K$ drops ($64 \to 16 \to 4$), Hu moment invariance table under rotation/scale, and Harris + SIFT + RANSAC keypoint matching across rotated/scaled image pairs.

---

### Chapter 12 — Image Pattern Classification
- **Status:** **Complete** (`src/dip/classification.py`, `tests/test_classification.py`, `experiments/ch12_classification_and_cnn.ipynb`, `experiments/figures/ch12_classical_vs_cnn.png`)
- **Gonzalez 4e Scope (pp. 903–994):**
  - Sec. 12.1–12.4: Pattern vectors, **minimum-distance classifier**, template correlation matching, **optimum Bayes Gaussian statistical classifier** (linear/quadratic decision boundaries).
  - Sec. 12.5–12.7: Fully connected deep neural networks (scalar + **matrix backpropagation** derivation!), **Deep Convolutional Neural Networks** (convolution & pooling backprop), practical training details.
- **Companion Depth:** DIPUM3E Ch. 14 (fast distance computation, classical vs. CNN experiments) & Sonka Ch. 9 (SVM, boosting, random forests).
- **Build Strategy (Tier 1 Classical + Micro-Backprop; Tier 2 PyTorch CNN):**
  - **From-Scratch (NumPy):** `template_match_ncc`, `MinimumDistanceClassifier`, `GaussianBayesClassifier` (`"full"`, `"pooled"`, `"diag"`), `MLPClassifierNumPy` (He/Xavier + Adam), vectorized `im2col` `conv2d_forward`/`conv2d_backward`, `maxpool2d_forward`/`maxpool2d_backward` (verified with double-precision finite-difference and PyTorch autograd parity checks), and `confusion_matrix_metrics`.
  - **Library / Deep Learning Benchmark:** `sklearn` (SVM / Random Forest / Naive Bayes on Ch. 11 GLCM + Hu + PCA features) vs. `PyTorch` (`torch` / `torchvision` CNN trained on a compact open benchmark dataset such as `sklearn.datasets.load_digits` or `torchvision.datasets` FashionMNIST/CIFAR subset).
- **Required `pytest` Invariants:**
  - `GaussianBayesClassifier` recovers exact linear boundary on equal-covariance synthetic Gaussians and achieves $>95\%$ accuracy on well-separated clusters.
  - **Finite-Difference Gradient Check:** NumPy MLP & `conv2d_backward` analytical gradients match numerical central-difference gradients within `1e-7`.
  - End-to-end classification smoke test: PyTorch CNN training step decreases cross-entropy loss reliably on synthetic/digits batch.
- **GitHub Visual Output (`experiments/figures/`):**
  - `ch12_classical_vs_cnn.png`: Bayes quadratic/linear decision boundaries on 2D features + Classical Handcrafted Features (Ch. 11 + Bayes/SVM) vs. PyTorch CNN accuracy, confusion matrices, and learned first-layer filter visualization.

---

## 2. Project Completion & Publication Record

All 12 textbook chapters specified in this blueprint have been implemented, verified, and published:

1. **Core Engineering Modules (`src/dip/`, Chapters 1–12):** `12` self-contained clean-room modules (`5,383` lines, `203` exports) passing Ruff formatting/lint and GitHub Actions CI.
2. **Quantitative Verification (`tests/`, `73/73` passing):** Automated unit test suites verifying mathematical invariants and numerical parity (`1e-10`–`1e-12`) against `scipy`, `skimage`, `cv2`, `pywt`, `sklearn`, and `torch`.
3. **Experimental Benchmarks (`experiments/`):** `12` Jupyter notebooks and `12` visual failure-mode/benchmark PNG grids under `experiments/figures/`.
4. **Formal Documentation, LaTeX Compendium & Releases:**
   - Architecture & Technical Report: [docs/technical_report.md](technical_report.md)
   - Portable Study Guides & Printable Booklets: [docs/latex/Makefile](latex/Makefile) (`12` chapter summaries, `12` landscape cheat sheets, master booklet targets, and Overleaf bundle)
   - GitHub Releases & Packages: Tagged releases (`v1.0.0`, `v1.1.0`) with automated wheels, GHCR container images, compiled study PDFs, and Overleaf archive assets.
