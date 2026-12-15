# Changelog

All notable milestones of **dip-python-lab** are documented in this file.

## [1.1.0] — 2026-12-15

Complete LaTeX study pack (Chapters 1–12 summaries + single-page landscape cheat sheets), Wednesday course methodology brief, and automated GitHub Release PDF publishing.

### Added & Improved
- **Chapters 1–12 LaTeX Study Guides & Cheat Sheets (`docs/latex/`):**
  - Portable TeX Live / Overleaf / Tectonic styling (`dip_study.sty`) and `Makefile` targets (`ch01`–`ch12`, `all`, `zip`, `clean`).
  - `12` comprehensive chapter summaries (`ch01_summary.tex`–`ch12_summary.tex`, 5–8 pages each) covering derivations, implementation pitfalls, module APIs, unit tests, embedded benchmark figures, and self-check solutions.
  - `12` single-page landscape cheat sheets (`ch01_cheatsheet.tex`–`ch12_cheatsheet.tex`, strictly 1 page `792 x 612 pts` each) verified with `tectonic` and `pdfinfo` (`0` overfull warnings) plus `dip-latex-overleaf.zip`.
- **Course Check-In & Technical Report (`docs/`):**
  - Added [`docs/wednesday_presentation_brief.md`](docs/wednesday_presentation_brief.md) with an executive methodology summary, timed presentation talk track, full chapter-by-chapter technical breakdown, Q&A defense, and live demo runbook.
- **Automated Release PDF Assets (`.github/workflows/release.yml`):**
  - Extended tag-triggered release CI to compile all `24` chapter PDFs, bundle `dip-python-lab-<tag>-study-pdfs.zip` and `dip-latex-overleaf.zip`, and attach them directly alongside Python wheel and sdist packages.

## [1.0.0] — 2026-12-14

First complete release covering all 12 chapters of Rafael C. Gonzalez & Richard E. Woods (*Digital Image Processing*, 4th ed., 2018) with automated invariants, library-parity checks, reproducible notebooks, and visual benchmarks.

### Added
- **Chapters 1–4 (`dip.utils`, `dip.fundamentals`, `dip.spatial`, `dip.frequency`):**
  - Safe `uint8`/`float64` contract, MSE/PSNR, synthetic phantoms, nearest/bilinear/bicubic interpolation, inverse affine transforms, 4/8 connected components, $D_e/D_4/D_8$ distance maps, point transforms, histogram equalization/matching, 2-D correlation/convolution + SVD rank-1 separable acceleration, Sobel/Laplacian/unsharp pipelines, $2M\times 2N$ zero-padded DFT filtering, homomorphic & notch filters, and 1-D radix-2 Cooley-Tukey FFT.
- **Chapters 5–8 (`dip.restoration`, `dip.color`, `dip.transforms`, `dip.compression`):**
  - Theoretical noise generators, contraharmonic & adaptive median filtering, motion/turbulence PSFs, inverse/Wiener/CLS deblurring, Radon transform & filtered backprojection, CMY/CMYK/HSI/CIE $L^*a^*b^*$ transforms, HSI vs. RGB equalization, Di Zenzo color vector edges, orthogonal DCT/DST/WHT/Haar/Slant bases, KLT PCA compaction, 2-D Haar FWT pyramid, Shannon entropy, Huffman/RLE/LZW/DPCM codecs, JPEG-like DCT rate-distortion, and spread-spectrum DCT watermarking.
- **Chapters 9–12 (`dip.morphology`, `dip.segmentation`, `dip.features`, `dip.classification`):**
  - Binary & grayscale morphology, Hit-or-Miss, Lantuéjoul skeletonization, geodesic reconstruction/hole-fill/clear-border, top-hat/bottom-hat, Marr-Hildreth LoG, Canny edge detector, Hough lines, Otsu & local adaptive thresholding, region growing, K-means, Moore boundary tracing, Freeman chain codes/shape number, Fourier descriptors, region & Hu 7-moment invariants, Haralick GLCM, SVD PCA subspace, Harris-Stephens corners, 3-D DoG extrema, NCC template matching, Minimum-Distance & Gaussian Bayes (pooled linear/QDA/diag) classifiers, from-scratch NumPy MLP & analytical `conv2d`/`maxpool2d` backpropagation, and PyTorch `CompactCNN`.
- **Engineering, Packaging & Release Infrastructure:**
  - `73` automated `pytest` tests across all 12 modules, `ruff` clean formatting/lint across `src/`, `tests/`, and all `12` notebooks, `12` high-resolution benchmark figures, `CITATION.cff`, and GitHub Actions CI + Release/GHCR automation.

## [0.1.0] — 2026-12-13

- Initial clean-room package scaffold (`src/dip/`, `tests/`, `experiments/`, `docs/`), MIT licensing, academic attribution policy, and Miniconda + VS Code development defaults.
