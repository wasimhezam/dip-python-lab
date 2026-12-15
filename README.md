# dip-python-lab

[![CI](https://github.com/wasimhezam/dip-python-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/wasimhezam/dip-python-lab/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/wasimhezam/dip-python-lab?display_name=tag)](https://github.com/wasimhezam/dip-python-lab/releases)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Clean-room Python 3.11+ implementations, invariant test suites, and reproducible visual benchmarks for Master's **Digital Image Processing** based on Rafael C. Gonzalez & Richard E. Woods (*Digital Image Processing*, 4th Edition, 2018).

> **Open-Source Design Choice:** Built strictly with open-source Python (`NumPy`, `SciPy`, `scikit-image`, `OpenCV`, `PyWavelets`, `scikit-learn`, `PyTorch`, `Matplotlib`) to avoid proprietary runtime/toolbox licensing lock-in and guarantee full reproducibility.

---

## Repository Architecture

```text
dip-python-lab/
├── pyproject.toml              # Package config, dependencies, pytest & ruff settings
├── environment.yml             # Reproducible conda environment (name: dip)
├── LICENSE                     # MIT License (code only)
├── ATTRIBUTION.md              # Scholarly citations & clean-room copyright policy
├── CHANGELOG.md                # Release history & 12-chapter milestones
├── CITATION.cff                # GitHub citation metadata ("Cite this repository")
├── Dockerfile                  # Reproducible OCI container image for GHCR Packages
├── .github/workflows/          # GitHub Actions CI, Release & GHCR package automation
├── docs/                       # Roadmap, MATLAB pitfalls, presentation brief & LaTeX guides
│   └── latex/                  # Portable .tex summaries, cheat sheets & Makefile (Ch. 1–12)
├── src/dip/                    # From-scratch NumPy/SciPy modules organized by chapter
│   ├── utils.py                # Safe dtype scaling, synthetic phantoms, MSE/PSNR/SSIM
│   ├── fundamentals.py         # Ch 2: sampling, quantization, interpolation, connectivity, distance
│   ├── spatial.py              # Ch 3: point ops, histogram eq/matching, 2D conv/corr, separable filters
│   ├── frequency.py            # Ch 4: 2D DFT, 2Mx2N padding, LP/HP, Laplacian, homomorphic, notch, FFT
│   ├── restoration.py          # Ch 5: noise PDFs, adaptive median, Wiener/CLS, Radon & FBP
│   ├── color.py                # Ch 6: CMY/CMYK, HSI, CIE Lab, pseudocolor, HSI eq, Di Zenzo edges
│   ├── transforms.py           # Ch 7: DCT/DST/WHT/Haar/Slant, KLT PCA, 2D Haar FWT pyramid
│   ├── compression.py          # Ch 8: entropy, Huffman, RLE/LZW, DPCM, JPEG-like DCT, watermark
│   ├── morphology.py           # Ch 9: binary/gray morph, Hit-or-Miss, reconstruction, top-hat
│   ├── segmentation.py         # Ch 10: LoG/Canny, Hough, Otsu, adaptive, region grow, K-means
│   ├── features.py             # Ch 11: Moore boundary, chain/Fourier, Hu, GLCM, PCA, Harris, DoG
│   └── classification.py       # Ch 12: template NCC, Min-Dist, Bayes, NumPy MLP/Conv2D, PyTorch CNN
├── tests/                      # Automated pytest checks (math invariants + library parity)
└── experiments/                # Reproducible notebooks & failure-mode figure grids
```

---

## Chapter Progress (Gonzalez & Woods, 4e)

| Chapter | Topic | Module | Status |
| :---: | :--- | :--- | :--- |
| 1 | Introduction & Engineering Setup | `dip.utils` · [Overview](docs/ch01_system_overview.md) · [TeX Summary](docs/latex/ch01_summary.tex) · [Cheat Sheet](docs/latex/ch01_cheatsheet.tex) | Complete (6 tests) |
| 2 | Digital Image Fundamentals | `dip.fundamentals` · [TeX Summary](docs/latex/ch02_summary.tex) · [Cheat Sheet](docs/latex/ch02_cheatsheet.tex) | Complete (8 tests) |
| 3 | Intensity Transformations & Spatial Filtering | `dip.spatial` · [TeX Summary](docs/latex/ch03_summary.tex) · [Cheat Sheet](docs/latex/ch03_cheatsheet.tex) | Complete (11 tests) |
| 4 | Filtering in the Frequency Domain | `dip.frequency` · [TeX Summary](docs/latex/ch04_summary.tex) · [Cheat Sheet](docs/latex/ch04_cheatsheet.tex) | Complete (7 tests) |
| 5 | Image Restoration and Reconstruction | `dip.restoration` · [TeX Summary](docs/latex/ch05_summary.tex) · [Cheat Sheet](docs/latex/ch05_cheatsheet.tex) | Complete (4 tests) |
| 6 | Color Image Processing | `dip.color` · [TeX Summary](docs/latex/ch06_summary.tex) · [Cheat Sheet](docs/latex/ch06_cheatsheet.tex) | Complete (7 tests) |
| 7 | Wavelet and Other Image Transforms | `dip.transforms` · [TeX Summary](docs/latex/ch07_summary.tex) · [Cheat Sheet](docs/latex/ch07_cheatsheet.tex) | Complete (4 tests) |
| 8 | Image Compression and Watermarking | `dip.compression` · [TeX Summary](docs/latex/ch08_summary.tex) · [Cheat Sheet](docs/latex/ch08_cheatsheet.tex) | Complete (5 tests) |
| 9 | Morphological Image Processing | `dip.morphology` · [TeX Summary](docs/latex/ch09_summary.tex) · [Cheat Sheet](docs/latex/ch09_cheatsheet.tex) | Complete (4 tests) |
| 10 | Image Segmentation | `dip.segmentation` · [TeX Summary](docs/latex/ch10_summary.tex) · [Cheat Sheet](docs/latex/ch10_cheatsheet.tex) | Complete (4 tests) |
| 11 | Feature Extraction | `dip.features` · [TeX Summary](docs/latex/ch11_summary.tex) · [Cheat Sheet](docs/latex/ch11_cheatsheet.tex) | Complete (8 tests) |
| 12 | Image Pattern Classification | `dip.classification` · [TeX Summary](docs/latex/ch12_summary.tex) · [Cheat Sheet](docs/latex/ch12_cheatsheet.tex) | Complete (5 tests) |

**All 12 chapters complete — 73/73 automated `pytest` invariants & library-parity checks passing.**

See [docs/MASTER_PLAN.md](docs/MASTER_PLAN.md) for the complete 12-chapter specification (sections, companion depth, tests, and GitHub artifacts), [docs/chapter_roadmap.md](docs/chapter_roadmap.md) for the quick module summary, [docs/matlab_to_python_pitfalls.md](docs/matlab_to_python_pitfalls.md) for indexing, dtype, padding, and FFT conventions, and [docs/wednesday_presentation_brief.md](docs/wednesday_presentation_brief.md) for the chapter-by-chapter methodology report and presentation walk-through.

---

## Visual Benchmarks

### Chapter 2 — Sampling, Quantization, Interpolation, Affine Mapping & Noise Averaging
![Chapter 2 Benchmark](experiments/figures/ch02_sampling_quantization_interpolation.png)

### Chapter 3 — Local Enhancement, Impulse Denoising & Combined Spatial Pipeline
![Chapter 3 Benchmark](experiments/figures/ch03_spatial_enhancement.png)

### Chapter 4 — Wraparound, Gibbs Ringing, Notch Rejection & Homomorphic Filtering
![Chapter 4 Benchmark](experiments/figures/ch04_wraparound_and_ringing.png)

### Chapter 5 — Motion Deblurring (Wiener vs. CLS) & Parallel-Beam Radon FBP
![Chapter 5 Deblurring Benchmark](experiments/figures/ch05_deblurring_benchmark.png)

![Chapter 5 Radon FBP](experiments/figures/ch05_radon_fbp.png)

### Chapter 6 — Color Space Equalization (HSI vs. RGB) & Di Zenzo Vector Edge Detection
![Chapter 6 Benchmark](experiments/figures/ch06_color_spaces_and_eq.png)

### Chapter 7 — Orthogonal 8x8 Transform Bases, KLT Energy Compaction & 2-D Haar FWT
![Chapter 7 Benchmark](experiments/figures/ch07_basis_and_compaction.png)

### Chapter 8 — Rate-Distortion (DCT, Wavelet, DPCM), Blocking Artifacts & DCT Watermark
![Chapter 8 Benchmark](experiments/figures/ch08_rate_distortion_curve.png)

### Chapter 9 — Binary Morphological Reconstruction & Grayscale White Top-Hat Segmentation
![Chapter 9 Benchmark](experiments/figures/ch09_morphology_pipeline.png)

### Chapter 10 — Canny/Hough Lines, Otsu Shading Failure, Marker Watershed & SLIC/Chan-Vese
![Chapter 10 Benchmark](experiments/figures/ch10_segmentation_failures.png)

### Chapter 11 — Fourier & Hu Invariance, GLCM Texture, PCA Compaction, Harris & SIFT+RANSAC
![Chapter 11 Benchmark](experiments/figures/ch11_invariance_and_matching.png)

### Chapter 12 — Bayes Decision Boundaries, Handcrafted Features vs. MLP & PyTorch CNN
![Chapter 12 Benchmark](experiments/figures/ch12_classical_vs_cnn.png)

---

## Quickstart (Miniconda + VS Code)

```bash
# Option A: Create and activate the isolated conda environment
conda env create -f environment.yml
conda activate dip

# (Optional, for Chapter 12 Deep Learning) Install CPU PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Register the Jupyter kernel for VS Code / JupyterLab
python -m ipykernel install --user --name dip --display-name "Python (dip)"

# Option B: Direct pip install from GitHub Release tag (core package or [dl])
pip install "dip-python-lab @ git+https://github.com/wasimhezam/dip-python-lab.git@v1.1.0"

# Option C: Pull pre-built container package (GitHub Packages / GHCR)
docker pull ghcr.io/wasimhezam/dip-python-lab:latest

# Verify package, all 73 unit tests, formatting, and linter
pytest
ruff format --check src tests
ruff check src tests
```

Open the repository folder directly in VS Code (`code .`). Workspace settings in `.vscode/settings.json` pre-configure the `dip` interpreter, `pytest` test discovery, Jupyter notebooks, and Ruff formatting on save. See [CHANGELOG.md](CHANGELOG.md) for release notes and [CITATION.cff](CITATION.cff) for citation metadata.

### LaTeX Study Summaries & Cheat Sheets

Each completed chapter pairs a full theoretical + practical study summary (`docs/latex/chXX_summary.tex`) with a landscape quick-reference cheat sheet (`docs/latex/chXX_cheatsheet.tex`). Pre-compiled PDFs, `dip-python-lab-<tag>-study-pdfs.zip`, and `dip-latex-overleaf.zip` are attached to GitHub Releases (`v1.1.0+`), or you can build individual PDFs and combined printable master booklets locally with `make -C docs/latex all booklets` and bundle for Overleaf with `make -C docs/latex zip`.

---

## Academic Attribution & Copyright Notice

All mathematical frameworks and chapter structure derive from standard academic references cited in [ATTRIBUTION.md](ATTRIBUTION.md) (Gonzalez & Woods 2018; Jain 1989; Sonka, Hlaváč & Boyle 2015; Gonzalez, Woods & Eddins 2020). All Python code is independently written from mathematical principles under the [MIT License](LICENSE). Zero copyrighted textbooks, instructor slides, or proprietary MATLAB code are redistributed in this repository.
