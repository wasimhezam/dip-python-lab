# Academic References, Attribution & Clean-Room Licensing Policy

## 1. Primary Textbooks & Scholarly Attribution

All mathematical formulations, chapter structure, and algorithmic studies in this repository respectfully build upon the foundational literature in Digital Image Processing:

1. **Primary Spine (Chapters 1–12):**
   Rafael C. Gonzalez and Richard E. Woods, *Digital Image Processing* (4th Edition, Global Edition), Pearson Education, 2018.
2. **Mathematical & Stochastic Rigor:**
   Anil K. Jain, *Fundamentals of Digital Image Processing*, Prentice Hall Information and System Sciences Series, 1989.
3. **Advanced Vision & Image Analysis Extensions:**
   Milan Sonka, Václav Hlaváč, and Roger Boyle, *Image Processing, Analysis, and Machine Vision* (4th Edition), Cengage Learning, 2015.
4. **Algorithmic & Project Cross-Reference (Consulted Conceptually Only):**
   Rafael C. Gonzalez, Richard E. Woods, and Steven L. Eddins, *Digital Image Processing Using MATLAB* (3rd Edition), Gatesmark Publishing, 2020.

## 2. Clean-Room Python Implementation Policy

- **Why Python Instead of Proprietary Tooling:** All code in this repository is written in open-source Python (`NumPy`, `SciPy`, `scikit-image`, `OpenCV`, `PyWavelets`, `scikit-learn`, `PyTorch`, `Matplotlib`) to ensure zero proprietary runtime lock-in, full reproducibility, and open-source portability under the [MIT License](./LICENSE).
- **No Copied Proprietary Code:** Although Gonzalez, Woods & Eddins (2020) is cited as a conceptual syllabus reference, **zero MATLAB source files, MathWorks Image Processing Toolbox code, or proprietary custom functions are copied, translated verbatim, or redistributed** in this repository. Every algorithm under `src/dip/` is independently implemented from mathematical equations and verified with automated invariant and cross-library tests under `tests/`.

## 3. Copyright & Asset Hygiene

- **No Textbook PDFs or Slides:** No copyrighted books, solution manuals, or lecture slides are stored or tracked in Git (enforced via `.gitignore`).
- **Open & Synthetic Test Images:** Experiments and tests rely exclusively on:
  - Procedurally generated mathematical phantoms (step edges, zone plates, sinusoids, impulse grids, synthetic blur kernels, and noise models) in `dip.utils`.
  - Standard public-domain/permissively licensed sample datasets provided by `skimage.data`.
- **Trademarks:** MATLAB® is a registered trademark of The MathWorks, Inc. All textbook titles and author names remain the intellectual property of their respective authors and publishers and are cited strictly for academic attribution.
