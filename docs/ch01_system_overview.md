# Chapter 1 — Introduction & System Architecture

> **Reference:** Rafael C. Gonzalez & Richard E. Woods, *Digital Image Processing* (4th ed., 2018), Chapter 1 (pp. 17–46).

Chapter 1 introduces the scope, modalities, processing pipeline, and system hardware/software building blocks of digital image processing rather than standalone image-filtering algorithms. In `dip-python-lab`, Chapter 1 is realized directly through the **package architecture**, the **`uint8` / `float64` numerical contract** in [`dip.utils`](../src/dip/utils.py), and the **end-to-end processing pipeline** below.

---

## 1. Digital Image Definition & Processing Levels (Sec. 1.1)

A digital image is a discretized two-dimensional function $f(x, y)$ where spatial coordinates $(x, y)$ and intensity amplitudes are finite, discrete quantities (picture elements / **pixels**). Gonzalez & Woods organize computerized image operations along a three-level continuum:

| Process Level | Input $\rightarrow$ Output | Typical Operations | Chapters / Modules |
| :--- | :--- | :--- | :--- |
| **Low-Level** | Image $\rightarrow$ Image | Noise reduction, contrast enhancement, sharpening, restoration | Ch. 2–5 (`fundamentals`, `spatial`, `frequency`, `restoration`) |
| **Mid-Level** | Image $\rightarrow$ Attributes | Segmentation, boundary/region representation, feature extraction | Ch. 9–11 (`morphology`, `segmentation`, `features`) |
| **High-Level** | Attributes $\rightarrow$ Classification / Action | Prototype matching, Bayes classifiers, CNN recognition & scene analysis | Ch. 12 (`classification`) |

---

## 2. Imaging Modalities & Spectrum Coverage (Sec. 1.2–1.3)

Digital image processing extends far beyond visible-light photography across the electromagnetic (EM) spectrum and non-EM sensing modalities:

- **EM Spectrum Bands:** Gamma-ray imaging (PET, bone scans, astronomy), X-ray imaging (radiography, angiography, CT), ultraviolet (fluorescence microscopy), visible & infrared (light microscopy, LANDSAT multispectral remote sensing, industrial inspection), microwave (all-weather imaging radar), and radio waves (MRI).
- **Non-EM Modalities:** Acoustic / ultrasound imaging (medical and seismic), electron microscopy (TEM, SEM), and computer-generated images (fractals, 3-D models).

---

## 3. Fundamental Steps Mapped to `src/dip/` (Sec. 1.4, Fig. 1.23)

Every module in `src/dip/` maps directly to the processing stages of Gonzalez & Woods Fig. 1.23, separating **image-output** stages from **attribute-output** stages coordinated around a **Knowledge Base**:

```mermaid
flowchart LR
    PD["Problem Domain"] --> ACQ["Ch 2: Image Acquisition\n(dip.fundamentals)"]

    subgraph IMG ["Outputs: Images"]
        direction TB
        ENH["Ch 3 & 4: Filtering & Enhancement\n(dip.spatial, dip.frequency)"]
        REST["Ch 5: Image Restoration\n(dip.restoration)"]
        COL["Ch 6: Color Processing\n(dip.color)"]
        WAV["Ch 7: Wavelets & Transforms\n(dip.transforms)"]
        COMP["Ch 8: Compression & Watermarking\n(dip.compression)"]
        MORPH["Ch 9: Morphological Processing\n(dip.morphology)"]
        ENH --> REST --> COL --> WAV --> COMP --> MORPH
    end

    subgraph ATTR ["Outputs: Image Attributes"]
        direction TB
        SEG["Ch 10: Segmentation\n(dip.segmentation)"]
        FEAT["Ch 11: Feature Extraction\n(dip.features)"]
        CLS["Ch 12: Pattern Classification\n(dip.classification)"]
        SEG --> FEAT --> CLS
    end

    ACQ --> ENH
    MORPH --> SEG
    KB["Knowledge Base\n(Priors, Constraints, Ground Truth)"]

    ENH <--> KB
    REST <--> KB
    SEG <--> KB
    FEAT <--> KB
    CLS <--> KB
```

> **Note:** Not every task uses every block—for example, human visual enhancement may stop after Chapter 3 or 4, whereas automated inspection or medical diagnosis chains low-, mid-, and high-level modules.

---

## 4. Image Processing System Components & Storage Sizing (Sec. 1.5, Fig. 1.24)

A general-purpose DIP system integrates eight building blocks: **physical image sensors + digitizer**, **specialized front-end hardware / GPUs** (for high-throughput matrix/CNN operations), **general-purpose host computer**, **mass storage**, **image displays**, **hardcopy output**, **network/cloud connectivity**, and **image processing software**.

### Software Architecture Rationale (`dip-python-lab`)
As Section 1.5 notes, effective DIP software combines domain-specific library primitives with a general-purpose programming language. Rather than relying on proprietary environments, `dip-python-lab` builds clean-room algorithms in **Python + NumPy/SciPy** and cross-validates them against open-source imaging libraries (`scikit-image`, `OpenCV`, `PyWavelets`, `scikit-learn`, `PyTorch`).

### Uncompressed Memory / Storage Budget
For an $M \times N$ image with $C$ channels and $b$ bits per pixel per channel, uncompressed storage is:

$$\text{Bytes} = M \times N \times C \times \frac{b}{8}$$

| Image Format | Dimensions ($M \times N \times C$) | Dtype | Uncompressed Size |
| :--- | :--- | :--- | :--- |
| Grayscale ($1024 \times 1024$) | $1024 \times 1024 \times 1$ | `uint8` (8-bit) | $1{,}048{,}576\text{ B} = 1\text{ MiB}$ |
| Color RGB ($1024 \times 1024$) | $1024 \times 1024 \times 3$ | `uint8` (24-bit) | $3{,}145{,}728\text{ B} = 3\text{ MiB}$ |
| Normalized Math Buffer ($1024 \times 1024$) | $1024 \times 1024 \times 1$ | `float64` (64-bit) | $8{,}388{,}608\text{ B} = 8\text{ MiB}$ |

This $8\times$ memory expansion between `uint8` storage and `float64` numerical processing explains why [`dip.utils.to_float64`](../src/dip/utils.py) normalizes strictly into `[0.0, 1.0]` during computation and [`dip.utils.to_uint8`](../src/dip/utils.py) safely clips/rounds back for display and storage.
