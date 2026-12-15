# Chapter-by-Chapter Roadmap — Gonzalez & Woods (2018) in Python

| Ch. | Topic | Core From-Scratch Modules (`src/dip/`) | Reference Benchmark | Companion Reference |
| :-: | :--- | :--- | :--- | :--- |
| **1** | Introduction | Repo scaffolding, I/O & dtype contracts ([Ch. 1 overview](ch01_system_overview.md)) | — | — |
| **2** | Digital Image Fundamentals | Sampling/quantization, nearest/bilinear resize, 4/8 connected components, $D_4/D_8/D_e$ distances | `skimage.transform`, `skimage.measure`, `scipy.ndimage` | Jain Ch. 4 |
| **3** | Intensity & Spatial Filtering | Point transforms, global/local histogram eq. & matching, 2D correlate/convolve, SVD rank-1 separable filtering, Gaussian/Laplacian/Sobel | `scipy.ndimage`, `scipy.signal`, `skimage.exposure`, `cv2` | DIPUM Ch. 3 |
| **4** | Frequency Domain Filtering | $2M\times 2N$ padding, centered 2D DFT pipeline, Ideal/Butterworth/Gaussian LP & HP, freq. Laplacian, homomorphic & notch filters | `numpy.fft`, `scipy.fft` | Jain Ch. 2 & 5 |
| **5** | Restoration & Reconstruction | Noise PDFs, arithmetic/geometric/harmonic/contraharmonic/adaptive median, PSF blur, Inverse, Wiener, CLS, Radon/FBP prototype | `skimage.restoration`, `skimage.transform.radon` | Jain Ch. 8 & 10 |
| **6** | Color Image Processing | RGB $\leftrightarrow$ HSI/HSV/Lab, pseudocolor slicing, vector-space color gradient | `skimage.color`, `cv2.cvtColor` | Sonka Ch. 2.4 |
| **7** | Wavelets & Image Transforms | Unitary 2D DCT/DST/DFT/WHT/Haar/Slant, block KLT, multi-level 2D Haar FWT pyramid | `scipy.fft`, `scipy.linalg`, `pywt` | Jain Ch. 5 |
| **8** | Compression & Watermarking | Entropy calculator, Huffman, RLE, LZW, closed-loop DPCM, $8\times 8$ JPEG-like DCT, DWT & watermarking | `scipy.fft.dctn`, `PIL` | Jain Ch. 11 |
| **9** | Morphological Image Processing | Binary erosion, dilation, opening, closing, hit-or-miss, boundary/hole fill, reconstruction, grayscale top-hat | `skimage.morphology`, `cv2` | Sonka Ch. 13 |
| **10** | Image Segmentation | Canny stages, Hough lines, Otsu thresholding, region growing; benchmark SLIC/Watershed/Graph Cuts | `skimage.filters`, `skimage.segmentation`, `cv2` | Sonka Ch. 6–7 |
| **11** | Feature Extraction | Chain codes, Fourier descriptors, Hu moments, PCA, Harris corners; benchmark SIFT | `skimage.feature`, `cv2.SIFT_create`, `sklearn` | Sonka Ch. 8 & 10.2 |
| **12** | Pattern Classification | Template NCC, Min-distance, Bayes LDA/QDA/Naive Bayes, NumPy MLP & `im2col` Conv2D/MaxPool2D backprop, PyTorch CNN | `skimage`, `sklearn`, `torch`, `torchvision` | DIPUM Ch. 14, Sonka Ch. 9 |
