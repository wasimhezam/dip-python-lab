# MATLAB-to-Python Translation Guardrails (DIP Reference Notes)

When implementing equations and algorithms from *Digital Image Processing* (Gonzalez & Woods, 2018) or cross-referencing *Digital Image Processing Using MATLAB* (Gonzalez, Woods & Eddins, 2020), watch for these five silent convention mismatches:

## 1. 0-Based vs. 1-Based Indexing and Coordinate Axes
- MATLAB arrays are **1-based** (`img(1, 1)`), and MATLAB spatial coordinate APIs sometimes swap $(x, y)$ vs. $(r, c)$ (left-handed image coordinates, noted explicitly in Gonzalez 2018 Ch. 2).
- NumPy arrays are **0-based** and always indexed `img[row, col]` (`[y, x]`), whereas OpenCV geometric functions (`cv2.warpAffine`, `cv2.circle`, `cv2.resize`) expect `(width, height)` / `(x, y)` tuples.
- **Rule in `dip`:** Every array API accepts `(H, W)` or `(H, W, C)` arrays with `(row, col)` indexing unless a parameter is explicitly named `xy`.

## 2. Memory Order (`order='C'` vs. `order='F'`)
- MATLAB flattens and reshapes matrices in **column-major (Fortran) order** (`A(:)`).
- NumPy defaults to **row-major (C) order** (`A.ravel()`).
- **Rule in `dip`:** Whenever reproducing Kronecker/Toeplitz matrix equations (e.g., Jain 1989 Ch. 2 or Gonzalez Ch. 12 matrix formulations), verify flatten/reshape order explicitly.

## 3. Intensity Scaling (`uint8` vs. `float64`) and Color Channels (`BGR` vs. `RGB`)
- MATLAB's `im2double(uint8_img)` automatically rescales `[0, 255]` $\rightarrow$ `[0.0, 1.0]`.
- `np.float64(uint8_img)` in Python does **not** rescale—values stay in `[0.0, 255.0]`, which breaks gamma transforms, thresholds, and frequency filters expecting `[0, 1]`.
- OpenCV (`cv2.imread`) loads color images in **BGR** order and stores `uint8` HSV Hue in `[0, 179]` rather than `[0, 1]` or `[0, 360]`.
- **Rule in `dip`:** Use `dip.utils.to_float64` (normalizing `uint8`/`uint16` to `[0.0, 1.0]`) and `dip.utils.to_uint8` at every module boundary, and standardize on **RGB** everywhere.

## 4. Correlation vs. Convolution and Border Padding Defaults
- MATLAB `imfilter` defaults to **correlation** with zero-padding (`conv2` flips the kernel by $180^\circ$).
- `cv2.filter2D` also performs correlation, but defaults to **border replication** (`cv2.BORDER_DEFAULT` / `BORDER_REFLECT_101`), whereas `scipy.signal.convolve2d` performs true convolution with zero-padding. Also note that `np.pad(..., mode="reflect")` (`d c b | a b c d`) matches `scipy.ndimage` `mode="mirror"` (not `scipy.ndimage` `mode="reflect"`, which corresponds to `np.pad(..., mode="symmetric")`), and `np.pad(..., mode="edge")` matches `scipy.ndimage` `mode="nearest"`.
- **Rule in `dip`:** Explicitly implement both `correlate2d` and `convolve2d` with an explicit `padding` mode (`"zero"`, `"reflect"`, `"replicate"`) and verify exact numerical parity against `scipy` in `tests/`.

## 5. Uncentered 2-D DFT, Symmetry Residuals, and Antialiased Resizing
- Both `numpy.fft.fft2` and MATLAB `fft2` place DC at index `[0, 0]`. Always shift filter transfer functions consistently (`fftshift` / `ifftshift`) and assert that real-valued spatial outputs after `ifft2` have negligible imaginary residual (`< 1e-10`).
- MATLAB `imresize` enables antialiasing by default during downsampling; `cv2.resize` does not, and `skimage.transform.resize` requires `anti_aliasing=True`.
