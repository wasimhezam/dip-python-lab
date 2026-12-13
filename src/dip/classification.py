"""Chapter 12: Image Pattern Classification (Bayes, Template NCC, MLP, Backprop & CNN)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

from dip.utils import FloatArray, to_float64


def _require_features_and_labels(
    samples: ArrayLike,
    labels: ArrayLike | None = None,
) -> tuple[FloatArray, NDArray[np.int64] | None]:
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 1:
        raise ValueError(f"Expected 2D feature matrix (n_samples, n_features), got {x.shape}.")
    if labels is None:
        return x, None
    y = np.asarray(labels).ravel()
    if len(y) != x.shape[0]:
        raise ValueError(f"Mismatched sample count ({x.shape[0]}) and label count ({len(y)}).")
    return x, y


# ---------------------------------------------------------------------------
# 12.1 - 12.4 Template Correlation, Minimum-Distance & Gaussian Bayes
# ---------------------------------------------------------------------------


def template_match_ncc(
    image: ArrayLike,
    template: ArrayLike,
) -> tuple[FloatArray, tuple[int, int]]:
    """Compute valid-region zero-mean Normalized Cross-Correlation (Gonzalez Eq. 12-10)."""
    img = to_float64(image)
    tpl = to_float64(template)
    if img.ndim != 2 or tpl.ndim != 2:
        raise ValueError("image and template must both be 2D grayscale arrays.")
    ih, iw = img.shape
    th, tw = tpl.shape
    if th > ih or tw > iw:
        raise ValueError(f"Template shape {tpl.shape} exceeds image shape {img.shape}.")

    tpl_zero = tpl - float(np.mean(tpl))
    tpl_norm = float(np.sqrt(np.sum(tpl_zero * tpl_zero)))
    if tpl_norm < 1e-12:
        zeros = np.zeros((ih - th + 1, iw - tw + 1), dtype=np.float64)
        return zeros, (0, 0)

    patches = sliding_window_view(img, (th, tw))
    patch_means = np.mean(patches, axis=(-2, -1), keepdims=True)
    centered = patches - patch_means
    num = np.sum(centered * tpl_zero[None, None, :, :], axis=(-2, -1))
    patch_norm = np.sqrt(np.maximum(np.sum(centered * centered, axis=(-2, -1)), 0.0))
    denom = patch_norm * tpl_norm

    scores = np.where(denom > 1e-12, num / np.where(denom > 1e-12, denom, 1.0), 0.0)
    scores = np.clip(scores, -1.0, 1.0)
    flat_best = int(np.argmax(scores))
    best_r, best_c = divmod(flat_best, scores.shape[1])
    return scores.astype(np.float64), (int(best_r), int(best_c))


class MinimumDistanceClassifier:
    """Gonzalez Sec. 12.2.1 prototype minimum-Euclidean-distance linear classifier."""

    def __init__(self) -> None:
        self.classes_: NDArray[Any] | None = None
        self.prototypes_: FloatArray | None = None

    def fit(self, samples: ArrayLike, labels: ArrayLike) -> MinimumDistanceClassifier:
        """Compute per-class mean prototypes `m_j` from training pattern vectors."""
        x, y = _require_features_and_labels(samples, labels)
        assert y is not None
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError("Classifier requires at least 2 distinct classes.")
        protos = np.vstack([np.mean(x[y == cls], axis=0) for cls in classes])
        self.classes_ = classes
        self.prototypes_ = protos
        return self

    def decision_function(self, samples: ArrayLike) -> FloatArray:
        """Evaluate linear discriminant `d_j(x) = x^T m_j - 0.5 ||m_j||^2` (Eq. 12-6)."""
        if self.classes_ is None or self.prototypes_ is None:
            raise RuntimeError("Classifier must be fitted before calling decision_function.")
        x, _ = _require_features_and_labels(samples)
        if x.shape[1] != self.prototypes_.shape[1]:
            raise ValueError(f"Expected {self.prototypes_.shape[1]} features, got {x.shape[1]}.")
        bias = -0.5 * np.sum(self.prototypes_ * self.prototypes_, axis=1)
        return x @ self.prototypes_.T + bias[None, :]

    def predict(self, samples: ArrayLike) -> NDArray[Any]:
        """Assign each pattern vector to its nearest prototype class."""
        scores = self.decision_function(samples)
        assert self.classes_ is not None
        return self.classes_[np.argmax(scores, axis=1)]

    def score(self, samples: ArrayLike, labels: ArrayLike) -> float:
        """Return classification accuracy in `[0.0, 1.0]`."""
        _, y = _require_features_and_labels(samples, labels)
        assert y is not None
        return float(np.mean(self.predict(samples) == y))


class GaussianBayesClassifier:
    """Optimum Bayes classifier for Gaussian pattern classes (Gonzalez Sec. 12.4)."""

    def __init__(
        self,
        *,
        covariance_mode: Literal["full", "pooled", "diag"] = "full",
        priors: ArrayLike | None = None,
        reg: float = 1e-6,
    ) -> None:
        if covariance_mode not in ("full", "pooled", "diag"):
            raise ValueError(f"Unsupported covariance_mode: {covariance_mode!r}")
        if reg <= 0.0:
            raise ValueError("Regularization reg must be positive.")
        self.covariance_mode = covariance_mode
        self.priors = priors
        self.reg = float(reg)

        self.classes_: NDArray[Any] | None = None
        self.priors_: FloatArray | None = None
        self.means_: FloatArray | None = None
        self.covariances_: FloatArray | None = None
        self.coef_: FloatArray | None = None
        self.intercept_: FloatArray | None = None
        self._precisions: list[FloatArray] = []
        self._logdets: FloatArray | None = None

    def fit(self, samples: ArrayLike, labels: ArrayLike) -> GaussianBayesClassifier:
        """Estimate class means, covariances/pooled covariance, and priors."""
        x, y = _require_features_and_labels(samples, labels)
        assert y is not None
        n_samples, n_features = x.shape
        classes = np.unique(y)
        n_classes = len(classes)
        if n_classes < 2:
            raise ValueError("Bayes classifier requires at least 2 distinct classes.")

        means = np.zeros((n_classes, n_features), dtype=np.float64)
        counts = np.zeros(n_classes, dtype=np.float64)
        covs = np.zeros((n_classes, n_features, n_features), dtype=np.float64)
        eye = np.eye(n_features, dtype=np.float64)

        for idx, cls in enumerate(classes):
            xc = x[y == cls]
            counts[idx] = float(len(xc))
            means[idx] = np.mean(xc, axis=0)
            diff = xc - means[idx]
            denom = max(float(len(xc) - 1), 1.0)
            covs[idx] = (diff.T @ diff) / denom

        if self.priors is None:
            priors = counts / float(n_samples)
        else:
            priors = np.asarray(self.priors, dtype=np.float64).ravel()
            if priors.shape != (n_classes,) or np.any(priors <= 0.0):
                raise ValueError("Custom priors must have length n_classes with positive entries.")
            priors = priors / float(np.sum(priors))

        self.classes_ = classes
        self.priors_ = priors
        self.means_ = means
        self.coef_ = None
        self.intercept_ = None
        self._precisions = []
        self._logdets = None

        if self.covariance_mode == "pooled":
            pooled = np.zeros((n_features, n_features), dtype=np.float64)
            for idx in range(n_classes):
                pooled += max(counts[idx] - 1.0, 1.0) * covs[idx]
            pooled = pooled / max(float(n_samples - n_classes), 1.0) + self.reg * eye
            self.covariances_ = pooled
            inv_cov = np.linalg.inv(pooled)
            self.coef_ = means @ inv_cov
            self.intercept_ = -0.5 * np.sum(means * self.coef_, axis=1) + np.log(priors)
        elif self.covariance_mode == "diag":
            diag_covs = np.diagonal(covs, axis1=1, axis2=2).copy() + self.reg
            self.covariances_ = diag_covs
        else:
            reg_covs = covs + self.reg * eye[None, :, :]
            self.covariances_ = reg_covs
            logdets = np.zeros(n_classes, dtype=np.float64)
            for idx in range(n_classes):
                sign, logdet = np.linalg.slogdet(reg_covs[idx])
                if sign <= 0:
                    raise np.linalg.LinAlgError("Class covariance matrix is not positive definite.")
                logdets[idx] = logdet
                self._precisions.append(np.linalg.inv(reg_covs[idx]))
            self._logdets = logdets

        return self

    def decision_function(self, samples: ArrayLike) -> FloatArray:
        """Compute log-posterior Bayes discriminant scores `d_j(x)` (Eqs. 12-22..29)."""
        if self.classes_ is None or self.means_ is None or self.priors_ is None:
            raise RuntimeError("GaussianBayesClassifier must be fitted first.")
        x, _ = _require_features_and_labels(samples)
        if x.shape[1] != self.means_.shape[1]:
            raise ValueError(f"Expected {self.means_.shape[1]} features, got {x.shape[1]}.")

        if self.covariance_mode == "pooled":
            assert self.coef_ is not None and self.intercept_ is not None
            return x @ self.coef_.T + self.intercept_[None, :]

        n_samples = x.shape[0]
        n_classes = len(self.classes_)
        scores = np.zeros((n_samples, n_classes), dtype=np.float64)
        log_priors = np.log(self.priors_)

        if self.covariance_mode == "diag":
            assert self.covariances_ is not None
            for idx in range(n_classes):
                var = self.covariances_[idx]
                diff = x - self.means_[idx]
                quad = np.sum((diff * diff) / var[None, :], axis=1)
                scores[:, idx] = log_priors[idx] - 0.5 * np.sum(np.log(var)) - 0.5 * quad
            return scores

        assert self._logdets is not None
        for idx in range(n_classes):
            diff = x - self.means_[idx]
            prec = self._precisions[idx]
            quad = np.sum((diff @ prec) * diff, axis=1)
            scores[:, idx] = log_priors[idx] - 0.5 * self._logdets[idx] - 0.5 * quad
        return scores

    def predict_proba(self, samples: ArrayLike) -> FloatArray:
        """Return posterior class probabilities `P(omega_j | x)` via stable softmax."""
        scores = self.decision_function(samples)
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def predict(self, samples: ArrayLike) -> NDArray[Any]:
        """Predict class labels maximizing Gaussian Bayes discriminant score."""
        scores = self.decision_function(samples)
        assert self.classes_ is not None
        return self.classes_[np.argmax(scores, axis=1)]

    def score(self, samples: ArrayLike, labels: ArrayLike) -> float:
        """Return classification accuracy in `[0.0, 1.0]`."""
        _, y = _require_features_and_labels(samples, labels)
        assert y is not None
        return float(np.mean(self.predict(samples) == y))


# ---------------------------------------------------------------------------
# 12.5 - 12.6 NumPy Backpropagation: MLP & CNN Conv2D / MaxPool2D Layers
# ---------------------------------------------------------------------------


def _activate(z: FloatArray, kind: Literal["relu", "tanh", "sigmoid"]) -> FloatArray:
    if kind == "relu":
        return np.maximum(z, 0.0)
    if kind == "tanh":
        return np.tanh(z)
    if kind == "sigmoid":
        clipped = np.clip(z, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-clipped))
    raise ValueError(f"Unsupported activation {kind!r}.")


def _activate_grad(
    z: FloatArray,
    a: FloatArray,
    kind: Literal["relu", "tanh", "sigmoid"],
) -> FloatArray:
    if kind == "relu":
        return (z > 0.0).astype(np.float64)
    if kind == "tanh":
        return 1.0 - a * a
    if kind == "sigmoid":
        return a * (1.0 - a)
    raise ValueError(f"Unsupported activation {kind!r}.")


class MLPClassifierNumPy:
    """From-scratch multi-layer perceptron with matrix backpropagation (Gonzalez Sec. 12.5)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        num_classes: int,
        *,
        activation: Literal["relu", "tanh", "sigmoid"] = "relu",
        weight_decay: float = 0.0,
        random_state: int = 0,
    ) -> None:
        if input_dim < 1 or num_classes < 2 or any(h < 1 for h in hidden_dims):
            raise ValueError("Invalid layer dimensions for MLPClassifierNumPy.")
        if activation not in ("relu", "tanh", "sigmoid"):
            raise ValueError(f"Unsupported activation {activation!r}.")
        self.activation: Literal["relu", "tanh", "sigmoid"] = activation
        self.weight_decay = float(weight_decay)

        rng = np.random.default_rng(random_state)
        dims = [input_dim, *hidden_dims, num_classes]
        self.weights: list[FloatArray] = []
        self.biases: list[FloatArray] = []
        for idx, (fan_in, fan_out) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            # He initialization for ReLU hidden layers, Xavier otherwise
            is_relu_hidden = activation == "relu" and idx < len(dims) - 2
            std = np.sqrt(2.0 / fan_in) if is_relu_hidden else np.sqrt(1.0 / fan_in)
            self.weights.append(rng.normal(0.0, std, size=(fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out, dtype=np.float64))

        self.loss_history_: list[float] = []

    def _forward_with_cache(
        self,
        x: FloatArray,
    ) -> tuple[FloatArray, list[tuple[FloatArray, FloatArray]]]:
        act = x
        caches: list[tuple[FloatArray, FloatArray]] = []
        n_layers = len(self.weights)
        for idx in range(n_layers):
            z = act @ self.weights[idx] + self.biases[idx]
            caches.append((act, z))
            act = _activate(z, self.activation) if idx < n_layers - 1 else z
        return act, caches

    def forward(self, samples: ArrayLike) -> FloatArray:
        """Run forward pass returning unnormalized class logits `(N, C)`."""
        x, _ = _require_features_and_labels(samples)
        logits, _ = self._forward_with_cache(x)
        return logits

    def loss_and_grads(
        self,
        samples: ArrayLike,
        labels: ArrayLike,
    ) -> tuple[float, list[FloatArray], list[FloatArray]]:
        """Compute cross-entropy loss and exact analytical gradients `(dW, db)` (Eqs. 12-55..66)."""
        x, y_raw = _require_features_and_labels(samples, labels)
        assert y_raw is not None
        y = y_raw.astype(np.int64)
        n = x.shape[0]

        logits, caches = self._forward_with_cache(x)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        log_probs = shifted - log_sum_exp
        probs = np.exp(log_probs)

        data_loss = -float(np.mean(log_probs[np.arange(n), y]))
        reg_loss = 0.5 * self.weight_decay * sum(float(np.sum(w * w)) for w in self.weights)
        total_loss = data_loss + reg_loss

        # Output layer delta: (p - y_one_hot) / N
        delta = probs.copy()
        delta[np.arange(n), y] -= 1.0
        delta /= float(n)

        n_layers = len(self.weights)
        grad_w: list[FloatArray] = [np.empty(0)] * n_layers
        grad_b: list[FloatArray] = [np.empty(0)] * n_layers

        for idx in range(n_layers - 1, -1, -1):
            a_prev, z_cur = caches[idx]
            grad_w[idx] = a_prev.T @ delta + self.weight_decay * self.weights[idx]
            grad_b[idx] = np.sum(delta, axis=0)
            if idx > 0:
                da_prev = delta @ self.weights[idx].T
                _, z_prev = caches[idx - 1]
                dz_prev = _activate_grad(z_prev, a_prev, self.activation)
                delta = da_prev * dz_prev

        return total_loss, grad_w, grad_b

    def fit(
        self,
        samples: ArrayLike,
        labels: ArrayLike,
        *,
        epochs: int = 100,
        lr: float = 0.05,
        batch_size: int = 64,
        random_state: int = 0,
    ) -> MLPClassifierNumPy:
        """Train network using mini-batch Adam optimizer."""
        x, y_raw = _require_features_and_labels(samples, labels)
        assert y_raw is not None
        y = y_raw.astype(np.int64)
        n = x.shape[0]
        rng = np.random.default_rng(random_state)

        m_w = [np.zeros_like(w) for w in self.weights]
        v_w = [np.zeros_like(w) for w in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        self.loss_history_ = []

        for _ in range(epochs):
            perm = rng.permutation(n)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                batch_idx = perm[start : start + batch_size]
                loss, gw, gb = self.loss_and_grads(x[batch_idx], y[batch_idx])
                epoch_loss += loss
                n_batches += 1
                step += 1
                bc1 = 1.0 - beta1**step
                bc2 = 1.0 - beta2**step
                for i in range(len(self.weights)):
                    m_w[i] = beta1 * m_w[i] + (1.0 - beta1) * gw[i]
                    v_w[i] = beta2 * v_w[i] + (1.0 - beta2) * (gw[i] * gw[i])
                    m_b[i] = beta1 * m_b[i] + (1.0 - beta1) * gb[i]
                    v_b[i] = beta2 * v_b[i] + (1.0 - beta2) * (gb[i] * gb[i])

                    mw_hat = m_w[i] / bc1
                    vw_hat = v_w[i] / bc2
                    mb_hat = m_b[i] / bc1
                    vb_hat = v_b[i] / bc2
                    self.weights[i] -= lr * mw_hat / (np.sqrt(vw_hat) + eps)
                    self.biases[i] -= lr * mb_hat / (np.sqrt(vb_hat) + eps)
            self.loss_history_.append(epoch_loss / max(n_batches, 1))
        return self

    def predict(self, samples: ArrayLike) -> NDArray[np.int64]:
        """Return argmax predicted class indices `(N,)`."""
        return np.argmax(self.forward(samples), axis=1).astype(np.int64)

    def score(self, samples: ArrayLike, labels: ArrayLike) -> float:
        """Return classification accuracy in `[0.0, 1.0]`."""
        _, y = _require_features_and_labels(samples, labels)
        assert y is not None
        return float(np.mean(self.predict(samples) == y.astype(np.int64)))


@dataclass(frozen=True)
class Conv2DCache:
    """Cached intermediates needed for analytical 2D convolution backward pass."""

    x_shape: tuple[int, int, int, int]
    w: FloatArray
    cols: FloatArray
    stride: tuple[int, int]
    padding: tuple[int, int]
    out_hw: tuple[int, int]


def conv2d_forward(
    x: ArrayLike,
    w: ArrayLike,
    b: ArrayLike,
    *,
    stride: int = 1,
    padding: int = 0,
) -> tuple[FloatArray, Conv2DCache]:
    """Forward 2D multi-channel convolution on `(N, C_in, H, W)` batch (Sec. 12.6)."""
    x_arr = np.asarray(x, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if x_arr.ndim != 4 or w_arr.ndim != 4 or b_arr.ndim != 1:
        raise ValueError("Expected 4D x (N,C,H,W), 4D w (F,C,kH,kW), and 1D b (F,).")
    if stride < 1 or padding < 0:
        raise ValueError("stride must be >= 1 and padding must be >= 0.")

    n, c_in, h, width = x_arr.shape
    c_out, w_c, kh, kw = w_arr.shape
    if w_c != c_in or len(b_arr) != c_out:
        raise ValueError("Channel count mismatch between x, w, and b.")

    x_pad = np.pad(x_arr, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    h_out = (h + 2 * padding - kh) // stride + 1
    w_out = (width + 2 * padding - kw) // stride + 1
    if h_out < 1 or w_out < 1:
        raise ValueError("Filter exceeds padded input spatial dimensions.")

    windows = sliding_window_view(x_pad, (kh, kw), axis=(2, 3))[:, :, ::stride, ::stride, :, :]
    cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * h_out * w_out, c_in * kh * kw)
    w_2d = w_arr.reshape(c_out, c_in * kh * kw)
    out = (cols @ w_2d.T + b_arr[None, :]).reshape(n, h_out, w_out, c_out).transpose(0, 3, 1, 2)

    cache = Conv2DCache(
        x_shape=(n, c_in, h, width),
        w=w_arr,
        cols=cols,
        stride=(stride, stride),
        padding=(padding, padding),
        out_hw=(h_out, w_out),
    )
    return out, cache


def conv2d_backward(
    dout: ArrayLike,
    cache: Conv2DCache,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Analytical gradients `(dx, dw, db)` for 2D CNN convolution layer (Sec. 12.6)."""
    dout_arr = np.asarray(dout, dtype=np.float64)
    n, c_in, h, width = cache.x_shape
    c_out, _, kh, kw = cache.w.shape
    sh, sw = cache.stride
    ph, pw = cache.padding
    h_out, w_out = cache.out_hw

    dout_2d = dout_arr.transpose(0, 2, 3, 1).reshape(n * h_out * w_out, c_out)
    db = np.sum(dout_2d, axis=0)
    dw = (dout_2d.T @ cache.cols).reshape(c_out, c_in, kh, kw)

    w_2d = cache.w.reshape(c_out, c_in * kh * kw)
    dcols = (dout_2d @ w_2d).reshape(n, h_out, w_out, c_in, kh, kw).transpose(0, 3, 1, 2, 4, 5)

    dx_pad = np.zeros((n, c_in, h + 2 * ph, width + 2 * pw), dtype=np.float64)
    for r_k in range(kh):
        r_end = r_k + sh * h_out
        for c_k in range(kw):
            c_end = c_k + sw * w_out
            dx_pad[:, :, r_k:r_end:sh, c_k:c_end:sw] += dcols[:, :, :, :, r_k, c_k]

    dx = dx_pad[:, :, ph : ph + h, pw : pw + width]
    return dx, dw, db


@dataclass(frozen=True)
class MaxPool2DCache:
    """Cached argmax indices for MaxPool2D backpropagation."""

    x_shape: tuple[int, int, int, int]
    argmax: NDArray[np.int64]
    kernel_size: int
    stride: int
    out_hw: tuple[int, int]


def maxpool2d_forward(
    x: ArrayLike,
    *,
    kernel_size: int = 2,
    stride: int = 2,
) -> tuple[FloatArray, MaxPool2DCache]:
    """Forward 2D max-pooling on `(N, C, H, W)` feature maps."""
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 4:
        raise ValueError(f"Expected 4D tensor (N, C, H, W), got {x_arr.shape}.")
    n, c, h, width = x_arr.shape
    h_out = (h - kernel_size) // stride + 1
    w_out = (width - kernel_size) // stride + 1
    if h_out < 1 or w_out < 1:
        raise ValueError("Pooling kernel exceeds input dimensions.")

    win = sliding_window_view(x_arr, (kernel_size, kernel_size), axis=(2, 3))[
        :, :, ::stride, ::stride, :, :
    ].reshape(n, c, h_out, w_out, kernel_size * kernel_size)
    argmax = np.argmax(win, axis=-1).astype(np.int64)
    out = np.take_along_axis(win, argmax[..., None], axis=-1)[..., 0]
    cache = MaxPool2DCache(
        x_shape=(n, c, h, width),
        argmax=argmax,
        kernel_size=kernel_size,
        stride=stride,
        out_hw=(h_out, w_out),
    )
    return out, cache


def maxpool2d_backward(dout: ArrayLike, cache: MaxPool2DCache) -> FloatArray:
    """Route downstream gradient `dout` exclusively to winning argmax activations."""
    dout_arr = np.asarray(dout, dtype=np.float64)
    n, c, _, _ = cache.x_shape
    h_out, w_out = cache.out_hw
    k = cache.kernel_size
    s = cache.stride

    dwin = np.zeros((n, c, h_out, w_out, k * k), dtype=np.float64)
    np.put_along_axis(dwin, cache.argmax[..., None], dout_arr[..., None], axis=-1)
    dwin_4d = dwin.reshape(n, c, h_out, w_out, k, k)

    dx = np.zeros(cache.x_shape, dtype=np.float64)
    for r_k in range(k):
        r_end = r_k + s * h_out
        for c_k in range(k):
            c_end = c_k + s * w_out
            dx[:, :, r_k:r_end:s, c_k:c_end:s] += dwin_4d[:, :, :, :, r_k, c_k]
    return dx


# ---------------------------------------------------------------------------
# 12.7 Metrics & PyTorch Deep CNN Benchmark
# ---------------------------------------------------------------------------


def confusion_matrix_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    num_classes: int | None = None,
) -> dict[str, Any]:
    """Compute confusion matrix, overall accuracy, per-class F1, and macro-F1."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_pred, dtype=np.int64).ravel()
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must have matching non-empty lengths.")

    k = int(max(np.max(yt), np.max(yp)) + 1) if num_classes is None else int(num_classes)
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)

    tp = np.diag(cm).astype(np.float64)
    fp = np.sum(cm, axis=0).astype(np.float64) - tp
    fn = np.sum(cm, axis=1).astype(np.float64) - tp
    precision = np.where(tp + fp > 0, tp / np.where(tp + fp > 0, tp + fp, 1.0), 0.0)
    recall = np.where(tp + fn > 0, tp / np.where(tp + fn > 0, tp + fn, 1.0), 0.0)
    f1 = np.where(
        precision + recall > 0,
        2.0 * precision * recall / np.where(precision + recall > 0, precision + recall, 1.0),
        0.0,
    )
    return {
        "confusion_matrix": cm,
        "accuracy": float(np.sum(tp) / float(len(yt))),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_f1": float(np.mean(f1)),
    }


def _build_compact_cnn_module(
    in_channels: int,
    num_classes: int,
    *,
    c1: int = 8,
    c2: int = 16,
) -> Any:
    import torch.nn as nn

    class CompactCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)
            self.relu1 = nn.ReLU()
            self.pool1 = nn.MaxPool2d(2)
            self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
            self.relu2 = nn.ReLU()
            self.pool2 = nn.AdaptiveAvgPool2d((2, 2))
            self.fc = nn.Linear(c2 * 4, num_classes)

        def forward(self, x: Any) -> Any:
            h = self.pool1(self.relu1(self.conv1(x)))
            h = self.pool2(self.relu2(self.conv2(h)))
            return self.fc(h.flatten(1))

    return CompactCNN()


def train_torch_cnn(
    images_train: ArrayLike,
    labels_train: ArrayLike,
    *,
    images_val: ArrayLike | None = None,
    labels_val: ArrayLike | None = None,
    num_classes: int | None = None,
    epochs: int = 20,
    lr: float = 3e-3,
    batch_size: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    """Train a compact PyTorch 2-layer CNN returning weights, conv1 filters, and curves."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    x_tr = np.asarray(images_train, dtype=np.float32)
    if x_tr.ndim == 3:
        x_tr = x_tr[:, None, :, :]
    if x_tr.ndim != 4:
        raise ValueError(f"Expected 3D or 4D image batch, got {x_tr.shape}.")
    y_tr = np.asarray(labels_train, dtype=np.int64).ravel()
    k = int(np.max(y_tr) + 1) if num_classes is None else int(num_classes)

    model = _build_compact_cnn_module(x_tr.shape[1], k)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )

    train_losses: list[float] = []
    train_accs: list[float] = []
    model.train()
    for _ in range(epochs):
        total_loss = 0.0
        correct = 0
        total = 0
        for bx, by in loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(by)
            correct += int((torch.argmax(logits, dim=1) == by).sum().item())
            total += len(by)
        train_losses.append(total_loss / max(total, 1))
        train_accs.append(float(correct) / max(total, 1))

    result: dict[str, Any] = {
        "model": model,
        "train_losses": train_losses,
        "train_accs": train_accs,
        "conv1_filters": model.conv1.weight.detach().cpu().numpy().copy(),
    }

    if images_val is not None and labels_val is not None:
        x_va = np.asarray(images_val, dtype=np.float32)
        if x_va.ndim == 3:
            x_va = x_va[:, None, :, :]
        y_va = np.asarray(labels_val, dtype=np.int64).ravel()
        model.eval()
        with torch.no_grad():
            logits_va = model(torch.from_numpy(x_va))
            pred_va = torch.argmax(logits_va, dim=1).cpu().numpy()
        result["val_pred"] = pred_va
        result["val_acc"] = float(np.mean(pred_va == y_va))

    return result
