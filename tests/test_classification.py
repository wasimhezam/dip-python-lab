"""Invariant, finite-difference gradient, and library-parity tests for Ch. 12."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from skimage import data
from skimage.feature import match_template
from sklearn.datasets import load_digits
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

from dip.classification import (
    GaussianBayesClassifier,
    MinimumDistanceClassifier,
    MLPClassifierNumPy,
    confusion_matrix_metrics,
    conv2d_backward,
    conv2d_forward,
    maxpool2d_backward,
    maxpool2d_forward,
    template_match_ncc,
    train_torch_cnn,
)


def _numerical_grad(fn: object, arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference gradient `(f(x+eps) - f(x-eps)) / (2*eps)`."""
    grad = np.zeros_like(arr, dtype=np.float64)
    it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        old = float(arr[idx])
        arr[idx] = old + eps
        pos = float(fn())  # type: ignore[operator]
        arr[idx] = old - eps
        neg = float(fn())  # type: ignore[operator]
        arr[idx] = old
        grad[idx] = (pos - neg) / (2.0 * eps)
        it.iternext()
    return grad


def test_template_match_ncc_locates_exact_patch_and_matches_skimage() -> None:
    """Zero-mean NCC locates shifted/scaled template and matches skimage parity."""
    host = data.camera()[:96, :96].astype(np.float64) / 255.0
    tpl_raw = host[24:41, 35:54].copy()
    tpl_bright = 0.7 * tpl_raw + 0.18

    scores, best_rc = template_match_ncc(host, tpl_bright)
    assert best_rc == (24, 35)
    assert scores[best_rc] > 0.9999

    sk_scores = match_template(host, tpl_bright, pad_input=False)
    np.testing.assert_allclose(scores, sk_scores, atol=1e-9)


def test_minimum_distance_and_gaussian_bayes_linear_quadratic_boundaries() -> None:
    """Bayes recovers optimal linear hyperplane (equal cov) and quadratic boundary."""
    rng = np.random.default_rng(123)
    # Equal spherical clusters: MinimumDistanceClassifier exceeds 96%
    xs0 = rng.multivariate_normal([-2.5, 0.0], [[0.8, 0.0], [0.0, 0.8]], size=300)
    xs1 = rng.multivariate_normal([2.5, 0.0], [[0.8, 0.0], [0.0, 0.8]], size=300)
    mdc_sphere = MinimumDistanceClassifier().fit(
        np.vstack([xs0, xs1]), np.array([0] * 300 + [1] * 300)
    )
    assert mdc_sphere.score(np.vstack([xs0, xs1]), np.array([0] * 300 + [1] * 300)) > 0.96

    # Correlated tilted equal covariances: horizontal mean shift defeats isotropic MDC
    # while Bayes tilts the decision boundary along the narrow minor eigenvector (>97%)
    cov_eq = np.array([[2.0, 1.88], [1.88, 2.0]])
    mu0 = np.array([-1.3, 0.0])
    mu1 = np.array([1.3, 0.0])
    x0 = rng.multivariate_normal(mu0, cov_eq, size=400)
    x1 = rng.multivariate_normal(mu1, cov_eq, size=400)
    x_lin = np.vstack([x0, x1])
    y_lin = np.array([0] * 400 + [1] * 400)

    mdc = MinimumDistanceClassifier().fit(x_lin, y_lin)
    bayes_lin = GaussianBayesClassifier(covariance_mode="pooled", reg=1e-8).fit(x_lin, y_lin)
    assert bayes_lin.score(x_lin, y_lin) > 0.98
    assert bayes_lin.score(x_lin, y_lin) > mdc.score(x_lin, y_lin) + 0.15

    # Hyperplane normal (coef_[1] - coef_[0]) matches theoretical Sigma^-1 (mu1 - mu0)
    assert bayes_lin.coef_ is not None
    w_est = bayes_lin.coef_[1] - bayes_lin.coef_[0]
    w_true = np.linalg.solve(cov_eq, mu1 - mu0)
    cos_sim = float(np.dot(w_est, w_true) / (np.linalg.norm(w_est) * np.linalg.norm(w_true)))
    assert cos_sim > 0.995

    lda = LinearDiscriminantAnalysis().fit(x_lin, y_lin)
    np.testing.assert_array_equal(bayes_lin.predict(x_lin), lda.predict(x_lin))

    # Unequal intersecting covariances: quadratic Bayes clearly beats pooled linear Bayes
    x_q0 = rng.multivariate_normal([0.0, 0.0], [[0.25, 0.0], [0.0, 0.25]], size=300)
    x_q1 = rng.multivariate_normal([0.0, 0.0], [[5.0, 0.0], [0.0, 5.0]], size=300)
    x_quad = np.vstack([x_q0, x_q1])
    y_quad = np.array([0] * 300 + [1] * 300)

    bayes_quad = GaussianBayesClassifier(covariance_mode="full", reg=1e-8).fit(x_quad, y_quad)
    qda = QuadraticDiscriminantAnalysis().fit(x_quad, y_quad)
    assert bayes_quad.score(x_quad, y_quad) > 0.90
    assert (
        bayes_quad.score(x_quad, y_quad)
        > bayes_lin.fit(x_quad, y_quad).score(x_quad, y_quad) + 0.30
    )
    np.testing.assert_array_equal(bayes_quad.predict(x_quad), qda.predict(x_quad))

    # Diagonal covariance Bayes aligns with sklearn GaussianNB
    gnb = GaussianNB().fit(x_lin, y_lin)
    bayes_diag = GaussianBayesClassifier(covariance_mode="diag", reg=1e-9).fit(x_lin, y_lin)
    np.testing.assert_array_equal(bayes_diag.predict(x_lin), gnb.predict(x_lin))


def test_mlp_finite_difference_gradient_check_and_digits_training() -> None:
    """Analytical MLP backprop matches central finite differences within 1e-8."""
    rng = np.random.default_rng(7)
    x_small = rng.normal(size=(8, 6))
    y_small = np.array([0, 1, 2, 0, 1, 2, 1, 0])

    for act in ("tanh", "sigmoid"):
        mlp = MLPClassifierNumPy(
            input_dim=6,
            hidden_dims=(5, 4),
            num_classes=3,
            activation=act,
            weight_decay=0.05,
            random_state=11,
        )
        _, gw, gb = mlp.loss_and_grads(x_small, y_small)
        for layer_idx in range(len(mlp.weights)):
            num_w = _numerical_grad(
                lambda m=mlp: m.loss_and_grads(x_small, y_small)[0], mlp.weights[layer_idx]
            )
            num_b = _numerical_grad(
                lambda m=mlp: m.loss_and_grads(x_small, y_small)[0], mlp.biases[layer_idx]
            )
            np.testing.assert_allclose(gw[layer_idx], num_w, atol=1e-8, rtol=1e-7)
            np.testing.assert_allclose(gb[layer_idx], num_b, atol=1e-8, rtol=1e-7)

    digits = load_digits()
    x_tr, x_te, y_tr, y_te = train_test_split(
        digits.data / 16.0, digits.target, test_size=0.25, random_state=42, stratify=digits.target
    )
    mlp_digits = MLPClassifierNumPy(
        64, (48,), 10, activation="relu", weight_decay=1e-4, random_state=0
    )
    mlp_digits.fit(x_tr, y_tr, epochs=40, lr=0.01, batch_size=64, random_state=0)
    assert mlp_digits.loss_history_[-1] < mlp_digits.loss_history_[0] * 0.2
    assert mlp_digits.score(x_te, y_te) > 0.94


def test_conv2d_and_maxpool2d_finite_difference_and_torch_parity() -> None:
    """Conv2D & MaxPool2D analytical gradients match finite diff (<1e-8) and PyTorch (<1e-12)."""
    rng = np.random.default_rng(19)
    x = rng.normal(size=(2, 3, 7, 8))
    w = rng.normal(size=(4, 3, 3, 3))
    b = rng.normal(size=(4,))

    out, cache = conv2d_forward(x, w, b, stride=2, padding=1)
    dout = rng.normal(size=out.shape)
    dx, dw, db = conv2d_backward(dout, cache)

    num_dx = _numerical_grad(
        lambda: np.sum(conv2d_forward(x, w, b, stride=2, padding=1)[0] * dout), x
    )
    num_dw = _numerical_grad(
        lambda: np.sum(conv2d_forward(x, w, b, stride=2, padding=1)[0] * dout), w
    )
    num_db = _numerical_grad(
        lambda: np.sum(conv2d_forward(x, w, b, stride=2, padding=1)[0] * dout), b
    )
    np.testing.assert_allclose(dx, num_dx, atol=1e-8, rtol=1e-7)
    np.testing.assert_allclose(dw, num_dw, atol=1e-8, rtol=1e-7)
    np.testing.assert_allclose(db, num_db, atol=1e-8, rtol=1e-7)

    # Exact double-precision PyTorch autograd parity
    tx = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    tw = torch.tensor(w, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(b, dtype=torch.float64, requires_grad=True)
    tout = F.conv2d(tx, tw, tb, stride=2, padding=1)
    tout.backward(torch.tensor(dout, dtype=torch.float64))
    assert tx.grad is not None and tw.grad is not None and tb.grad is not None
    np.testing.assert_allclose(out, tout.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(dx, tx.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(dw, tw.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(db, tb.grad.numpy(), atol=1e-12)

    # MaxPool2D forward + backward parity
    xp = rng.uniform(0.0, 10.0, size=(2, 3, 6, 6))
    p_out, p_cache = maxpool2d_forward(xp, kernel_size=2, stride=2)
    dp_out = rng.normal(size=p_out.shape)
    dx_pool = maxpool2d_backward(dp_out, p_cache)
    num_dx_pool = _numerical_grad(
        lambda: np.sum(maxpool2d_forward(xp, kernel_size=2, stride=2)[0] * dp_out), xp
    )
    np.testing.assert_allclose(dx_pool, num_dx_pool, atol=1e-8, rtol=1e-7)

    txp = torch.tensor(xp, dtype=torch.float64, requires_grad=True)
    tp_out = F.max_pool2d(txp, kernel_size=2, stride=2)
    tp_out.backward(torch.tensor(dp_out, dtype=torch.float64))
    assert txp.grad is not None
    np.testing.assert_allclose(p_out, tp_out.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(dx_pool, txp.grad.numpy(), atol=1e-12)


def test_pytorch_cnn_smoke_and_confusion_metrics_on_digits() -> None:
    """Compact PyTorch CNN decreases cross-entropy loss and scores >88% on digits validation."""
    digits = load_digits()
    imgs = digits.images.astype(np.float32) / 16.0
    x_tr, x_va, y_tr, y_va = train_test_split(
        imgs[:600],
        digits.target[:600],
        test_size=0.25,
        random_state=7,
        stratify=digits.target[:600],
    )

    res = train_torch_cnn(
        x_tr,
        y_tr,
        images_val=x_va,
        labels_val=y_va,
        num_classes=10,
        epochs=18,
        lr=5e-3,
        batch_size=32,
        seed=0,
    )
    losses = res["train_losses"]
    assert losses[-1] < losses[0] * 0.35
    assert res["val_acc"] > 0.88
    assert res["conv1_filters"].shape == (8, 1, 3, 3)

    metrics = confusion_matrix_metrics(y_va, res["val_pred"], num_classes=10)
    assert metrics["confusion_matrix"].shape == (10, 10)
    np.testing.assert_allclose(metrics["accuracy"], res["val_acc"], atol=1e-12)
    assert metrics["macro_f1"] > 0.85
