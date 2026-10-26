"""Derivation of Softmax and finite-difference gradient check."""

from __future__ import annotations

import numpy as np

from .core import loss_and_gradient, softmax


SOFTMAX_DERIVATION = r"""
Softmax:

    p_k = exp(z_k) / sum_j exp(z_j)

Cross-entropy:

    L = -sum_k y_k log(p_k)

Since

    log(p_k) = z_k - log(sum_j exp(z_j))

So

    L = -sum_k y_k z_k + log(sum_j exp(z_j))

Here we take sum_k y_k = 1.
""".strip()


GRADIENT_DERIVATION = r"""
Gradient:

    dL/dz_m = -y_m + exp(z_m) / sum_j exp(z_j)
           = p_m - y_m

So that:

    dL/dz = p - y
    dL/dw_k = (p_k - y_k) x
    dL/db_k = p_k - y_k
""".strip()


def verify_softmax_invariants(scores: np.ndarray | list[float]) -> dict[str, bool]:
    """Calculating basic invariant of Softmax"""

    probabilities = softmax(scores)
    return {
        "all_positive": bool(np.all(probabilities > 0.0)),
        "sum_is_one": bool(np.isclose(np.sum(probabilities), 1.0)),
        "same_argmax": bool(np.argmax(probabilities) == np.argmax(scores)),
    }


def gradient_check(
    X: np.ndarray,
    labels: np.ndarray | list[int],
    W: np.ndarray,
    b: np.ndarray,
    epsilon: float = 1e-6,
) -> dict[str, float | bool]:
    """Analytical gradient is verified by finite difference.

    Numerical derivative:

        dL/dtheta ≈ [L(theta + eps) - L(theta - eps)] / (2 eps)
    """

    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    weights = np.asarray(W, dtype=float).copy()
    bias = np.asarray(b, dtype=float).copy()
    _, _, analytic_W, analytic_b = loss_and_gradient(X, labels, weights, bias)

    numeric_W = np.zeros_like(weights)
    for index in np.ndindex(weights.shape):
        plus = weights.copy()
        minus = weights.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        plus_loss = loss_and_gradient(X, labels, plus, bias)[0]
        minus_loss = loss_and_gradient(X, labels, minus, bias)[0]
        numeric_W[index] = (plus_loss - minus_loss) / (2.0 * epsilon)

    numeric_b = np.zeros_like(bias)
    for index in np.ndindex(bias.shape):
        plus = bias.copy()
        minus = bias.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        plus_loss = loss_and_gradient(X, labels, weights, plus)[0]
        minus_loss = loss_and_gradient(X, labels, weights, minus)[0]
        numeric_b[index] = (plus_loss - minus_loss) / (2.0 * epsilon)

    max_error = float(
        max(
            np.max(np.abs(analytic_W - numeric_W)),
            np.max(np.abs(analytic_b - numeric_b)),
        )
    )
    return {
        "passed": bool(max_error < 1e-5),
        "max_absolute_error": max_error,
    }
