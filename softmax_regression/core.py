"""Main mathematical functions of Softmax regression

Main equations:

    z = XW + b
    p_k = exp(z_k) / sum_j exp(z_j)
    L = -sum_k y_k log(p_k)
    dL/dz = p - y

Here we used NumPy vectorization ; not JavaScript.
"""

from __future__ import annotations

from typing import Literal, overload

import numpy as np


Array = np.ndarray


def _as_float_array(values: Array | list[float]) -> Array:
    """Converts input to a float NumPy array."""

    return np.asarray(values, dtype=float)


def softmax(scores: Array | list[float], axis: int = -1) -> Array:
    """Numerically stable softmax is calculated.

    ``softmax(z) == softmax(z - max(z))`` is used to avoid overflow from large exponentials. 
The class is taken on the last axis.
    """

    z = _as_float_array(scores)
    shifted = z - np.max(z, axis=axis, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=axis, keepdims=True)


def log_softmax(scores: Array | list[float], axis: int = -1) -> Array:
    """Numerically stable log-softmax calculation."""

    z = _as_float_array(scores)
    maximum = np.max(z, axis=axis, keepdims=True)
    shifted = z - maximum
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def softmax_jacobian(probabilities: Array | list[float]) -> Array:
    """The softmax Jacobian of a single probability vector is given.

    If ``p = softmax(z)``, then:

        J_ij = p_i (delta_ij - p_j)

    Matrix form: ``diag(p) - p p^T``.
    """

    p = _as_float_array(probabilities).reshape(-1)
    if p.size == 0:
        raise ValueError("probabilities can not be zero")
    if not np.isclose(np.sum(p), 1.0):
        raise ValueError("The sum of probabilities must be 1")
    return np.diag(p) - np.outer(p, p)


def one_hot(labels: Array | list[int], n_classes: int | None = None) -> Array:
    """Converts integer labels to a one-hot matrix."""

    y = np.asarray(labels, dtype=int).reshape(-1)
    if y.size == 0:
        raise ValueError("labels can not be zero")
    if np.any(y < 0):
        raise ValueError("class label can not be negative")

    classes = int(np.max(y) + 1) if n_classes is None else int(n_classes)
    if classes <= int(np.max(y)):
        raise ValueError("n_classes must be greater than all labels")

    result = np.zeros((y.size, classes), dtype=float)
    result[np.arange(y.size), y] = 1.0
    return result


def scores_from_linear(X: Array, W: Array, b: Array) -> Array:
    """Linear scores calculate ``Z = XW + b``"""

    features = _as_float_array(X)
    weights = _as_float_array(W)
    bias = _as_float_array(b).reshape(-1)
    if features.ndim != 2 or weights.ndim != 2:
        raise ValueError("X and W both must be 2D matrix")
    if features.shape[1] != weights.shape[0]:
        raise ValueError("The feature number of X and the row number of W do not match.")
    if weights.shape[1] != bias.size:
        raise ValueError("The class number of W and the size of b do not match.")
    return features @ weights + bias


@overload
def cross_entropy(
    probabilities: Array,
    labels: Array | list[int],
    reduction: Literal["mean"] = "mean",
    epsilon: float = 1e-15,
) -> float: ...


@overload
def cross_entropy(
    probabilities: Array,
    labels: Array | list[int],
    reduction: Literal["none"],
    epsilon: float = 1e-15,
) -> Array: ...


@overload
def cross_entropy(
    probabilities: Array,
    labels: Array | list[int],
    reduction: str,
    epsilon: float = 1e-15,
) -> float | Array: ...


def cross_entropy(
    probabilities: Array,
    labels: Array | list[int],
    reduction: str = "mean",
    epsilon: float = 1e-15,
) -> float | Array:
    """Returns the cross-entropy loss for integer labels.

       Returns the scalar average loss if ``reduction="mean"``, 
       and the loss vector for each example if ``"none"``.
    """

    p = _as_float_array(probabilities)
    y = np.asarray(labels, dtype=int).reshape(-1)
    if p.ndim != 2 or p.shape[0] != y.size:
        raise ValueError("shape of probabilities must be in (n_examples, n_classes)")
    if np.any(y < 0) or np.any(y >= p.shape[1]):
        raise ValueError("class of labels probability matrix msut be in range")
    if reduction not in {"mean", "none"}:
        raise ValueError('reduction can be only "mean" or "none"')

    chosen = np.clip(p[np.arange(y.size), y], epsilon, 1.0)
    losses = -np.log(chosen)
    return float(np.mean(losses)) if reduction == "mean" else losses


def loss_and_gradient(
    X: Array,
    labels: Array | list[int],
    W: Array,
    b: Array,
    l2: float = 0.0,
) -> tuple[float, Array, Array, Array]:
    """Give back loss and analytical gradients 

    Returns:
        ``(loss, probabilities, gradient_W, gradient_b)``

    Equation:

        dL/dZ = (P - Y) / n
        dL/dW = X.T @ dL/dZ + l2 * W
        dL/db = sum(dL/dZ, axis=0)
    """

    features = _as_float_array(X)
    y = np.asarray(labels, dtype=int).reshape(-1)
    if features.ndim != 2 or features.shape[0] != y.size:
        raise ValueError("Number of row of X must be equal to the number of labels")
    if l2 < 0:
        raise ValueError("l2 can not be negative")

    scores = scores_from_linear(features, W, b)
    log_probabilities = log_softmax(scores, axis=1)
    probabilities = np.exp(log_probabilities)
    loss = cross_entropy(probabilities, y)
    if l2:
        loss += 0.5 * l2 * float(np.sum(np.asarray(W, dtype=float) ** 2))

    targets = one_hot(y, n_classes=probabilities.shape[1])
    d_scores = (probabilities - targets) / features.shape[0]
    gradient_W = features.T @ d_scores + l2 * np.asarray(W, dtype=float)
    gradient_b = np.sum(d_scores, axis=0)
    return float(loss), probabilities, gradient_W, gradient_b
