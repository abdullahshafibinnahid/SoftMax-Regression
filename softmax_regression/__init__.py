"""Educational softmax regression package.

This package provides softmax, cross-entropy, analytical gradient and a
small gradient-descent based classifier.
"""

from .core import (
    cross_entropy,
    log_softmax,
    loss_and_gradient,
    one_hot,
    scores_from_linear,
    softmax,
    softmax_jacobian,
)
from .derivation import (
    GRADIENT_DERIVATION,
    SOFTMAX_DERIVATION,
    gradient_check,
    verify_softmax_invariants,
)
from .model import SoftmaxRegression

__all__ = [
    "SoftmaxRegression",
    "softmax",
    "log_softmax",
    "softmax_jacobian",
    "one_hot",
    "cross_entropy",
    "scores_from_linear",
    "loss_and_gradient",
    "SOFTMAX_DERIVATION",
    "GRADIENT_DERIVATION",
    "gradient_check",
    "verify_softmax_invariants",
]
