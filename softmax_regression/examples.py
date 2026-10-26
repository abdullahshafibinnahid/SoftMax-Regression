"""Runnable example of package.

use:

    python -m softmax_regression.examples
"""

from __future__ import annotations

import sys

import numpy as np

from .derivation import GRADIENT_DERIVATION, gradient_check, verify_softmax_invariants
from .core import softmax
from .model import SoftmaxRegression


def main() -> None:
    # In some Windows terminals, the default encoding may be cp1252.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8")

    scores = np.array([2.0, 1.0, 0.0])
    print("softmax( [2, 1, 0] ) =")
    print(softmax(scores))

    X = np.array(
        [
            [2.0, 1.0],
            [1.8, 1.2],
            [-2.0, -1.0],
            [-1.5, -1.2],
            [0.0, 2.5],
            [0.2, 2.0],
        ]
    )
    y = np.array([0, 0, 1, 1, 2, 2])

    model = SoftmaxRegression(learning_rate=0.2, epochs=1200, l2=0.001)
    model.fit(X, y)

    print("probabilities:")
    print(model.predict_proba(X))
    print("predictions:", model.predict(X))
    print("accuracy:", model.score(X, y))
    print("final loss:", model.loss_history[-1])
    print("invariants:", verify_softmax_invariants(scores))

    W = np.array([[0.1, -0.2, 0.3], [0.2, 0.1, -0.1]])
    b = np.array([0.0, 0.1, -0.1])
    print("gradient check:", gradient_check(X, y, W, b))
    print("\nDerivation:\n" + GRADIENT_DERIVATION)


if __name__ == "__main__":
    main()
