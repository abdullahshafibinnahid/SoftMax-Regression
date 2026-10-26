"""Small, dependency-light SoftmaxRegression classifier."""

from __future__ import annotations

import numpy as np

from .core import cross_entropy, loss_and_gradient, softmax, scores_from_linear


class SoftmaxRegression:
    """Multi-class linear classifier trained with gradient descent.

    Args:
    learning_rate: Step size per update.
    epochs: Number of times training will be run on the entire dataset.
    l2: Optional L2 regularization strength.
    fit_intercept: Whether to train the bias vector.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        epochs: int = 1000,
        l2: float = 0.0,
        fit_intercept: bool = True,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if epochs <= 0:
            raise ValueError("epochs must be positive integar")
        if l2 < 0:
            raise ValueError("l2 can not be negative")
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.l2 = float(l2)
        self.fit_intercept = bool(fit_intercept)
        self.weights: np.ndarray | None = None
        self.bias: np.ndarray | None = None
        self.loss_history: list[float] = []

    def fit(self, X: np.ndarray, labels: np.ndarray | list[int]) -> "SoftmaxRegression":
        """Trains the model with the entire dataset and returns ``self``."""

        features = np.asarray(X, dtype=float)
        y = np.asarray(labels, dtype=int).reshape(-1)
        if features.ndim != 2 or features.shape[0] != y.size:
            raise ValueError("The number of rows in X must be the number of labels.")
        if y.size == 0:
            raise ValueError("training data can not be empty")
        if np.any(y < 0):
            raise ValueError("class label can not be negative")

        n_features = features.shape[1]
        n_classes = int(np.max(y) + 1)
        self.weights = np.zeros((n_features, n_classes), dtype=float)
        self.bias = np.zeros(n_classes, dtype=float)
        self.loss_history = []

        for _ in range(self.epochs):
            loss, _, gradient_W, gradient_b = loss_and_gradient(
                features, y, self.weights, self.bias, l2=self.l2
            )
            self.weights -= self.learning_rate * gradient_W
            if self.fit_intercept:
                self.bias -= self.learning_rate * gradient_b
            self.loss_history.append(loss)
        return self

    def _check_fitted(self) -> tuple[np.ndarray, np.ndarray]:
        if self.weights is None or self.bias is None:
            raise RuntimeError("First you need to run fit(X, labels)")
        return self.weights, self.bias

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Returns the raw linear score for each class."""

        weights, bias = self._check_fitted()
        return scores_from_linear(X, weights, bias)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns the class probability of each example."""

        return softmax(self.decision_function(X), axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns the class with the highest probability."""

        return np.argmax(self.predict_proba(X), axis=1)

    def score(self, X: np.ndarray, labels: np.ndarray | list[int]) -> float:
        """Returns classification accuracy."""

        y = np.asarray(labels, dtype=int).reshape(-1)
        predictions = self.predict(X)
        if predictions.shape != y.shape:
            raise ValueError("The example numbers of X and labels do not match.")
        return float(np.mean(predictions == y))

    def loss(self, X: np.ndarray, labels: np.ndarray | list[int]) -> float:
        """Returns the cross-entropy loss given the current parameters."""

        probabilities = self.predict_proba(X)
        return cross_entropy(probabilities, labels)
