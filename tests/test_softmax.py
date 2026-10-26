import unittest

import numpy as np

from softmax_regression import (
    SoftmaxRegression,
    cross_entropy,
    gradient_check,
    loss_and_gradient,
    softmax,
    softmax_jacobian,
)


class SoftmaxMathTests(unittest.TestCase):
    def test_softmax_sums_to_one_and_is_stable(self):
        probabilities = softmax(np.array([1000.0, 999.0, 998.0]))
        self.assertTrue(np.all(probabilities > 0))
        self.assertAlmostEqual(float(np.sum(probabilities)), 1.0)
        self.assertEqual(int(np.argmax(probabilities)), 0)

    def test_cross_entropy_uses_true_class(self):
        probabilities = np.array([[0.2, 0.5, 0.3]])
        self.assertAlmostEqual(cross_entropy(probabilities, [1]), -np.log(0.5))

    def test_cross_entropy_reduction_return_types(self):
        probabilities = np.array([[0.2, 0.5, 0.3], [0.6, 0.3, 0.1]])
        labels = [1, 0]
        expected = -np.log(np.array([0.5, 0.6]))

        default_loss: float = cross_entropy(probabilities, labels)
        mean_loss: float = cross_entropy(probabilities, labels, reduction="mean")
        individual_losses: np.ndarray = cross_entropy(
            probabilities, labels, reduction="none"
        )

        self.assertIsInstance(default_loss, float)
        self.assertIsInstance(mean_loss, float)
        self.assertIsInstance(individual_losses, np.ndarray)
        self.assertAlmostEqual(default_loss, float(np.mean(expected)))
        self.assertAlmostEqual(mean_loss, default_loss)
        np.testing.assert_allclose(individual_losses, expected)

    def test_model_loss_returns_mean_float(self):
        X = np.array([[2.0, 1.0], [-2.0, -1.0]])
        labels = [0, 1]
        model = SoftmaxRegression(epochs=5).fit(X, labels)

        loss: float = model.loss(X, labels)
        probabilities = model.predict_proba(X)
        expected = -np.mean(np.log(probabilities[np.arange(2), labels]))

        self.assertIsInstance(loss, float)
        self.assertAlmostEqual(loss, float(expected))

    def test_jacobian_matches_definition(self):
        probabilities = np.array([0.2, 0.5, 0.3])
        expected = np.diag(probabilities) - np.outer(probabilities, probabilities)
        np.testing.assert_allclose(softmax_jacobian(probabilities), expected)

    def test_gradient_check(self):
        X = np.array([[1.0, 2.0], [-1.0, 0.5]])
        y = np.array([0, 1])
        W = np.array([[0.1, -0.2], [0.3, 0.4]])
        b = np.array([0.05, -0.1])
        result = gradient_check(X, y, W, b)
        self.assertTrue(result["passed"], result)

    def test_model_learns_toy_dataset(self):
        X = np.array([[2.0, 1.0], [1.8, 1.2], [-2.0, -1.0], [-1.5, -1.2]])
        y = np.array([0, 0, 1, 1])
        model = SoftmaxRegression(learning_rate=0.2, epochs=500)
        model.fit(X, y)
        self.assertGreaterEqual(model.score(X, y), 0.99)
        self.assertEqual(loss_and_gradient(X, y, model.weights, model.bias)[0] > 0, True)


if __name__ == "__main__":
    unittest.main()
