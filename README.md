# Softmax Regression 

This is a small modular project to learn softmax regression. The main goal here is to keep 
the formulas in a separate function/file, so that they can be directly imported and tested.

## Folder structure

```text
softmax_regression/
├── __init__.py       # direct imports / public API
├── core.py           # softmax, loss, one-hot, gradient
├── model.py          # SoftmaxRegression class
├── derivation.py     # derivation text এবং gradient check
└── examples.py       # runnable example
tests/
└── test_softmax.py   # automated checks
```

## Install dependency

```bash
python -m pip install numpy
```

## Direct import example

```python
import numpy as np

from softmax_regression import (
    SoftmaxRegression,
    cross_entropy,
    gradient_check,
    softmax,
)

probabilities = softmax(np.array([2.0, 1.0, 0.0]))
print(probabilities)
print(cross_entropy(probabilities.reshape(1, -1), [0]))
```

## Using model 

```python
import numpy as np
from softmax_regression import SoftmaxRegression

X = np.array([
    [2.0, 1.0],
    [-2.0, -1.0],
    [0.0, 2.0],
])
y = np.array([0, 1, 2])

model = SoftmaxRegression(learning_rate=0.2, epochs=1000)
model.fit(X, y)

print(model.predict_proba(X))
print(model.predict(X))
print(model.score(X, y))
```

## Importing derivation

```python
from softmax_regression import SOFTMAX_DERIVATION, GRADIENT_DERIVATION

print(SOFTMAX_DERIVATION)
print(GRADIENT_DERIVATION)
```

## Run example

```bash
python -m softmax_regression.examples
```

## Run tests

```bash
python -m unittest discover -s tests -v
```

Main equations:

```text
z = XW + b
p = softmax(z)
L = cross-entropy(p, y)
dL/dz = p - y
dL/dW = X.T @ (p - y) / n
```
