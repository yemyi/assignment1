"""We encourage you to create your own test cases, which helps
you confirm the correctness of your implementation.

If you are interested, you can write your own tests in this file
and share them with us by including this file in your submission.
Please make the tests "pytest compatible" by starting each test
function name with prefix "test_".

We appreciate it if you can share your tests, which can help
improve this course and the assignment. However, please note that
this part is voluntary -- you will not get more scores by sharing
test cases, and conversely, will not get fewer scores if you do
not share.
"""

from collections.abc import Callable

import numpy as np

import auto_diff as ad
from logistic_regression import logistic_regression, softmax_loss


def _numerical_gradient(
    f: Callable[[np.ndarray], float], x_val: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    """Compute the central-difference gradient of scalar function f at x_val."""
    grad = np.zeros_like(x_val)
    for idx in np.ndindex(x_val.shape):
        plus = x_val.copy()
        minus = x_val.copy()
        plus[idx] += eps
        minus[idx] -= eps
        grad[idx] = (f(plus) - f(minus)) / (2 * eps)
    return grad


def test_softmax_loss_value_and_gradient():
    rng = np.random.default_rng(0)
    batch_size, num_classes = 4, 5
    z_val = rng.normal(size=(batch_size, num_classes))
    labels = rng.integers(0, num_classes, size=batch_size)
    y_val = np.eye(num_classes)[labels]

    z = ad.Variable("z")
    y = ad.Variable("y")
    loss = softmax_loss(z, y, batch_size)
    loss_val = ad.Evaluator([loss]).run({z: z_val, y: y_val})[0]
    expected = (np.log(np.exp(z_val).sum(axis=1)) - (z_val * y_val).sum(axis=1)).mean()
    np.testing.assert_allclose(loss_val, expected)
    assert np.shape(loss_val) == ()

    grad_z = ad.gradients(loss, [z])[0]
    grad_val = ad.Evaluator([grad_z]).run({z: z_val, y: y_val})[0]
    softmax = np.exp(z_val) / np.exp(z_val).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(grad_val, (softmax - y_val) / batch_size)


def test_logistic_regression_value_and_gradient():
    rng = np.random.default_rng(1)
    batch_size, in_features, num_classes = 3, 4, 2
    x_val = rng.normal(size=(batch_size, in_features))
    w_val = rng.normal(size=(in_features, num_classes))
    b_val = rng.normal(size=(num_classes,))

    x = ad.Variable("x")
    w = ad.Variable("w")
    b = ad.Variable("b")
    logits = logistic_regression(x, w, b)
    logits_val = ad.Evaluator([logits]).run({x: x_val, w: w_val, b: b_val})[0]
    np.testing.assert_allclose(logits_val, x_val @ w_val + b_val)

    loss = ad.sum_op(logits, axis=None, keepdims=False)
    grad_w, grad_b = ad.gradients(loss, [w, b])
    grad_w_val, grad_b_val = ad.Evaluator([grad_w, grad_b]).run(
        {x: x_val, w: w_val, b: b_val}
    )
    assert grad_b_val.shape == (num_classes,)

    def f_w(w_new: np.ndarray) -> float:
        return float((x_val @ w_new + b_val).sum())

    def f_b(b_new: np.ndarray) -> float:
        return float((x_val @ w_val + b_new).sum())

    np.testing.assert_allclose(grad_w_val, _numerical_gradient(f_w, w_val), atol=1e-6)
    np.testing.assert_allclose(grad_b_val, _numerical_gradient(f_b, b_val), atol=1e-6)


def test_gradients_unused_node_returns_zeros():
    x1_val = np.array([[1.0, -2.0], [0.5, 3.0]])
    x2_val = np.array([[4.0, 0.0], [-1.0, 2.0]])
    unused_val = np.array([[7.0, 8.0], [9.0, 10.0]])

    x1 = ad.Variable("x1")
    x2 = ad.Variable("x2")
    unused = ad.Variable("unused")
    y = x1 * x2
    grad_x1, grad_x2, grad_unused = ad.gradients(y, [x1, x2, unused])
    grad_x1_val, grad_x2_val, grad_unused_val = ad.Evaluator(
        [grad_x1, grad_x2, grad_unused]
    ).run({x1: x1_val, x2: x2_val, unused: unused_val})

    np.testing.assert_allclose(grad_x1_val, x2_val)
    np.testing.assert_allclose(grad_x2_val, x1_val)
    np.testing.assert_allclose(grad_unused_val, np.zeros_like(unused_val))
    assert grad_unused_val.shape == unused_val.shape


def test_exp_log_sum_gradient_matches_softmax():
    rng = np.random.default_rng(2)
    x_val = rng.uniform(0.5, 2.0, size=(3, 2))

    x = ad.Variable("x")
    log_sum_exp = ad.log(ad.sum_op(ad.exp(x), axis=1, keepdims=True))
    loss = ad.sum_op(log_sum_exp, axis=None, keepdims=False)
    grad_x = ad.gradients(loss, [x])[0]
    grad_val = ad.Evaluator([grad_x]).run({x: x_val})[0]

    softmax = np.exp(x_val) / np.exp(x_val).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(grad_val, softmax)


def test_expand_dims_and_transpose():
    rng = np.random.default_rng(3)
    x_val = rng.normal(size=(2, 3))

    x = ad.Variable("x")
    expanded = ad.expand_dims(x, axis=1)
    transposed = ad.transpose(expanded)
    expanded_val, transposed_val = ad.Evaluator([expanded, transposed]).run({x: x_val})

    assert expanded_val.shape == (2, 1, 3)
    assert transposed_val.shape == (3, 1, 2)
    np.testing.assert_allclose(expanded_val, x_val[:, None, :])
    np.testing.assert_allclose(transposed_val, expanded_val.T)

    loss = ad.sum_op(transposed, axis=None, keepdims=False)
    grad_x = ad.gradients(loss, [x])[0]
    grad_val = ad.Evaluator([grad_x]).run({x: x_val})[0]
    np.testing.assert_allclose(grad_val, np.ones_like(x_val))
