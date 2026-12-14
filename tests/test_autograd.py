import numpy as np
import pytest

import gradlite.functional as F
from gradlite import Tensor, gradcheck, no_grad

rng = np.random.default_rng(0)


def T(*shape, positive=False):
    data = rng.standard_normal(shape)
    if positive:
        data = np.abs(data) + 0.5
    return Tensor(data, requires_grad=True)


@pytest.mark.parametrize(
    "name, fn, shapes",
    [
        ("add_broadcast", lambda a, b: a + b, [(3, 4), (4,)]),
        ("sub_broadcast", lambda a, b: a - b, [(3, 1), (1, 4)]),
        ("mul_broadcast", lambda a, b: a * b, [(2, 3, 4), (3, 1)]),
        ("div", lambda a, b: a / b, [(3, 4), "pos(3, 4)"]),
        ("rdiv_scalar", lambda a: 2.0 / a, ["pos(5,)"]),
        ("pow", lambda a: a**3, [(4,)]),
        ("matmul_2d", lambda a, b: a @ b, [(3, 4), (4, 5)]),
        ("matmul_vec_mat", lambda a, b: a @ b, [(4,), (4, 5)]),
        ("matmul_mat_vec", lambda a, b: a @ b, [(3, 4), (4,)]),
        ("matmul_dot", lambda a, b: a @ b, [(4,), (4,)]),
        ("matmul_batched", lambda a, b: a @ b, [(2, 3, 4), (4, 5)]),
        ("exp", lambda a: a.exp(), [(3, 3)]),
        ("log", lambda a: a.log(), ["pos(3, 3)"]),
        ("tanh", lambda a: a.tanh(), [(3, 3)]),
        ("sigmoid", lambda a: a.sigmoid(), [(3, 3)]),
        ("sum_axis", lambda a: a.sum(axis=1), [(3, 4)]),
        ("mean_keepdims", lambda a: a.mean(axis=0, keepdims=True), [(3, 4)]),
        ("max_axis", lambda a: a.max(axis=1), [(3, 4)]),
        ("max_all", lambda a: a.max(), [(3, 4)]),
        ("reshape", lambda a: a.reshape(2, 6) * 2, [(3, 4)]),
        ("transpose", lambda a: a.transpose(1, 0, 2), [(2, 3, 4)]),
        ("getitem_slice", lambda a: a[1:, ::2], [(3, 4)]),
        ("getitem_fancy", lambda a: a[np.array([0, 2, 0]), np.array([1, 1, 3])], [(3, 4)]),
        ("logsumexp", lambda a: F.logsumexp(a, axis=1), [(3, 5)]),
        ("softmax", lambda a: F.softmax(a) * Tensor(np.arange(5.0)), [(3, 5)]),
        ("composite", lambda a, b: ((a @ b).tanh() * a.sum()).exp().mean(), [(2, 3), (3, 2)]),
    ],
)
def test_gradients_match_finite_differences(name, fn, shapes):
    inputs = []
    for s in shapes:
        if isinstance(s, str):
            inputs.append(T(*eval(s[3:]), positive=True))
        else:
            inputs.append(T(*s))
    assert gradcheck(fn, inputs)


def test_cross_entropy_gradient():
    logits = T(6, 4)
    targets = np.array([0, 3, 1, 1, 2, 0])
    assert gradcheck(lambda x: F.cross_entropy(x, targets), [logits])


def test_bce_with_logits_gradient_and_value():
    logits = T(8)
    y = (rng.random(8) > 0.5).astype(float)
    assert gradcheck(lambda x: F.binary_cross_entropy_with_logits(x, y), [logits])
    p = 1 / (1 + np.exp(-logits.data))
    expected = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    assert np.isclose(F.binary_cross_entropy_with_logits(logits, y).item(), expected)


def test_relu_gradient_away_from_kink():
    x = Tensor(np.array([-2.0, -0.5, 0.5, 2.0]), requires_grad=True)
    x.relu().sum().backward()
    assert np.array_equal(x.grad, [0, 0, 1, 1])


def test_gradient_accumulates_when_reused():
    x = Tensor(3.0, requires_grad=True)
    y = x * x + x  # dy/dx = 2x + 1 = 7
    y.backward()
    assert x.grad == pytest.approx(7.0)


def test_no_grad_disables_tracking():
    x = Tensor(np.ones(3), requires_grad=True)
    with no_grad():
        y = x * 2
    assert not y.requires_grad


def test_deep_graph_does_not_overflow_stack():
    x = Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(5000):
        y = y * 1.0001
    y.backward()
    assert x.grad == pytest.approx(1.0001**5000)


def test_cross_entropy_is_stable_for_huge_logits():
    logits = Tensor(np.array([[1000.0, 0.0, -1000.0]]), requires_grad=True)
    loss = F.cross_entropy(logits, np.array([0]))
    assert np.isfinite(loss.item()) and loss.item() == pytest.approx(0.0, abs=1e-9)
