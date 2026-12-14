"""Finite-difference gradient checking."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .tensor import Tensor


def numerical_grad(f: Callable[[], float], x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=[["readwrite"]])
    while not it.finished:
        i = it.multi_index
        orig = x[i]
        x[i] = orig + eps
        fp = f()
        x[i] = orig - eps
        fm = f()
        x[i] = orig
        grad[i] = (fp - fm) / (2 * eps)
        it.iternext()
    return grad


def gradcheck(
    fn: Callable[..., Tensor], inputs: Sequence[Tensor], atol: float = 1e-5, rtol: float = 1e-4
) -> bool:
    """Compare autograd gradients of ``fn(*inputs).sum()`` to central differences.

    Raises ``AssertionError`` with the worst mismatch if they disagree.
    """
    for t in inputs:
        t.grad = None
    out = fn(*inputs).sum()
    out.backward()
    for k, t in enumerate(inputs):
        if not t.requires_grad:
            continue

        def scalar() -> float:
            return float(fn(*inputs).sum().data)

        num = numerical_grad(scalar, t.data)
        ana = t.grad if t.grad is not None else np.zeros_like(t.data)
        if not np.allclose(ana, num, atol=atol, rtol=rtol):
            err = np.abs(ana - num).max()
            raise AssertionError(f"gradient mismatch for input {k}: max abs error {err:.3e}")
    return True
