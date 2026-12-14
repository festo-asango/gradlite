"""Losses and activations built from differentiable primitives."""

from __future__ import annotations

import numpy as np

from .tensor import Tensor


def relu(x: Tensor) -> Tensor:
    return x.relu()


def tanh(x: Tensor) -> Tensor:
    return x.tanh()


def sigmoid(x: Tensor) -> Tensor:
    return x.sigmoid()


def logsumexp(x: Tensor, axis: int = -1, keepdims: bool = False) -> Tensor:
    # subtract the (constant) max for numerical stability
    shift = Tensor(x.data.max(axis=axis, keepdims=True))
    out = (x - shift).exp().sum(axis=axis, keepdims=True).log() + shift
    return out if keepdims else out.reshape(np.squeeze(out.data, axis=axis).shape)


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    return x - logsumexp(x, axis=axis, keepdims=True)


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    return log_softmax(x, axis=axis).exp()


def cross_entropy(logits: Tensor, targets: np.ndarray | Tensor) -> Tensor:
    """Mean negative log-likelihood of integer class ``targets``."""
    t = targets.data if isinstance(targets, Tensor) else np.asarray(targets)
    t = t.astype(int)
    logp = log_softmax(logits, axis=-1)
    picked = logp[np.arange(len(t)), t]
    return -picked.mean()


def mse_loss(pred: Tensor, target: np.ndarray | Tensor) -> Tensor:
    diff = pred - target
    return (diff * diff).mean()


def binary_cross_entropy_with_logits(logits: Tensor, target: np.ndarray | Tensor) -> Tensor:
    """Numerically stable mean BCE on raw logits.

    Uses ``max(x, 0) - x*y + log(1 + exp(-|x|))`` for the value and the closed
    form ``(sigmoid(x) - y) / n`` for the gradient.
    """
    y = target.data if isinstance(target, Tensor) else np.asarray(target, dtype=float)
    x = logits.data
    value = (np.maximum(x, 0) - x * y + np.log1p(np.exp(-np.abs(x)))).mean()
    out = logits._make(np.asarray(value), (logits,), "bce")
    n = logits.size

    def _backward() -> None:
        sig = 1.0 / (1.0 + np.exp(-x))
        logits._accum(out.grad * (sig - y) / n)

    out._backward = _backward
    return out
