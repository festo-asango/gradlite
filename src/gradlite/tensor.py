"""Reverse-mode automatic differentiation over NumPy arrays.

Every operation on a :class:`Tensor` records its inputs and a closure that
propagates gradients back to them. :meth:`Tensor.backward` topologically sorts
the recorded graph and runs those closures in reverse order.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np

ArrayLike = Any

_grad_enabled = True


@contextlib.contextmanager
def no_grad() -> Iterator[None]:
    """Disable graph recording (e.g. for evaluation or optimizer updates)."""
    global _grad_enabled
    prev, _grad_enabled = _grad_enabled, False
    try:
        yield
    finally:
        _grad_enabled = prev


def is_grad_enabled() -> bool:
    return _grad_enabled


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum ``grad`` over the axes that broadcasting expanded to reach ``shape``."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    __array_priority__ = 1000  # make ndarray + Tensor dispatch to Tensor.__radd__

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        *,
        _parents: Sequence[Tensor] = (),
        _op: str = "",
        dtype: Any = np.float64,
    ) -> None:
        self.data = np.asarray(data, dtype=dtype)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self._backward: Callable[[], None] = lambda: None
        self._parents = tuple(_parents)
        self._op = _op

    # -------------------------------------------------------------- basics
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def T(self) -> Tensor:
        return self.transpose()

    def numpy(self) -> np.ndarray:
        return self.data

    def item(self) -> float:
        return self.data.item()

    def detach(self) -> Tensor:
        return Tensor(self.data.copy())

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        grad = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({np.array2string(self.data, precision=4)}{grad})"

    @staticmethod
    def _wrap(x: ArrayLike | Tensor) -> Tensor:
        return x if isinstance(x, Tensor) else Tensor(x)

    def _make(self, data: np.ndarray, parents: Sequence[Tensor], op: str) -> Tensor:
        track = _grad_enabled and any(p.requires_grad for p in parents)
        return Tensor(data, requires_grad=track, _parents=parents if track else (), _op=op)

    def _accum(self, g: np.ndarray) -> None:
        if not self.requires_grad:
            return
        self.grad = g.copy() if self.grad is None else self.grad + g

    # ------------------------------------------------------------ backward
    def backward(self, grad: ArrayLike | None = None) -> None:
        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")
        if grad is None:
            if self.size != 1:
                raise RuntimeError("grad must be given for non-scalar outputs")
            grad = np.ones_like(self.data)

        order: list[Tensor] = []
        seen: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:  # iterative DFS so deep graphs don't hit the recursion limit
            node, done = stack.pop()
            if done:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            stack.extend((p, False) for p in node._parents if id(p) not in seen)

        self.grad = np.asarray(grad, dtype=self.data.dtype) + (
            0 if self.grad is None else self.grad
        )
        for node in reversed(order):
            if node.requires_grad and node.grad is not None:
                node._backward()

    def zero_grad(self) -> None:
        self.grad = None

    # ---------------------------------------------------------- arithmetic
    def __add__(self, other: ArrayLike | Tensor) -> Tensor:
        o = self._wrap(other)
        out = self._make(self.data + o.data, (self, o), "add")

        def _backward() -> None:
            self._accum(_unbroadcast(out.grad, self.shape))
            o._accum(_unbroadcast(out.grad, o.shape))

        out._backward = _backward
        return out

    __radd__ = __add__

    def __mul__(self, other: ArrayLike | Tensor) -> Tensor:
        o = self._wrap(other)
        out = self._make(self.data * o.data, (self, o), "mul")

        def _backward() -> None:
            self._accum(_unbroadcast(out.grad * o.data, self.shape))
            o._accum(_unbroadcast(out.grad * self.data, o.shape))

        out._backward = _backward
        return out

    __rmul__ = __mul__

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other: ArrayLike | Tensor) -> Tensor:
        return self + (-self._wrap(other))

    def __rsub__(self, other: ArrayLike | Tensor) -> Tensor:
        return self._wrap(other) + (-self)

    def __truediv__(self, other: ArrayLike | Tensor) -> Tensor:
        return self * self._wrap(other) ** -1.0

    def __rtruediv__(self, other: ArrayLike | Tensor) -> Tensor:
        return self._wrap(other) * self**-1.0

    def __pow__(self, exponent: float) -> Tensor:
        if isinstance(exponent, Tensor):
            raise TypeError("only scalar exponents are supported")
        out = self._make(self.data**exponent, (self,), f"pow{exponent}")

        def _backward() -> None:
            self._accum(out.grad * exponent * self.data ** (exponent - 1))

        out._backward = _backward
        return out

    def __matmul__(self, other: ArrayLike | Tensor) -> Tensor:
        o = self._wrap(other)
        out = self._make(self.data @ o.data, (self, o), "matmul")

        def _backward() -> None:
            g = out.grad
            a, b = self.data, o.data
            if a.ndim == 1 and b.ndim == 1:
                self._accum(g * b)
                o._accum(g * a)
                return
            a2 = a[None, :] if a.ndim == 1 else a
            b2 = b[:, None] if b.ndim == 1 else b
            g2 = g
            if a.ndim == 1:
                g2 = np.expand_dims(g2, -2)
            if b.ndim == 1:
                g2 = np.expand_dims(g2, -1)
            ga = g2 @ np.swapaxes(b2, -1, -2)
            gb = np.swapaxes(a2, -1, -2) @ g2
            if a.ndim == 1:
                ga = ga.reshape(-1, a.shape[0]).sum(axis=0)
            if b.ndim == 1:
                gb = gb.reshape(-1, b.shape[0]).sum(axis=0)
            self._accum(_unbroadcast(ga, a.shape))
            o._accum(_unbroadcast(gb, b.shape))

        out._backward = _backward
        return out

    # --------------------------------------------------------- elementwise
    def exp(self) -> Tensor:
        e = np.exp(self.data)
        out = self._make(e, (self,), "exp")
        out._backward = lambda: self._accum(out.grad * e)
        return out

    def log(self) -> Tensor:
        out = self._make(np.log(self.data), (self,), "log")
        out._backward = lambda: self._accum(out.grad / self.data)
        return out

    def relu(self) -> Tensor:
        mask = self.data > 0
        out = self._make(self.data * mask, (self,), "relu")
        out._backward = lambda: self._accum(out.grad * mask)
        return out

    def tanh(self) -> Tensor:
        t = np.tanh(self.data)
        out = self._make(t, (self,), "tanh")
        out._backward = lambda: self._accum(out.grad * (1 - t * t))
        return out

    def sigmoid(self) -> Tensor:
        s = 1.0 / (1.0 + np.exp(-self.data))
        out = self._make(s, (self,), "sigmoid")
        out._backward = lambda: self._accum(out.grad * s * (1 - s))
        return out

    # ---------------------------------------------------------- reductions
    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        out = self._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward() -> None:
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._accum(np.broadcast_to(g, self.shape))

        out._backward = _backward
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        n = self.size if axis is None else np.prod([self.shape[a] for a in np.atleast_1d(axis)])
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def max(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        m = self.data.max(axis=axis, keepdims=True)
        out = self._make(m if keepdims else np.squeeze(m, axis=axis), (self,), "max")

        def _backward() -> None:
            mask = self.data == m
            mask = mask / mask.sum(axis=axis, keepdims=True)  # split ties evenly
            g = out.grad if keepdims else np.expand_dims(out.grad, axis if axis is not None else ())
            self._accum(mask * g)

        out._backward = _backward
        return out

    # ------------------------------------------------------------- shaping
    def reshape(self, *shape: int) -> Tensor:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = self._make(self.data.reshape(shape), (self,), "reshape")
        out._backward = lambda: self._accum(out.grad.reshape(self.shape))
        return out

    def transpose(self, *axes: int) -> Tensor:
        ax = axes or None
        out = self._make(np.transpose(self.data, ax), (self,), "transpose")

        def _backward() -> None:
            inv = None if ax is None else np.argsort(ax)
            self._accum(np.transpose(out.grad, inv))

        out._backward = _backward
        return out

    def __getitem__(self, idx: Any) -> Tensor:
        if isinstance(idx, Tensor):
            idx = idx.data.astype(int)
        out = self._make(self.data[idx], (self,), "getitem")

        def _backward() -> None:
            g = np.zeros_like(self.data)
            np.add.at(g, idx, out.grad)
            self._accum(g)

        out._backward = _backward
        return out


# ------------------------------------------------------------- constructors
def tensor(data: ArrayLike, requires_grad: bool = False) -> Tensor:
    return Tensor(data, requires_grad=requires_grad)


def zeros(*shape: int, requires_grad: bool = False) -> Tensor:
    return Tensor(np.zeros(shape), requires_grad=requires_grad)


def ones(*shape: int, requires_grad: bool = False) -> Tensor:
    return Tensor(np.ones(shape), requires_grad=requires_grad)


def randn(
    *shape: int, requires_grad: bool = False, rng: np.random.Generator | None = None
) -> Tensor:
    rng = rng or np.random.default_rng()
    return Tensor(rng.standard_normal(shape), requires_grad=requires_grad)
