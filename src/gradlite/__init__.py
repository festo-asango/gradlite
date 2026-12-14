"""gradlite: a small reverse-mode autodiff engine and neural-network library on NumPy."""

from . import data, functional, nn, optim
from .gradcheck import gradcheck
from .tensor import Tensor, is_grad_enabled, no_grad, ones, randn, tensor, zeros

__all__ = [
    "Tensor",
    "data",
    "functional",
    "gradcheck",
    "is_grad_enabled",
    "nn",
    "no_grad",
    "ones",
    "optim",
    "randn",
    "tensor",
    "zeros",
]
__version__ = "0.1.0"
