# ∇ gradlite

**A reverse-mode automatic differentiation engine and neural-network library, built from
scratch on NumPy.**

![CI](https://github.com/sharp-boy799/gradlite/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-numpy-orange)
![License](https://img.shields.io/badge/license-MIT-green)

gradlite does what sits at the core of PyTorch's `autograd`. It records a computation graph as
you do maths on tensors, then walks it backwards to compute exact gradients. On top of that it
provides a `Module` system, layers, losses, optimizers and learning-rate schedules: enough to
train real models.

<p align="center"><img src="assets/spirals.png" width="420" alt="Decision boundary of a gradlite MLP on the spirals dataset"></p>

```python
import gradlite.functional as F
from gradlite import Tensor, nn, optim

model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 3))
opt = optim.Adam(model.parameters(), lr=1e-2)

for xb, yb in loader:
    opt.zero_grad()
    loss = F.cross_entropy(model(Tensor(xb)), yb)
    loss.backward()        # gradients for every parameter
    opt.step()
```

## Features

**Autograd engine** (`tensor.py`)
- N-dimensional tensors with **full NumPy broadcasting**. Gradients are reduced back to each
  input's shape automatically.
- Ops: `+ - * / **`, `@` (vector, matrix and batched matmul), `exp`, `log`, `tanh`, `sigmoid`,
  `relu`, `sum`, `mean`, `max` (splits gradient across ties), `reshape`, `transpose`, and
  slicing and fancy indexing (`np.add.at` scatter in the backward pass).
- **Iterative** topological sort, so graphs thousands of ops deep don't overflow the stack.
- Gradient accumulation for reused tensors, and a `no_grad()` context for inference.

**Neural networks** (`nn.py`, `functional.py`)
- `Module` base class with recursive parameter discovery, `train()`/`eval()`, `state_dict()`,
  and save/load checkpoints.
- `Linear` (He init), `ReLU`, `Tanh`, `Dropout` (inverted), `Sequential`.
- Numerically stable `logsumexp`, `log_softmax`, `cross_entropy` (fine with logits of ±1000),
  `binary_cross_entropy_with_logits` and `mse_loss`.

**Optimization** (`optim.py`)
- `SGD` with momentum, Nesterov and weight decay.
- `Adam` / `AdamW` with bias correction and coupled or decoupled weight decay.
- `CosineSchedule` with linear warmup.

**Verification** (`gradcheck.py`)
- `gradcheck()` compares every analytic gradient with central finite differences.

## How backpropagation works here

```mermaid
flowchart LR
    x((x)) --> mul[mul]
    W((W)) --> mul
    mul --> add[add]
    b((b)) --> add
    add --> relu[relu] --> loss[cross_entropy]
    loss -. "backward()" .-> relu -.-> add -.-> mul
    mul -.-> W & x
    add -.-> b
```

Each op returns a new `Tensor` that keeps references to its inputs and a `_backward` closure
holding the local derivative. `loss.backward()` sorts the graph topologically and calls each
closure in reverse, which is the chain rule applied mechanically. Broadcasting is handled by
summing the upstream gradient over every axis that was expanded in the forward pass.

## Results

`python examples/train_spirals.py --plot`: a 4,547-parameter MLP on the 3-class spirals problem
(not linearly separable). It reaches 100% test accuracy in about 0.6 s on a 2-core VM.

```
epoch    1  loss 0.9045  train acc 0.558  test acc 0.567
epoch   25  loss 0.0287  train acc 0.996  test acc 0.992
epoch  200  loss 0.0102  train acc 0.996  test acc 1.000
```

## Testing

```bash
pip install -e ".[dev]"
pytest
```

43 tests, including **finite-difference gradient checks for every op**, broadcasting and matmul
edge cases, stability on extreme logits, a 5,000-op deep graph, optimizer convergence, and
end-to-end training runs that must reach a target accuracy.

## Roadmap

- [ ] `Conv2d` and `MaxPool2d` via im2col
- [ ] `LayerNorm`, `Embedding` and a tiny character-level transformer
- [ ] Graph visualisation with Graphviz

## License

MIT
