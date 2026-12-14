import numpy as np
import pytest

import gradlite.functional as F
from gradlite import Tensor, nn, no_grad, optim
from gradlite.data import DataLoader, make_moons, make_spirals, train_test_split


def build(seed=0):
    rng = np.random.default_rng(seed)
    return nn.Sequential(
        nn.Linear(2, 64, rng=rng),
        nn.ReLU(),
        nn.Linear(64, 64, rng=rng),
        nn.ReLU(),
        nn.Linear(64, 3, rng=rng),
    )


def accuracy(model, X, y):
    with no_grad():
        return float((model(Tensor(X)).data.argmax(axis=1) == y).mean())


def test_mlp_learns_spirals():
    X, y = make_spirals(n_per_class=150, seed=1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=1)
    model = build()
    opt = optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(150):
        for xb, yb in DataLoader(Xtr, ytr, batch_size=64, seed=2):
            opt.zero_grad()
            F.cross_entropy(model(Tensor(xb)), yb).backward()
            opt.step()
    assert accuracy(model, Xtr, ytr) > 0.95
    assert accuracy(model, Xte, yte) > 0.85


@pytest.mark.parametrize(
    "make_opt",
    [
        lambda p: optim.SGD(p, lr=0.1),
        lambda p: optim.SGD(p, lr=0.05, momentum=0.9, nesterov=True),
        lambda p: optim.Adam(p, lr=0.1),
        lambda p: optim.Adam(p, lr=0.1, weight_decay=1e-3),
    ],
)
def test_optimizers_minimize_quadratic(make_opt):
    w = nn.Parameter(np.array([5.0, -3.0]))
    opt = make_opt([w])
    for _ in range(300):
        opt.zero_grad()
        ((w - Tensor([1.0, 2.0])) ** 2).sum().backward()
        opt.step()
    assert np.allclose(w.data, [1.0, 2.0], atol=0.05)


def test_logistic_regression_on_moons_with_bce():
    X, y = make_moons(400, noise=0.1, seed=3)
    rng = np.random.default_rng(0)
    model = nn.Sequential(nn.Linear(2, 32, rng=rng), nn.Tanh(), nn.Linear(32, 1, rng=rng))
    opt = optim.Adam(model.parameters(), lr=0.02)
    for _ in range(300):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(model(Tensor(X)).reshape(-1), y).backward()
        opt.step()
    with no_grad():
        pred = model(Tensor(X)).data.reshape(-1) > 0
    assert (pred == y).mean() > 0.95


def test_state_dict_roundtrip(tmp_path):
    a, b = build(0), build(1)
    x = Tensor(np.random.default_rng(0).standard_normal((4, 2)))
    assert not np.allclose(a(x).data, b(x).data)
    a.save(tmp_path / "m.pkl")
    b.load(tmp_path / "m.pkl")
    assert np.allclose(a(x).data, b(x).data)


def test_dropout_train_vs_eval():
    d = nn.Dropout(0.5, rng=np.random.default_rng(0))
    x = Tensor(np.ones((1000,)))
    assert (d(x).data == 0).mean() == pytest.approx(0.5, abs=0.06)
    d.eval()
    assert np.array_equal(d(x).data, x.data)


def test_parameter_count():
    assert build().num_parameters() == 2 * 64 + 64 + 64 * 64 + 64 + 64 * 3 + 3


def test_cosine_schedule():
    w = nn.Parameter(np.zeros(1))
    opt = optim.SGD([w], lr=1.0)
    sched = optim.CosineSchedule(opt, total_steps=100, warmup=10, min_lr=0.0)
    lrs = [sched.step() for _ in range(100)]
    assert lrs[9] == pytest.approx(1.0)
    assert lrs[-1] == pytest.approx(0.0, abs=1e-9)
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))
