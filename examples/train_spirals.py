"""Train an MLP on the 3-class spirals problem and plot its decision boundary.

python examples/train_spirals.py            # train + print metrics
python examples/train_spirals.py --plot     # also save assets/spirals.png
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import gradlite.functional as F
from gradlite import Tensor, nn, no_grad, optim
from gradlite.data import DataLoader, make_spirals, train_test_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    X, y = make_spirals(n_per_class=200, n_classes=3, seed=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=0)
    rng = np.random.default_rng(0)
    model = nn.Sequential(
        nn.Linear(2, 64, rng=rng),
        nn.ReLU(),
        nn.Linear(64, 64, rng=rng),
        nn.ReLU(),
        nn.Linear(64, 3, rng=rng),
    )
    print(model)
    print(f"parameters: {model.num_parameters():,}\n")

    loader = DataLoader(Xtr, ytr, batch_size=64, seed=0)
    opt = optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)
    sched = optim.CosineSchedule(opt, total_steps=args.epochs * len(loader), warmup=50)

    def acc(Xs, ys):
        with no_grad():
            return (model(Tensor(Xs)).data.argmax(1) == ys).mean()

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(Tensor(xb)), yb)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(xb)
        if epoch % 25 == 0 or epoch == 1:
            print(
                f"epoch {epoch:4d}  loss {total / len(Xtr):.4f}  "
                f"train acc {acc(Xtr, ytr):.3f}  test acc {acc(Xte, yte):.3f}"
            )
    print(f"\ntrained in {time.perf_counter() - t0:.1f}s")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xx, yy = np.meshgrid(np.linspace(-1.2, 1.2, 300), np.linspace(-1.2, 1.2, 300))
        with no_grad():
            zz = model(Tensor(np.c_[xx.ravel(), yy.ravel()])).data.argmax(1).reshape(xx.shape)
        colors = ["#4C78A8", "#F58518", "#54A24B"]
        fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
        ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5, 2.5], colors=colors, alpha=0.25)
        for c in range(3):
            ax.scatter(*X[y == c].T, s=12, color=colors[c], edgecolor="white", linewidth=0.3)
        ax.set_title(f"gradlite MLP on spirals — test accuracy {acc(Xte, yte):.1%}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        out = Path(__file__).resolve().parent.parent / "assets" / "spirals.png"
        out.parent.mkdir(exist_ok=True)
        fig.tight_layout()
        fig.savefig(out)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
