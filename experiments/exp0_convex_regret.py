"""
STEP 9 -- Online convex optimisation: the setting of Theorems 3.1 (CoBA) and 2 (ACoBA)
=====================================================================================
Problem 2.1: minimise sum_t f_t(x) over a box F = [-r, r]^N, where f_t is the
L2-regularised binary logistic loss on the t-th mini-batch of MNIST (digit < 5
vs >= 5).  We use the theory's step size alpha_t = alpha / sqrt(t) and the
weighted projection Pi_{F, V^{1/2}}, which for a box and a diagonal metric is
coordinate-wise clipping.

We report the average regret  R(T)/T = (1/T) sum_t [f_t(x_t) - f_t(x*)],
which both theorems predict to go to 0.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from coba import CoBA, ACoBA      # noqa: E402
from coba import data as D        # noqa: E402

torch.set_num_threads(1)
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "convex")
os.makedirs(OUT, exist_ok=True)
R_BOX, LAM = 1.0, 1e-4


def problem(n=20000, bs=64, passes=5, seed=0):
    xtr, ytr, _, _ = D.mnist_rows(n, 1000, seed)
    X = torch.cat([xtr.reshape(len(ytr), -1), torch.ones(len(ytr), 1)], 1).double()
    y = (ytr >= 5).double()
    g = torch.Generator().manual_seed(seed)
    batches = []
    for _ in range(passes):                       # each pass = a fresh random order of the data
        perm = torch.randperm(len(y), generator=g)
        batches += [perm[i:i + bs] for i in range(0, len(y), bs)]
    return X, y, batches


def f(w, X, y):
    return torch.nn.functional.binary_cross_entropy_with_logits(X @ w, y) + 0.5 * LAM * (w @ w)


def solve_xstar(X, y, batches, iters=3000):
    """x* = argmin_{x in F} sum_t f_t(x): projected full-batch Adam with decaying lr (convex)."""
    counts = torch.zeros(len(y), dtype=torch.float64)
    for b in batches:
        counts[b] += 1.0 / len(b)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    for k in range(iters):
        opt.zero_grad()
        z = X @ w
        loss = (counts * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).sum() \
            + 0.5 * LAM * len(batches) * (w @ w)
        loss.backward(); opt.step()
        for gr in opt.param_groups:
            gr["lr"] = 0.05 / np.sqrt(1 + k / 100)
        with torch.no_grad():
            w.clamp_(-R_BOX, R_BOX)
    return w.detach()


def run(name, X, y, batches, xstar, alpha):
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    if name == "AMSGrad":
        opt = CoBA([w], lr=alpha, M=0.0, lr_schedule="sqrt")              # CoBA with M=0 is AMSGrad
    elif name == "CoBA-HZ":
        opt = CoBA([w], lr=alpha, cg_rule="HZ", M=1e-4, a=1 + 1e-5, lr_schedule="sqrt")
    elif name == "ACoBA-HZ":
        opt = ACoBA([w], lr=alpha, cg_rule="HZ", lr_schedule="sqrt")
    elif name == "ACoBA-HZ (no step adapt.)":
        opt = ACoBA([w], lr=alpha, cg_rule="HZ", lr_schedule="sqrt", adapt_lr=False)
    regret, avg = 0.0, []
    for t, b in enumerate(batches, 1):
        opt.zero_grad()
        loss = f(w, X[b], y[b])
        loss.backward()
        with torch.no_grad():
            regret += float(loss) - float(f(xstar, X[b], y[b]))
        opt.step()
        with torch.no_grad():
            w.clamp_(-R_BOX, R_BOX)          # Pi_{F,V^{1/2}} for a box = clipping
        avg.append(regret / t)
    return avg


if __name__ == "__main__":
    X, y, batches = problem()
    xstar = solve_xstar(X, y, batches)
    out = {"T": len(batches)}
    for alpha in (0.01, 0.1):
        for name in ("AMSGrad", "CoBA-HZ", "ACoBA-HZ", "ACoBA-HZ (no step adapt.)"):
            avg = run(name, X, y, batches, xstar, alpha)
            out[f"{name}|{alpha}"] = avg
            print(f"alpha={alpha:<5} {name:28s} R(T)/T: T=100 {avg[99]:.4f}  T=500 {avg[499]:.4f}  T={len(avg)} {avg[-1]:.4f}")
    with open(os.path.join(OUT, "regret.json"), "w") as fh:
        json.dump(out, fh)
