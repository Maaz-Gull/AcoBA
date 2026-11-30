"""
STEP 8 -- Does the stochastic CG parameter match the deterministic one?  (Future work F2)
=========================================================================================
Monte-Carlo test on a convex problem (L2-regularised softmax regression on MNIST).

1. Generate ONE fixed trajectory x_1..x_T (AMSGrad, batch 128).
2. Along it compute the *deterministic* quantities with full gradients
   G_t = grad F(x_t):   gamma*_t  and the deterministic direction d*_t.
3. For R independent replications of the mini-batch noise compute
      raw      : gamma from g_t, g_{t-1} (independent batches)  -> CoBA
      smoothed : gamma from bias-corrected EMAs of g            -> ACoBA
      same     : y_t = g(x_t; xi_t) - g(x_{t-1}; xi_t) (same batch, 2x cost; reference)
   all with the same d*_{t-1}.
4. Report bias |E_R[gamma_hat] - gamma*|, spread, sign agreement and the
   frequency of spikes |gamma_hat| > 10.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from coba.cg_params import gamma_classical, RULES   # noqa: E402
from coba import data as D                           # noqa: E402

torch.set_num_threads(1)
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "fidelity")
os.makedirs(OUT, exist_ok=True)


def setup(n=10000, seed=0):
    xtr, ytr, _, _ = D.mnist_rows(n, 1000, seed)
    X = torch.cat([xtr.reshape(len(ytr), -1), torch.ones(len(ytr), 1)], 1).double()
    return X, ytr


def grad(w, X, y, lam=1e-3):
    W = w.view(X.shape[1], 10)
    P = torch.softmax(X @ W, 1)
    P[torch.arange(len(y)), y] -= 1
    return ((X.T @ P) / len(y) + lam * W).reshape(-1)


def ips(g, gp, d):
    y = g - gp
    return [torch.dot(g, g), torch.dot(g, y), torch.dot(g, d), torch.dot(d, y), torch.dot(y, y), torch.dot(gp, gp)]


def run(T=300, R=30, bs=128, beta_g=0.9, M=0.5, a=0.5, seed=0):
    X, y = setup()
    n, dim = len(y), X.shape[1] * 10
    rng = torch.Generator().manual_seed(seed)
    # ---- 1) fixed trajectory (AMSGrad) --------------------------------------
    w = torch.zeros(dim, dtype=torch.float64)
    m = torch.zeros_like(w); v = torch.zeros_like(w); vh = torch.zeros_like(w)
    traj = [w.clone()]
    for t in range(1, T + 1):
        idx = torch.randint(0, n, (bs,), generator=rng)
        g = grad(w, X[idx], y[idx])
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g; vh = torch.maximum(vh, v)
        w = w - 1e-3 * (m / (1 - 0.9 ** t)) / ((vh / (1 - 0.999 ** t)).sqrt() + 1e-8)
        traj.append(w.clone())
    # ---- 2) deterministic quantities ----------------------------------------
    G = [grad(x, X, y) for x in traj]
    gstar = {r: np.zeros(T + 1) for r in RULES}
    dstar = {r: [G[0].clone()] for r in RULES}
    for t in range(1, T + 1):
        for r in RULES:
            gam = float(gamma_classical(r, *ips(G[t], G[t - 1], dstar[r][t - 1])).clamp(-1e6, 1e6))
            gstar[r][t] = gam
            c = M / (t + 1) ** a
            dstar[r].append(G[t] + c * min(max(gam, 0.0), 1.0) * dstar[r][t - 1])
    # ---- 3) Monte-Carlo replications ----------------------------------------
    est = {k: {r: np.zeros((R, T + 1)) for r in RULES} for k in ("raw", "smoothed", "same")}
    for rep in range(R):
        gen = torch.Generator().manual_seed(1000 + rep)
        gbar = torch.zeros(dim, dtype=torch.float64)
        g_prev = None
        gh_prev = None
        for t in range(0, T + 1):
            idx = torch.randint(0, n, (bs,), generator=gen)
            g = grad(traj[t], X[idx], y[idx])
            gbar = beta_g * gbar + (1 - beta_g) * g
            gh = gbar / (1 - beta_g ** (t + 1))
            if t >= 1:
                g_same_prev = grad(traj[t - 1], X[idx], y[idx])
                for r in RULES:
                    dp = dstar[r][t - 1]
                    est["raw"][r][rep, t] = float(gamma_classical(r, *ips(g, g_prev, dp)))
                    est["smoothed"][r][rep, t] = float(gamma_classical(r, *ips(gh, gh_prev, dp)))
                    est["same"][r][rep, t] = float(gamma_classical(r, *ips(g, g_same_prev, dp)))
            g_prev, gh_prev = g, gh
    # ---- 4) statistics (t >= 20 to skip the EMA warm-up) ---------------------
    summary = {}
    sl = slice(20, T + 1)
    for k in est:
        summary[k] = {}
        for r in RULES:
            E = est[k][r][:, sl]; gs = gstar[r][sl]
            scale = np.median(np.abs(gs)) + 1e-12
            mean_est = np.median(E, 0)            # robust location of the estimator distribution
            summary[k][r] = dict(
                rel_bias=float(np.median(np.abs(mean_est - gs)) / scale),
                rel_spread=float(np.median(np.subtract(*np.percentile(E, [75, 25], 0))) / scale),
                sign_agree=float(np.mean(np.sign(E) == np.sign(gs)[None])),
                spike_rate=float(np.mean(np.abs(E) > 10)),
                corr=float(np.corrcoef(mean_est, gs)[0, 1]) if np.std(mean_est) > 0 else 0.0,
            )
    return summary, gstar, est


if __name__ == "__main__":
    results = {}
    for bs in (32, 128, 512):
        s, gstar, est = run(bs=bs)
        results[f"bs{bs}"] = s
        if bs == 128:  # keep traces for the figure
            np.savez(os.path.join(OUT, "traces_bs128.npz"),
                     **{f"star_{r}": gstar[r] for r in RULES},
                     **{f"{k}_{r}": est[k][r] for k in est for r in RULES})
        print(f"bs={bs}")
        for k in s:
            print("  ", k, {r: {m: round(v, 3) for m, v in s[k][r].items()} for r in ("HZ", "PRP", "FR")})
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(results, fh, indent=1)
