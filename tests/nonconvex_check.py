"""Numerical check of Lemma 4 and of the one-step inequality behind Theorem 2
(nonconvex convergence of ACoBA).  Problem: Cauchy-loss regression
f(x) = mean_i log(1 + (a_i^T x - b_i)^2), which is nonconvex and L-smooth with
L = 2*lambda_max(A^T A)/n and has gradients bounded by G_inf = max|a_ij|,
G_2 = max_i ||a_i||.  The CG parameter gamma_t is drawn at random in [0, Gamma]
(the theorem holds for every such choice), and the step-size multiplier follows
Algorithm 1.  All bounds are checked path by path."""
import numpy as np
from scipy.special import zeta

rng = np.random.default_rng(1)
worst = dict(lemma4=-np.inf, step=-np.inf, zid=0.0)
for run in range(100):
    n, N = 200, int(rng.integers(3, 15))
    A = rng.standard_normal((n, N)) * rng.uniform(0.3, 2)
    b = rng.standard_normal(n) * 3
    L = 2 * np.linalg.eigvalsh(A.T @ A / n).max()
    Ginf, G2 = np.abs(A).max(), np.linalg.norm(A, axis=1).max()
    f = lambda x: np.mean(np.log1p((A @ x - b) ** 2))
    grad = lambda x, idx: A[idx].T @ (2 * (A[idx] @ x - b[idx]) / (1 + (A[idx] @ x - b[idx]) ** 2)) / len(idx)
    alpha, eps = rng.uniform(0.01, 0.5), rng.uniform(1e-3, 1e-1)
    beta1, beta2 = rng.uniform(0, 0.95), rng.uniform(0.9, 0.9999)
    Gam = rng.uniform(0.1, 2); M = 0.5 / Gam * rng.uniform(0.2, 1); a = rng.uniform(0.5, 1.5)
    kap, p, rho = rng.uniform(0.1, 2), rng.uniform(0.55, 1), 0.9
    eta_min, eta_max = 0.1, 10.0
    k = beta1 / (1 - beta1)
    T = 400
    x = rng.standard_normal(N); x_prev = x.copy()
    m = np.zeros(N); v = np.zeros(N); vh = np.zeros(N); d = np.zeros(N); u = np.zeros(N)
    log_eta, h = 0.0, 0.0
    a_prev = alpha * np.ones(N) / eps                          # a_0 = alpha/(sqrt(vh_0)+eps)
    m_prev = m.copy()
    z = x.copy()
    sumDa = 0.0
    for t in range(1, T + 1):
        idx = rng.integers(0, n, size=int(rng.integers(1, 20)))
        g = grad(x, idx)
        if t > 1:
            cos = g @ u / (np.linalg.norm(g) * np.linalg.norm(u) + 1e-30)
            h = rho * h + (1 - rho) * cos
            log_eta = np.clip(log_eta + kap / t ** p * h, np.log(eta_min), np.log(eta_max))
        gam = rng.uniform(0, Gam) if rng.random() < 0.7 else Gam       # any gamma in [0, Gamma]
        e = (M / t ** a) * gam * d
        d = g + e
        m = beta1 * m + (1 - beta1) * d
        v = beta2 * v + (1 - beta2) * d * d
        vh = np.maximum(vh, v)
        at = alpha * np.exp(log_eta) / np.sqrt(t) / (np.sqrt(vh) + eps)
        u = at * m
        x_new = x - u
        # auxiliary sequence and its identity
        z_new = x_new + k * (x_new - x)
        Da = at - a_prev
        zid = np.abs(z_new - z - (-k * Da * m_prev - at * d)).max()
        worst["zid"] = max(worst["zid"], zid)
        # one-step inequality (pathwise; the expectation step is not needed for this check)
        Gx = grad(x, np.arange(n))
        lhs = f(z_new) - f(z)
        rhs = (-Gx @ (a_prev * g) + Ginf ** 2 * np.abs(Da).sum() + abs(Gx @ (at * e))
               + L * k * np.linalg.norm(a_prev * m_prev) * np.linalg.norm(at * d)
               + 2 * k * Ginf ** 2 * np.abs(Da).sum()
               + L * (k ** 2 * np.linalg.norm(Da * m_prev) ** 2 + np.linalg.norm(at * d) ** 2))
        worst["step"] = max(worst["step"], lhs - rhs)
        # bounds used in the proof
        assert np.abs(d).max() <= 2 * Ginf + 1e-9 and np.sqrt(vh).max() <= 2 * Ginf + 1e-9
        assert np.abs(e).max() <= 2 * M * Gam * Ginf / t ** a + 1e-9
        sumDa += np.abs(Da).sum()
        x_prev, x, z, a_prev, m_prev = x, x_new, z_new, at, m.copy()
    S = alpha * eta_max * (2 + kap * zeta(p + 0.5)) / eps
    worst["lemma4"] = max(worst["lemma4"], sumDa / (N * S))
print(f"z-identity max error      : {worst['zid']:.2e}")
print(f"one-step  max(LHS - RHS)   : {worst['step']:.3e}  (must be <= 0)")
print(f"Lemma 4   max sum|Da|/(N S): {worst['lemma4']:.3f}  (must be <= 1)")
assert worst["zid"] < 1e-10 and worst["step"] <= 1e-12 and worst["lemma4"] <= 1
print("PASS")
