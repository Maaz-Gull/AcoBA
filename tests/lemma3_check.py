# Numerical stress test of Lemma 3 (non-monotone step sizes): LHS <= RHS for random admissible sequences
import numpy as np
rng = np.random.default_rng(1)
worst = 0.0
for trial in range(3000):
    T, N = rng.integers(5, 400), rng.integers(1, 6)
    D, G, alpha = rng.uniform(0.1, 3), rng.uniform(0.1, 3), rng.uniform(1e-3, 1)
    kappa, p = rng.uniform(0.01, 2), rng.uniform(0.51, 1.0)
    lo, hi = np.log(rng.uniform(0.05, 1)), np.log(rng.uniform(1, 20))
    # vhat: nondecreasing, bounded by (2G)^2
    v = np.maximum.accumulate(rng.uniform(0, (2*G)**2, (T, N)) * rng.uniform(0, 1, (T, 1)), axis=0)
    # log eta: increments bounded by kappa/t^p (adversarial +-), clipped to [lo, hi]
    le = np.zeros(T)
    for t in range(1, T):
        le[t] = np.clip(le[t-1] + kappa / (t+1)**p * rng.choice([-1, 1]) * rng.uniform(0.5, 1), lo, hi)
    eta = np.exp(le); eta_min = np.exp(lo)
    tt = np.arange(1, T + 1)
    a = alpha * eta / np.sqrt(tt)
    x = rng.uniform(-D/2, D/2, (T, N)) ; xs = rng.uniform(-D/2, D/2, N)     # |x - x*| <= D
    w = (x - xs) ** 2
    lhs = (w[0] * np.sqrt(v[0])).sum() / a[0] + (w[1:] * (np.sqrt(v[1:]) / a[1:, None] - np.sqrt(v[:-1]) / a[:-1, None])).sum()
    rhs = D**2 * np.sqrt(T) / (alpha * eta_min) * np.sqrt(v[-1]).sum() + 2*N*G*D**2*kappa/(alpha*eta_min) * (tt[1:] ** (0.5 - p)).sum()
    worst = max(worst, lhs / rhs)
print("max LHS/RHS over 3000 random cases =", worst, "(must be <= 1)")
