# Numerical check of Lemma 1, the per-step inequality of the proof, Lemma 2, Lemma 3 and Theorem 1
# on online convex problems, with Algorithm 1 run exactly as in the theory (eps = 0, alpha_t = alpha*eta_t/sqrt(t)).
import numpy as np
rng = np.random.default_rng(0)

def gamma_rule(rule, g, gp, d, lam=2.0):
    y = g - gp; p = -d
    sd = lambda a, b: a / b if abs(b) > 1e-14 else 0.0
    if rule == "HS": return sd(g @ y, p @ y)
    if rule == "FR": return sd(g @ g, gp @ gp)
    if rule == "PRP": return sd(g @ y, gp @ gp)
    if rule == "DY": return sd(g @ g, p @ y)
    return sd(g @ y, p @ y) - lam * sd(y @ y, (p @ y) ** 2) * (g @ p)

worst = {"lemma1": 0, "step": -np.inf, "lemma2": 0, "lemma3": 0, "thm": 0}
for trial in range(400):
    N, T = rng.integers(2, 8), rng.integers(20, 400)
    r = rng.uniform(0.5, 2)                       # box F = [-r, r]^N
    Dinf, D2 = 2 * r, 2 * r * np.sqrt(N)
    rule = rng.choice(["HS", "FR", "PRP", "DY", "HZ"])
    alpha, b1, b2, nu = rng.uniform(0.01, 1), rng.uniform(0.1, 0.9), 0.0, rng.uniform(0.5, 0.99)
    b2 = rng.uniform(b1 ** 2 + 0.01, 0.999)       # mu = b1/sqrt(b2) < 1
    mu = b1 / np.sqrt(b2)
    Gam = rng.uniform(0.2, 2); M = rng.uniform(0.05, 0.5 / Gam); a = rng.uniform(0.3, 1.5)
    kap, p, bg, rho = rng.uniform(0.01, 1.5), rng.uniform(0.51, 1), rng.uniform(0, 0.99), rng.uniform(0, 0.99)
    emin, emax = rng.uniform(0.1, 1), rng.uniform(1, 10)
    # online linear-plus-quadratic convex losses f_t(x) = <c_t,x> + 0.5*q*||x - z_t||^2 (gradients bounded on the box)
    C = rng.normal(0, 1, (T, N)); Z = rng.uniform(-r, r, (T, N)); q = rng.uniform(0, 1)
    f = lambda t, x: C[t] @ x + 0.5 * q * np.sum((x - Z[t]) ** 2)
    grad = lambda t, x: C[t] + q * (x - Z[t])
    Ginf = max(np.abs(C[t]).max() + q * 2 * r for t in range(T)); G2 = max(np.linalg.norm(C[t]) + q * D2 for t in range(T))
    # x*: minimiser of sum_t f_t over the box (separable quadratic) -> closed form
    if q > 0:
        xs = np.clip((q * Z.sum(0) - C.sum(0)) / (q * T), -r, r)
    else:
        xs = -r * np.sign(C.sum(0))
    x = rng.uniform(-r, r, N); m = v = vh = d = gb = np.zeros(N); le = 0.0; h = 0.0; u = np.zeros(N); gh_prev = None
    R = 0.0; sum_lhs = 0.0; xs_list = []; vh_list = []; al = []; ms = []; ds = []; b1ts = []
    for t in range(1, T + 1):
        g = grad(t - 1, x); R += f(t - 1, x) - f(t - 1, xs)
        gb = bg * gb + (1 - bg) * g; gh = gb / (1 - bg ** t)
        gam = 0.0 if t == 1 else min(max(gamma_rule(rule, gh, gh_prev, d), 0.0), Gam)
        c = M / t ** a
        d_prev, m_prev = d, m
        d = g + c * gam * d
        if t > 1:
            cs = (g @ u) / (np.linalg.norm(g) * np.linalg.norm(u) + 1e-300)
            h = rho * h + (1 - rho) * cs
            le = np.clip(le + kap / t ** p * h, np.log(emin), np.log(emax))
        b1t = b1 * nu ** (t - 1)
        m = b1t * m + (1 - b1t) * d; v = b2 * v + (1 - b2) * d ** 2; vh_prev = vh; vh = np.maximum(vh, v)
        u = np.where(vh > 0, m / np.sqrt(np.maximum(vh, 1e-300)), 0.0)
        at = alpha * np.exp(le) / np.sqrt(t)
        xn = np.clip(x - at * u, -r, r)            # weighted projection onto a box = clipping
        # per-step inequality from the appendix
        A = np.sum(np.sqrt(vh) * (x - xs) ** 2); Ap = np.sum(np.sqrt(vh) * (xn - xs) ** 2)
        mt2 = np.sum(np.where(vh > 0, m ** 2 / np.sqrt(np.maximum(vh, 1e-300)), 0))
        mp2 = np.sum(np.where(vh > 0, m_prev ** 2 / np.sqrt(np.maximum(vh, 1e-300)), 0))
        rhs_step = (A - Ap) / (2 * at) + b1t * Dinf ** 2 * np.sqrt(vh).sum() / (at * (1 - b1)) \
                   + (at * mt2 + b1 * at * mp2) / (2 * (1 - b1)) + 2 * Gam * M * G2 * D2 / t ** a
        lhs_step = g @ (x - xs)
        worst["step"] = max(worst["step"], lhs_step - rhs_step)      # must be <= 0
        worst["lemma1"] = max(worst["lemma1"], np.abs(d).max() / (2 * Ginf), np.linalg.norm(d) / (2 * G2))
        xs_list.append(x.copy()); vh_list.append(vh.copy()); al.append(at); ms.append(mt2); ds.append(d.copy()); b1ts.append(b1t)
        gh_prev = gh; x = xn
    xs_arr, vh_arr, al = np.array(xs_list), np.array(vh_list), np.array(al); ds = np.array(ds)
    # Lemma 2
    l2 = np.sum(al * np.array(ms)); r2 = alpha * emax * np.sqrt(1 + np.log(T)) / ((1 - b1) * (1 - mu) * np.sqrt(1 - b2)) * np.linalg.norm(ds, axis=0).sum()
    worst["lemma2"] = max(worst["lemma2"], l2 / r2)
    # Lemma 3
    w = (xs_arr - xs) ** 2
    l3 = (w[0] * np.sqrt(vh_arr[0])).sum() / al[0] + (w[1:] * (np.sqrt(vh_arr[1:]) / al[1:, None] - np.sqrt(vh_arr[:-1]) / al[:-1, None])).sum()
    tt = np.arange(1, T + 1)
    r3 = Dinf ** 2 * np.sqrt(T) / (alpha * emin) * np.sqrt(vh_arr[-1]).sum() + 2 * N * Ginf * Dinf ** 2 * kap / (alpha * emin) * (tt[1:] ** (0.5 - p)).sum()
    worst["lemma3"] = max(worst["lemma3"], l3 / r3)
    # Theorem 1
    rhs = Dinf ** 2 * np.sqrt(T) / (2 * alpha * emin) * np.sqrt(vh_arr[-1]).sum() \
        + N * Ginf * Dinf ** 2 * kap / (alpha * emin) * (tt[1:] ** (0.5 - p)).sum() \
        + Dinf ** 2 / (1 - b1) * np.sum(np.array(b1ts) / al * np.sqrt(vh_arr).sum(1)) \
        + (1 + b1 * np.exp(kap)) * alpha * emax * np.sqrt(1 + np.log(T)) / (2 * (1 - b1) ** 2 * (1 - mu) * np.sqrt(1 - b2)) * np.linalg.norm(ds, axis=0).sum() \
        + 2 * Gam * M * G2 * D2 * (tt ** (-a)).sum()
    worst["thm"] = max(worst["thm"], R / rhs)
print("Lemma 1: max ||d||/(2G)             =", round(worst["lemma1"], 4), "(must be <= 1)")
print("Per-step inequality: max(LHS - RHS) =", worst["step"], "(must be <= 0)")
print("Lemma 2: max LHS/RHS                =", round(worst["lemma2"], 4), "(must be <= 1)")
print("Lemma 3: max LHS/RHS                =", round(worst["lemma3"], 4), "(must be <= 1)")
print("Theorem 1: max R(T)/bound           =", round(worst["thm"], 4), "(must be <= 1)")
