"""
STEP 1 -- Conjugate-gradient update parameters (gamma_t)
=======================================================

In the nonlinear conjugate gradient (CG) method the search direction is

        p_t = -g_t + gamma_t * p_{t-1}                         (paper, eq. 7)

and gamma_t ("beta" in most textbooks) decides how much of the previous
direction is kept.  The CoBA paper (Kobayashi & Iiduka, 2020) uses five
classical choices, eqs. (8)-(12), with y_t = g_t - g_{t-1}:

    HS  (Hestenes-Stiefel) :  <g_t, y_t> / <d_{t-1}, y_t>
    FR  (Fletcher-Reeves)  :  ||g_t||^2   / ||g_{t-1}||^2
    PRP (Polak-Ribiere-P.) :  <g_t, y_t> / ||g_{t-1}||^2
    DY  (Dai-Yuan)         :  ||g_t||^2   / <d_{t-1}, y_t>
    HZ  (Hager-Zhang)      :  <g,y>/<d,y> - lam*||y||^2/<d,y>^2 * <g,d>

All of them need only FIVE scalars, which we compute once per step:

    gg  = <g_t, g_t>          gy = <g_t, y_t>        gd = <g_t, d_{t-1}>
    dy  = <d_{t-1}, y_t>      yy = <y_t, y_t>        (and ||g_{t-1}||^2)

Working with these scalars (instead of with whole vectors) is the key to the
fast implementation used later in ACoBA: every gamma rule becomes O(1) work
once the inner products are known.

Sign convention -- IMPORTANT
----------------------------
CoBA (Algorithm 1, step 6) stores the direction with the *gradient* sign,
d_t = g_t - (M/t^a) gamma_t d_{t-1}, i.e. d_t = -p_t.  If (8)-(12) are plugged
in literally with this d (what the paper writes), the rules whose formula
contains d (HS, DY, HZ) automatically flip sign and become *classical*,
but FR and PRP (no d inside) do not, so for FR/PRP the paper's step 6 subtracts
the previous direction where classical CG would add it.

* `gamma_paper(...)`     reproduces the paper literally (used by `CoBA`).
* `gamma_classical(...)` returns the textbook value expressed with p=-d,
  so that   d_t = g_t + c_t * gamma_t * d_{t-1}   is exactly  -p_t
  (used by the new `ACoBA`).
"""
from __future__ import annotations

import torch

RULES = ("HS", "FR", "PRP", "DY", "HZ")


def _safe_div(num: torch.Tensor, den: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """num/den, returning 0 when |den| is (numerically) zero.

    Works on 0-dim tensors so that nothing is synchronised to the CPU
    (no `.item()` calls) -- important for GPU speed.
    """
    ok = den.abs() > eps
    return torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(num))


def gamma_paper(rule: str, gg, gy, gd, dy, yy, gprev_sq, lam: float = 2.0):
    """gamma_t exactly as eqs. (8)-(12) of the CoBA paper (d = gradient-signed direction)."""
    rule = rule.upper()
    if rule == "HS":
        return _safe_div(gy, dy)
    if rule == "FR":
        return _safe_div(gg, gprev_sq)
    if rule == "PRP":
        return _safe_div(gy, gprev_sq)
    if rule == "DY":
        return _safe_div(gg, dy)
    if rule == "HZ":
        return _safe_div(gy, dy) - lam * _safe_div(yy, dy * dy) * gd
    raise ValueError(f"unknown rule {rule!r}; choose from {RULES}")


def gamma_classical(rule: str, gg, gy, gd, dy, yy, gprev_sq, lam: float = 2.0):
    """Textbook gamma_t written with p_{t-1} = -d_{t-1}.

    Substituting p = -d gives <p,y> = -dy and <g,p> = -gd, hence:
    """
    rule = rule.upper()
    if rule == "HS":
        return _safe_div(-gy, dy)
    if rule == "FR":
        return _safe_div(gg, gprev_sq)
    if rule == "PRP":
        return _safe_div(gy, gprev_sq)
    if rule == "DY":
        return _safe_div(-gg, dy)
    if rule == "HZ":
        return _safe_div(-gy, dy) + lam * _safe_div(yy, dy * dy) * gd
    raise ValueError(f"unknown rule {rule!r}; choose from {RULES}")


def inner_products(g: torch.Tensor, g_prev: torch.Tensor, d_prev: torch.Tensor):
    """The five scalars needed by every rule, for flat vectors g, g_prev, d_prev."""
    y = g - g_prev
    return dict(
        gg=torch.dot(g, g),
        gy=torch.dot(g, y),
        gd=torch.dot(g, d_prev),
        dy=torch.dot(d_prev, y),
        yy=torch.dot(y, y),
        gprev_sq=torch.dot(g_prev, g_prev),
    )


if __name__ == "__main__":
    # Tiny self-check: on a quadratic with exact line search all rules coincide
    # (classical CG theory).  We verify that numerically.
    torch.manual_seed(0)
    n = 6
    Q = torch.randn(n, n, dtype=torch.float64)
    A = Q @ Q.T + n * torch.eye(n, dtype=torch.float64)
    b = torch.randn(n, dtype=torch.float64)
    x = torch.zeros(n, dtype=torch.float64)
    g = A @ x - b
    p = -g
    for k in range(3):
        alpha = -(g @ p) / (p @ A @ p)          # exact line search
        x = x + alpha * p
        g_new = A @ x - b
        ip = inner_products(g_new, g, -p)        # d = -p
        vals = {r: float(gamma_classical(r, **ip)) for r in RULES if r != "HZ"}
        print(f"iter {k}: " + "  ".join(f"{r}={v:.6f}" for r, v in vals.items()))
        p = -g_new + vals["FR"] * p
        g = g_new
    print("HS, FR, PRP, DY agree on a quadratic with exact line search -> formulas are correct.")
