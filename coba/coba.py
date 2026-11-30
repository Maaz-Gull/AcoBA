"""
STEP 2 -- CoBA: Conjugate-gradient-Based Adam (Algorithm 1 of the paper)
========================================================================

Line-by-line correspondence with Algorithm 1 (Kobayashi & Iiduka, 2020):

    4:  g_t      = grad f_t(x_t)
    5:  gamma_t  = one of HS / FR / PRP / DY / HZ        (cg_params.gamma_paper)
    6:  d_t      = g_t - (M / t^a) * gamma_t * d_{t-1}   (conjugate gradient)
    7:  m_t      = beta1 * m_{t-1} + (1 - beta1) * d_t   (momentum of d, not of g!)
    8:  v_t      = beta2 * v_{t-1} + (1 - beta2) * g_t^2 (second moment of g)
    9:  vhat_t   = max(vhat_{t-1}, v_t)                  (AMSGrad max)
   10:  dhat_t   = m_t / (sqrt(vhat_t) + eps)
   11:  x_{t+1}  = Proj_F( x_t - alpha_t * dhat_t )      (F = R^N for DNNs)

The inner products in step 5 are *global*: they run over all N parameters of
the network (the paper works in R^N).  This reference implementation loops
over parameter tensors in Python, which is simple and readable but launches
many small kernels -- exactly the "implementation cost" the paper's
conclusion asks to improve.  See `acoba.py` for the fast version.

Options that are not fixed by the paper:
  * bias_correction: Algorithm 1 has none; torch.optim.Adam/AMSGrad (the
    baselines in the paper's experiments) do.  Default True for a fair
    comparison with the torch baselines; set False for the literal algorithm.
"""
from __future__ import annotations

import math

import torch
from torch.optim import Optimizer

from .cg_params import gamma_paper, RULES


class CoBA(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 cg_rule="HZ", M=1e-4, a=1 + 1e-5, lam=2.0,
                 lr_schedule="const", bias_correction=True, weight_decay=0.0, sync_free=False):
        if cg_rule.upper() not in RULES:
            raise ValueError(f"cg_rule must be one of {RULES}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.cg_rule, self.M, self.a, self.lam = cg_rule.upper(), M, a, lam
        self.lr_schedule = lr_schedule          # "const" (paper's experiments) or "sqrt" (theory: alpha/sqrt(t))
        self.bias_correction = bias_correction
        self.t = 0
        self.last_gamma = 0.0                   # logged for diagnostics
        self._coef = 0.0                        # (M/t^a)*gamma_t, the effective CG coefficient
        self.sync_free = sync_free              # True: same maths, inner products stay on the device

    @property
    def last_coef(self):
        return float(self._coef)

    def _params(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    yield group, p

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.t += 1
        t = self.t

        # ---- step 4: stochastic gradient (+ optional L2 weight decay) --------
        for group, p in self._params():
            st = self.state[p]
            if len(st) == 0:
                st["m"] = torch.zeros_like(p)
                st["v"] = torch.zeros_like(p)
                st["vhat"] = torch.zeros_like(p)
                st["d"] = torch.zeros_like(p)        # d_{t-1}
                st["g_prev"] = torch.zeros_like(p)   # g_{t-1}
            g = p.grad
            if group["weight_decay"] != 0:
                g = g.add(p, alpha=group["weight_decay"])
            st["g"] = g

        # ---- step 5: gamma_t from GLOBAL inner products ----------------------
        if t == 1:
            gamma = torch.tensor(0.0)               # d_0 = 0, gamma_1 is irrelevant
        else:
            keys = ("gg", "gy", "gd", "dy", "yy", "gprev_sq")
            if self.sync_free:   # one tensor per inner product, summed on the device (no host sync)
                parts = []
                for _, p in self._params():
                    st = self.state[p]
                    g, gp, d = st["g"].double(), st["g_prev"].double(), st["d"].double()
                    y = g - gp
                    parts.append(torch.stack([(g * g).sum(), (g * y).sum(), (g * d).sum(),
                                              (d * y).sum(), (y * y).sum(), (gp * gp).sum()]))
                acc = dict(zip(keys, torch.stack(parts).sum(0).unbind()))
            else:                # reference: literal per-tensor loop with .item()
                acc = {k: 0.0 for k in keys}
                for _, p in self._params():
                    st = self.state[p]
                    g, gp, d = st["g"], st["g_prev"], st["d"]
                    y = g - gp
                    acc["gg"] += torch.sum(g * g).item()      # .item() = CPU sync (slow on GPU)
                    acc["gy"] += torch.sum(g * y).item()
                    acc["gd"] += torch.sum(g * d).item()
                    acc["dy"] += torch.sum(d * y).item()
                    acc["yy"] += torch.sum(y * y).item()
                    acc["gprev_sq"] += torch.sum(gp * gp).item()
                acc = {k: torch.tensor(v, dtype=torch.float64) for k, v in acc.items()}
            gamma = gamma_paper(self.cg_rule, lam=self.lam, **acc)
        coef = self.M / (t ** self.a) * gamma
        if self.sync_free:
            self.last_gamma, self._coef = gamma, coef
        else:
            self.last_gamma, self._coef = float(gamma), float(coef)

        # ---- steps 6-11 -------------------------------------------------------
        for group, p in self._params():
            st = self.state[p]
            beta1, beta2 = group["betas"]
            g = st["g"]
            d = g - torch.as_tensor(coef, device=g.device).to(g.dtype) * st["d"]                       # step 6
            st["m"].mul_(beta1).add_(d, alpha=1 - beta1)             # step 7
            st["v"].mul_(beta2).addcmul_(g, g, value=1 - beta2)      # step 8
            torch.maximum(st["vhat"], st["v"], out=st["vhat"])       # step 9
            lr = group["lr"] / math.sqrt(t) if self.lr_schedule == "sqrt" else group["lr"]
            if self.bias_correction:
                m_hat = st["m"] / (1 - beta1 ** t)
                denom = (st["vhat"] / (1 - beta2 ** t)).sqrt_().add_(group["eps"])
            else:
                m_hat = st["m"]
                denom = st["vhat"].sqrt().add_(group["eps"])
            p.addcdiv_(m_hat, denom, value=-lr)                      # steps 10-11
            st["d"].copy_(d)
            st["g_prev"].copy_(g)
            del st["g"]
        return loss
