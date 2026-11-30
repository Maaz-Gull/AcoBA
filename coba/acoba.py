"""
STEP 3 -- ACoBA: the extension proposed in the new paper
========================================================

The conclusion of the CoBA paper lists three open problems:

  (F1) "improve the implementation ... to compute conjugate gradients in a
        theoretically reasonable time"
  (F2) "design a more appropriate stochastic conjugate gradient direction and
        update parameter, e.g. one whose expected value is equivalent to a
        deterministic conjugate gradient"
  (F3) "find a suitable step size which permits the algorithm to converge
        faster"

ACoBA (Adaptive, smoothed Conjugate-gradient-Based Adam) answers each one:

  (F2) Smoothed, safeguarded CG parameter
       * gamma_t is computed from the bias-corrected EMA  gbar_t  of the
         stochastic gradients instead of the raw g_t, g_{t-1}.  Raw
         differences y_t = g_t - g_{t-1} come from two *independent*
         mini-batches and are dominated by noise (their variance is 2*sigma^2);
         the EMA shrinks the noise by a factor (1-beta_g)/(1+beta_g) while
         tracking the full gradient, so E[gamma_hat] approaches the
         deterministic gamma (Proposition 1 of the new paper; checked
         numerically in experiments/exp1_direction_fidelity.py).
       * gamma_t is clipped to [0, Gamma] (a PRP+/HZ+-style safeguard).  This
         removes the *assumption* "gamma_t bounded" from the CoBA theorem --
         it now holds by construction -- and prevents the huge spikes that
         near-zero denominators <d, y> create in the stochastic setting.
       * classical sign convention: d_t = g_t + c_t*gamma_t*d_{t-1} = -p_t.
       * the decay c_t = M/t^a may use a >= 1/2 (CoBA needs a > 1), so the
         conjugate term stays active much longer while the regret stays O(sqrt T).
       * the second moment is built from d_t (option second_moment="d"),
         which is what the regret proof actually uses.

  (F3) Hypergradient step-size multiplier
       alpha_t = alpha * eta_t (/ sqrt t),
       log eta_t = clip( log eta_{t-1} + kappa_t * h_t , [log eta_min, log eta_max] ),
       h_t = EMA of cos(g_t, u_{t-1}),  kappa_t = kappa / t^p,  p in (1/2, 1].
       cos > 0 means the previous step was too short (gradient still points
       the same way) -> increase eta; cos < 0 means overshoot -> decrease.
       Bounded multiplicative steps with summable-enough kappa_t keep the
       regret sublinear (Theorem 2 of the new paper).

  (F1) Flat, sync-free implementation
       All parameters and gradients are re-packed as *views of one contiguous
       buffer*, so one step is ~20 vectorised kernels independent of the
       number of layers, all inner products are computed in one pass and no
       `.item()` CPU-GPU synchronisation happens.  Cost per step is O(N),
       the same order as AMSGrad.

Usage notes
-----------
* Create the optimizer AFTER moving the model to its device/dtype.
* Call `optimizer.zero_grad()` (not `model.zero_grad()`), because the
  gradients live in a shared flat buffer.  If they get detached anyway, the
  step detects it and falls back to a (slower) gather.
"""
from __future__ import annotations

import math

import torch
from torch.optim import Optimizer

from .cg_params import gamma_classical, RULES


# inner products used by each rule (see cg_params.py); the others are skipped
_NEEDS = {"HS": {"gy", "dy"}, "FR": {"gg", "gprev_sq"}, "PRP": {"gy", "gprev_sq"},
          "DY": {"gg", "dy"}, "HZ": {"gy", "dy", "yy", "gd"}}


class ACoBA(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 cg_rule="HZ", M=0.5, a=0.5, gamma_max=1.0, lam=2.0,
                 beta_g=0.9, smooth_gamma=True,
                 adapt_lr=True, kappa=1.0, kappa_power=0.6, h_beta=0.9,
                 eta_bounds=(0.1, 10.0),
                 second_moment="d", lr_schedule="const",
                 bias_correction=True, weight_decay=0.0, flat=True):
        if cg_rule.upper() not in RULES:
            raise ValueError(f"cg_rule must be one of {RULES}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        if len(self.param_groups) != 1:
            raise ValueError("ACoBA supports a single parameter group")
        self.cfg = dict(cg_rule=cg_rule.upper(), M=M, a=a, gamma_max=gamma_max, lam=lam,
                        beta_g=beta_g, smooth_gamma=smooth_gamma, adapt_lr=adapt_lr,
                        kappa=kappa, kappa_power=kappa_power, h_beta=h_beta,
                        eta_bounds=eta_bounds, second_moment=second_moment,
                        lr_schedule=lr_schedule, bias_correction=bias_correction)
        self.params = [p for p in self.param_groups[0]["params"] if p.requires_grad]
        p0 = self.params[0]
        assert all(p.device == p0.device and p.dtype == p0.dtype for p in self.params), \
            "all parameters must share device and dtype"
        self.numels = [p.numel() for p in self.params]
        self.flat = flat
        N = sum(self.numels)
        dev, dt = p0.device, p0.dtype
        if flat:
            # ---- (F1) pack parameters and gradients into contiguous buffers ----
            self.flat_param = torch.cat([p.detach().reshape(-1) for p in self.params])
            self.flat_grad = torch.zeros_like(self.flat_param)
            for p, pv, gv in zip(self.params,
                                 self.flat_param.split(self.numels),
                                 self.flat_grad.split(self.numels)):
                p.data = pv.view_as(p)
                p.grad = gv.view_as(p)
            self._grad_ptrs = [p.grad.data_ptr() for p in self.params]
        z = lambda: torch.zeros(N, device=dev, dtype=dt)
        self.S = dict(m=z(), v=z(), vhat=z(), d=z(), o=z(), y=z(), u=z())
        # o = EMA of gradients (or g_{t-1} if smooth_gamma=False), y = work buffer for y_t, u = last update
        self.scal = dict(log_eta=torch.zeros((), device=dev, dtype=torch.float32),
                         h=torch.zeros((), device=dev, dtype=torch.float32))
        self.t = 0
        self.diag = {}

    # ----------------------------------------------------------------------
    def zero_grad(self, set_to_none: bool = False):
        if self.flat:
            self.flat_grad.zero_()
            for p, gv in zip(self.params, self.flat_grad.split(self.numels)):
                if p.grad is None or p.grad.data_ptr() != gv.data_ptr():
                    p.grad = gv.view_as(p)
        else:
            super().zero_grad(set_to_none=set_to_none)

    def _gather_grad(self):
        if self.flat:
            ok = all(p.grad is not None and p.grad.data_ptr() == ptr
                     for p, ptr in zip(self.params, self._grad_ptrs))
            if not ok:  # gradients were re-allocated (e.g. model.zero_grad()) -> repair
                for p, gv in zip(self.params, self.flat_grad.split(self.numels)):
                    gv.copy_(p.grad.reshape(-1) if p.grad is not None else 0.0)
                    p.grad = gv.view_as(p)
            return self.flat_grad
        return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                          for p in self.params])

    def _apply_update(self, upd, lr):
        if self.flat:
            self.flat_param.add_(upd, alpha=-lr)
        else:
            for p, u in zip(self.params, upd.split(self.numels)):
                p.add_(u.view_as(p), alpha=-lr)

    def _flat_param_vec(self):
        return self.flat_param if self.flat else torch.cat([p.detach().reshape(-1) for p in self.params])

    # ----------------------------------------------------------------------
    @torch.no_grad()
    def step(self, closure=None):
        """One ACoBA step.  Every vector operation is in place on preallocated
        buffers (no temporaries of size N except under weight decay), all
        scalars stay on the device."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        c, S, grp = self.cfg, self.S, self.param_groups[0]
        beta1, beta2 = grp["betas"]
        eps = grp["eps"]
        self.t += 1
        t = self.t
        m, v, vhat, d, o, y, u = (S[k] for k in ("m", "v", "vhat", "d", "o", "y", "u"))

        g = self._gather_grad()
        if grp["weight_decay"] != 0:
            g = g + grp["weight_decay"] * self._flat_param_vec()

        # ---- (F3) hypergradient signal cos(g_t, u_{t-1}) ----------------------
        if c["adapt_lr"] and t > 1:
            dots = torch.stack([torch.dot(g, u), torch.dot(g, g), torch.dot(u, u)])
            cos = dots[0] / (dots[1].sqrt() * dots[2].sqrt() + 1e-30)
            h = self.scal["h"]
            h.mul_(c["h_beta"]).add_((1 - c["h_beta"]) * cos.float())
            kap = c["kappa"] / t ** c["kappa_power"]
            lo, hi = math.log(c["eta_bounds"][0]), math.log(c["eta_bounds"][1])
            self.scal["log_eta"].add_(kap * h).clamp_(lo, hi)

        # ---- (F2) CG parameter from smoothed gradients ------------------------
        # o holds gbar_{t-1} (smooth) or g_{t-1} (raw).  With bias corrections
        # s1 = 1/(1-bg^{t-1}), s2 = 1/(1-bg^t):  ghat_{t-1} = s1*o_old,
        # ghat_t = s2*o_new,  o_new = bg*o_old + (1-bg)*g,  hence
        # y_t = ghat_t - ghat_{t-1} = (s2*bg - s1)*o_old + s2*(1-bg)*g.
        bg = c["beta_g"] if c["smooth_gamma"] else 0.0
        if t > 1:
            s1 = 1.0 / (1 - bg ** (t - 1)) if bg > 0 else 1.0
            s2 = 1.0 / (1 - bg ** t) if bg > 0 else 1.0
            need = _NEEDS[c["cg_rule"]]                              # only the dots this rule uses
            zero = torch.zeros((), device=g.device, dtype=g.dtype)
            if need & {"gy", "dy", "yy"}:
                torch.mul(o, s2 * bg - s1, out=y).add_(g, alpha=s2 * (1 - bg))
            gprev_sq = (s1 * s1) * torch.dot(o, o) if "gprev_sq" in need else zero
            o.mul_(bg).add_(g, alpha=1 - bg)                         # o_new
            ip = torch.stack([(s2 * s2) * torch.dot(o, o) if "gg" in need else zero,
                              s2 * torch.dot(o, y) if "gy" in need else zero,
                              s2 * torch.dot(o, d) if "gd" in need else zero,
                              torch.dot(d, y) if "dy" in need else zero,
                              torch.dot(y, y) if "yy" in need else zero,
                              gprev_sq])
            gamma = gamma_classical(c["cg_rule"], *ip.unbind(), lam=c["lam"])
            if c["gamma_max"] is not None:
                gamma = gamma.clamp(0.0, c["gamma_max"])            # safeguard
            coef = (c["M"] / t ** c["a"]) * gamma
            d.mul_(coef.to(d.dtype)).add_(g)                         # d_t = g_t + c_t*gamma_t*d_{t-1}
        else:
            o.mul_(bg).add_(g, alpha=1 - bg)
            gamma = coef = torch.zeros((), device=g.device)
            d.copy_(g)

        # ---- AMSGrad-type update on the conjugate direction ------------------
        m.mul_(beta1).add_(d, alpha=1 - beta1)
        sm = d if c["second_moment"] == "d" else g
        v.mul_(beta2).addcmul_(sm, sm, value=1 - beta2)
        torch.maximum(vhat, v, out=vhat)
        if c["bias_correction"]:
            bc1, bc2 = 1 - beta1 ** t, 1 - beta2 ** t
        else:
            bc1 = bc2 = 1.0
        torch.sqrt(vhat, out=u).mul_(1.0 / math.sqrt(bc2)).add_(eps)
        torch.div(m, u, out=u).mul_(1.0 / bc1)                       # u_t = mhat / (sqrt(vhat_hat)+eps)
        if c["adapt_lr"]:
            u.mul_(self.scal["log_eta"].exp().to(u.dtype))           # eta_t (positive: cos unchanged)
        lr = grp["lr"] / math.sqrt(t) if c["lr_schedule"] == "sqrt" else grp["lr"]
        self._apply_update(u, lr)
        self.diag = dict(gamma=gamma, coef=coef, log_eta=self.scal["log_eta"])
        return loss

    def diagnostics(self):
        """Python floats of the last gamma_t, c_t*gamma_t and eta_t (causes a sync)."""
        return {k: (math.exp(float(v)) if k == "log_eta" else float(v)) for k, v in self.diag.items()} \
            if self.diag else {}
