"""Builds tutorial/CoBA_step_by_step.ipynb (run: python tutorial/build_notebook.py)."""
import os
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# CoBA and ACoBA, step by step

This notebook walks through

1. **The original paper**: *Conjugate-gradient-based Adam for stochastic optimization and its application to deep learning* (Kobayashi & Iiduka, 2020), implemented line by line.
2. **The extension (ACoBA)**, which addresses the three future-work items in the paper's conclusion.

Every cell runs on a CPU in a few seconds to a minute. The full experiments are in `experiments/` (see `README.md`).

### The paper in one paragraph
Adam/AMSGrad keep an exponential moving average (EMA) $m_t$ of the stochastic gradients $g_t$ and divide by the square root of an EMA of $g_t^2$. **CoBA** builds $m_t$ from a *conjugate-gradient direction* instead:

$$d_t = g_t - \frac{M}{t^a}\,\gamma_t\, d_{t-1},$$

where $\gamma_t$ is one of the classical nonlinear-CG parameters (HS, FR, PRP, DY, HZ). The authors prove a regret bound like AMSGrad's (Theorem 3.1) and report faster training of an LSTM (IMDb) and ResNet-34 (CIFAR-10).
""")

code(r"""
import sys, os, time
sys.path.insert(0, os.path.abspath('..'))          # make the `coba` package importable
import numpy as np, torch, matplotlib.pyplot as plt
torch.set_num_threads(2)
from coba import CoBA, ACoBA, gamma_paper, gamma_classical, inner_products, RULES
print('torch', torch.__version__)
""")

md(r"""
## Step 1. The conjugate-gradient parameters $\gamma_t$  (`coba/cg_params.py`)

With $y_t = g_t - g_{t-1}$ the paper uses (eqs. 8–12)

| rule | formula |
|---|---|
| HS | $\langle g_t,y_t\rangle / \langle d_{t-1},y_t\rangle$ |
| FR | $\lVert g_t\rVert^2/\lVert g_{t-1}\rVert^2$ |
| PRP | $\langle g_t,y_t\rangle / \lVert g_{t-1}\rVert^2$ |
| DY | $\lVert g_t\rVert^2 / \langle d_{t-1},y_t\rangle$ |
| HZ | $\frac{\langle g_t,y_t\rangle}{\langle d_{t-1},y_t\rangle} - \lambda\frac{\lVert y_t\rVert^2}{\langle d_{t-1},y_t\rangle^2}\langle g_t,d_{t-1}\rangle$ |

**Implementation idea:** every rule only needs six scalars ($\lVert g\rVert^2,\langle g,y\rangle,\langle g,d\rangle,\langle d,y\rangle,\lVert y\rVert^2,\lVert g_{t-1}\rVert^2$). We compute these once and then each rule is O(1).

**Sanity check:** on a quadratic with exact line search, classical CG theory says HS = FR = PRP = DY. Let's verify the code.
""")

code(r"""
torch.manual_seed(0)
n = 6
Q = torch.randn(n, n, dtype=torch.float64); A = Q @ Q.T + n * torch.eye(n, dtype=torch.float64)
b = torch.randn(n, dtype=torch.float64)
x = torch.zeros(n, dtype=torch.float64); g = A @ x - b; p = -g
for k in range(3):
    alpha = -(g @ p) / (p @ A @ p)              # exact line search on the quadratic
    x = x + alpha * p
    g_new = A @ x - b
    ip = inner_products(g_new, g, -p)           # the code stores d = -p (gradient sign)
    vals = {r: round(float(gamma_classical(r, **ip)), 6) for r in ['HS', 'FR', 'PRP', 'DY']}
    print('iteration', k, vals)
    p = -g_new + vals['FR'] * p; g = g_new
""")

md(r"""
### A subtle sign issue
CoBA stores $d_t = -p_t$ (gradient sign). If the formulas above are used with $d$ in place of $p$ (as the paper writes them), HS, DY and HZ change sign automatically, so they match classical CG, but FR and PRP do not. The function `gamma_paper` reproduces the paper literally and `gamma_classical` gives the textbook value. ACoBA uses the classical one.
""")

code(r"""
g, gp, d = torch.randn(10).double(), torch.randn(10).double(), torch.randn(10).double()
ip = inner_products(g, gp, d)
for r in RULES:
    print(f"{r:4s} paper={float(gamma_paper(r, **ip)):+.4f}   classical={float(gamma_classical(r, **ip)):+.4f}")
""")

md(r"""
## Step 2. CoBA = Algorithm 1 of the paper  (`coba/coba.py`)

| line | Algorithm 1 | code |
|---|---|---|
| 4 | $g_t=\nabla f_t(x_t)$ | `p.grad` |
| 5 | $\gamma_t$ | `gamma_paper(rule, **global_inner_products)` |
| 6 | $d_t=g_t-\frac{M}{t^a}\gamma_t d_{t-1}$ | `d = g - coef * st["d"]` |
| 7 | $m_t=\beta_1 m_{t-1}+(1-\beta_1)d_t$ | `m.mul_(b1).add_(d, alpha=1-b1)` |
| 8 | $v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2$ | `v.mul_(b2).addcmul_(g, g, value=1-b2)` |
| 9 | $\hat v_t=\max(\hat v_{t-1},v_t)$ | `torch.maximum` |
| 10–11 | $x_{t+1}=x_t-\alpha_t m_t/(\sqrt{\hat v_t}+\epsilon)$ | `p.addcdiv_` |

Test 1: with $M=0$ the CG term disappears, so CoBA must reproduce PyTorch's AMSGrad **exactly**.
""")

code(r"""
def train_small(make_opt, steps=50):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(5, 16), torch.nn.Tanh(), torch.nn.Linear(16, 3)).double()
    opt = make_opt(net.parameters())
    torch.manual_seed(1); X, Y = torch.randn(256, 5).double(), torch.randint(0, 3, (256,))
    for _ in range(steps):
        i = torch.randint(0, 256, (32,))
        opt.zero_grad(); torch.nn.functional.cross_entropy(net(X[i]), Y[i]).backward(); opt.step()
    return torch.cat([q.detach().flatten() for q in net.parameters()])

a = train_small(lambda p: torch.optim.Adam(p, lr=1e-2, amsgrad=True))
b = train_small(lambda p: CoBA(p, lr=1e-2, M=0.0))
print('max |AMSGrad - CoBA(M=0)| =', float((a - b).abs().max()))
""")

md(r"""
## Step 3. Train an LSTM with the paper's optimizers

The paper's text task is IMDb (not downloadable in this sandbox; `coba/data.py::imdb()` loads it if you have the `aclImdb` folder). Here we use the classic **row-sequential MNIST** task: an LSTM reads a 28×28 image one row per time step. Same model family (LSTM + affine layer), same learning rate $10^{-2}$ and CoBA settings $M=10^{-4}$, $a=1+10^{-5}$, $\lambda=2$ as the paper.
""")

code(r"""
from coba import data as D, make_optimizer
from coba.models import LSTMClassifier
xtr, ytr, xte, yte = D.mnist_rows(n_train=5000, n_test=2000)

def run(name, epochs=3, lr=1e-2, **kw):
    torch.manual_seed(0)
    model = LSTMClassifier(28, 64, 10)
    opt = make_optimizer(name, model.parameters(), lr, **kw)
    losses, coefs = [], []
    for ep in range(epochs):
        perm = torch.randperm(len(ytr))
        for i in range(0, len(ytr), 128):
            idx = perm[i:i+128]
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(xtr[idx]), ytr[idx])
            loss.backward(); opt.step()
            losses.append(loss.item())
            if isinstance(opt, CoBA): coefs.append(abs(opt.last_coef))
            if isinstance(opt, ACoBA): coefs.append(abs(opt.diagnostics()['coef']))
    with torch.no_grad():
        acc = (model(xte).argmax(1) == yte).float().mean().item()
    return np.array(losses), np.array(coefs), acc

res = {}
for name, kw in [('AMSGrad', {}), ('CoBA-HZ', dict(M=1e-4, a=1+1e-5)), ('ACoBA-HZ', {})]:
    t0 = time.time(); res[name] = run(name, **kw)
    print(f"{name:9s} final loss {res[name][0][-40:].mean():.4f}  test acc {res[name][2]:.4f}  ({time.time()-t0:.0f}s)")
""")

code(r"""
smooth = lambda x, k=20: np.convolve(x, np.ones(k)/k, mode='valid')
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for name, c in [('AMSGrad', '#2a78d6'), ('CoBA-HZ', '#eb6834'), ('ACoBA-HZ', '#1baf7a')]:
    ax[0].plot(smooth(res[name][0]), color=c, label=name)
    if len(res[name][1]): ax[1].plot(smooth(res[name][1]), color=c, label=name)
ax[0].set_yscale('log'); ax[0].set_xlabel('iteration'); ax[0].set_ylabel('training loss'); ax[0].legend()
ax[1].set_yscale('log'); ax[1].set_xlabel('iteration'); ax[1].set_ylabel(r'$|c_t\gamma_t|$ (effective CG coefficient)'); ax[1].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
**Observation (important for the new paper):** with the published hyper-parameters, CoBA's effective conjugate coefficient $\frac{M}{t^a}|\gamma_t|$ is around $10^{-6}$, so $d_t\approx g_t$ and **CoBA behaves almost exactly like AMSGrad**. ACoBA keeps the coefficient at a meaningful size ($\approx 0.5/\sqrt t$, clipped).

## Step 4. Why the stochastic $\gamma_t$ is biased (future work F2)

Write $g_t = G_t+\zeta_t$ (full gradient + noise, variance $\sigma^2$). With two **independent** mini-batches,

$$\mathbb E\langle g_t, g_t-g_{t-1}\rangle = \langle G_t, G_t-G_{t-1}\rangle + \sigma^2 .$$

So the PRP/HS/HZ numerators carry an extra $\sigma^2$. Late in training, $\sigma^2$ is comparable to $\lVert G\rVert^2$, which drags $\gamma^{PRP}$ towards 1. Replacing $g$ by its EMA $\bar g$ (factor $\beta_g$) shrinks that bias to $\frac{(1-\beta_g)^2}{1+\beta_g}\sigma^2$ (190× smaller for $\beta_g=0.9$), at no extra gradient cost. A tiny simulation:
""")

code(r"""
rng = np.random.default_rng(0)
# A slowly drifting full gradient: G_k = G_end - (K-k)*Y, so every deterministic difference equals Y
G_end, Y, K = np.array([1.0, 0.5]), np.array([-0.01, 0.01]), 80
Gs = [G_end - (K - k) * Y for k in range(K + 1)]
prp_star = Gs[-1] @ Y / (Gs[-2] @ Gs[-2])
sigma, beta, R = 0.7, 0.9, 5000                     # noise std per gradient (total), EMA factor, repetitions
noise = lambda: sigma * rng.standard_normal(2) / np.sqrt(2)
raw, sm = [], []
for _ in range(R):
    g, gp = Gs[-1] + noise(), Gs[-2] + noise()      # raw: two independent mini-batches
    raw.append(g @ (g - gp) / (gp @ gp))
    gb, gbs = np.zeros(2), []                       # smoothed: EMA along the whole history
    for k, G in enumerate(Gs, 1):
        gb = beta * gb + (1 - beta) * (G + noise()); gbs.append(gb / (1 - beta ** k))
    gh, ghp = gbs[-1], gbs[-2]
    sm.append(gh @ (gh - ghp) / (ghp @ ghp))
print('deterministic PRP      : %+.4f' % prp_star)
print('raw estimator   median : %+.4f   IQR %.4f' % (np.median(raw), np.subtract(*np.percentile(raw, [75, 25]))))
print('smoothed (ACoBA) median: %+.4f   IQR %.4f' % (np.median(sm), np.subtract(*np.percentile(sm, [75, 25]))))
""")

md(r"""
The raw estimator is centred far from the deterministic value; the smoothed one is close to it with a much smaller spread. (The smoothed one targets an EMA of past differences, so it lags. That is the trade-off $\beta_g$ controls.) `experiments/exp1_direction_fidelity.py` repeats this test on a real softmax-regression trajectory with all five rules.

## Step 5. ACoBA (`coba/acoba.py`)

| future-work item | ACoBA component |
|---|---|
| F2: better stochastic CG direction/parameter | $\gamma_t$ from bias-corrected EMA of gradients; clipped to $[0,\Gamma]$; classical sign; $c_t=M/t^{a}$ with $a\ge 1/2$ |
| F3: better step size | $\alpha_t=\alpha\,\eta_t$, $\log\eta_t \mathrel{+}= \frac{\kappa}{t^p}\,\mathrm{EMA}(\cos(g_t,u_{t-1}))$, clipped to $[\eta_{\min},\eta_{\max}]$ |
| F1: reasonable computation time | all params/grads are views into ONE flat buffer → ~20 vector kernels per step, no `.item()` syncs |

The regret bound (Theorem 2 in the paper) needs only $\gamma_t\in[0,\Gamma]$ (guaranteed by the clip), $M\Gamma\le 1/2$, and bounded log-increments of $\eta_t$.

Test: ACoBA with the CG term and step adaptation switched off, and $v$ built from $g$, must equal AMSGrad. With everything on, the flat and non-flat code paths must agree.
""")

code(r"""
a = train_small(lambda p: torch.optim.Adam(p, lr=1e-2, amsgrad=True))
b = train_small(lambda p: ACoBA(p, lr=1e-2, M=0.0, adapt_lr=False, second_moment='g'))
print('max |AMSGrad - ACoBA(reduced)| =', float((a - b).abs().max()))
c1 = train_small(lambda p: ACoBA(p, lr=1e-2, flat=True)); c2 = train_small(lambda p: ACoBA(p, lr=1e-2, flat=False))
print('max |flat - nonflat|           =', float((c1 - c2).abs().max()))
""")

md(r"""
## Step 6. Cost of one optimizer step (future work F1)
""")

code(r"""
from coba.models import resnet
def step_time(make_opt, model_fn=lambda: resnet(20), steps=20):
    m = model_fn(); ps = list(m.parameters()); opt = make_opt(ps)
    for p in ps: p.grad = torch.randn_like(p)
    for i in range(steps + 3):
        if i == 3: t0 = time.perf_counter()
        opt.step()
    return (time.perf_counter() - t0) / steps * 1e3
for name, f in [('AMSGrad (torch)', lambda p: torch.optim.Adam(p, 1e-3, amsgrad=True)),
                ('CoBA reference', lambda p: CoBA(p, 1e-3)),
                ('ACoBA flat', lambda p: ACoBA(p, 1e-3))]:
    print(f"{name:16s} {step_time(f):6.2f} ms/step  (ResNet-20, 0.27M params, 65 tensors)")
""")

md(r"""
## Step 7. Full experiments

```bash
python tests/test_optimizers.py                       # unit tests
python experiments/exp0_convex_regret.py              # Theorem check: R(T)/T -> 0
python experiments/exp1_direction_fidelity.py         # F2: gamma fidelity
bash   experiments/run_main.sh                        # LSTM + ResNet grids (CPU-scaled)
python experiments/exp4_timing.py                     # F1: step cost
python experiments/make_figures.py                    # figures/tables for the paper
```

**Paper-scale on a GPU** (as in Kobayashi & Iiduka):
```bash
python experiments/train.py --task imdb --imdb_path /path/to/aclImdb --opt ACoBA-HZ --lr 1e-2 --epochs 100
python experiments/train.py --task cifar --arch resnet34 --opt ACoBA-HZ --lr 1e-3 --epochs 200
```
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(os.path.dirname(__file__), "..", "CoBA_step_by_step.ipynb"))
print("written")
