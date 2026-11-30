# Monte-Carlo check of Proposition 1 (fixed trajectory, independent noise, stationary EMA)
import numpy as np
rng = np.random.default_rng(0)
N, beta, sigma, R, K = 4, 0.9, 0.8, 200000, 120   # dim, EMA factor, total noise std, reps, history length
# fixed deterministic gradients along a trajectory (smooth drift)
t = np.arange(K + 1)
G = np.stack([np.cos(0.03 * t + k) for k in range(N)], 1)          # G_0..G_K, shape (K+1, N)
Y = G[1:] - G[:-1]
zeta = rng.standard_normal((R, K + 1, N)) * sigma / np.sqrt(N)      # E||zeta||^2 = sigma^2
g = G[None] + zeta
# raw (last two steps)
gt, gp = g[:, -1], g[:, -2]; yt = gt - gp
print("raw  E||g||^2 - ||G||^2      =", np.mean((gt**2).sum(1)) - (G[-1]**2).sum(), " theory", sigma**2)
print("raw  E<g,y> - <G,Y>          =", np.mean((gt*yt).sum(1)) - G[-1] @ Y[-1], " theory", sigma**2)
print("raw  E||y||^2 - ||Y||^2      =", np.mean((yt**2).sum(1)) - (Y[-1]**2).sum(), " theory", 2*sigma**2)
# EMA over the whole history (long enough to be ~stationary)
gb = np.zeros((R, N)); hist = []
for k in range(K + 1):
    gb = beta * gb + (1 - beta) * g[:, k]; hist.append(gb.copy())
gbt, gbp = hist[-1], hist[-2]; ybt = gbt - gbp
Egb, Eyb = gbt.mean(0), ybt.mean(0)
c1, c2, c3 = (1-beta)/(1+beta), (1-beta)**2/(1+beta), 2*(1-beta)**2/(1+beta)
print("ema  E||gb||^2 - ||Egb||^2   =", np.mean((gbt**2).sum(1)) - Egb @ Egb, " theory", c1*sigma**2)
print("ema  E<gb,yb> - <Egb,Eyb>    =", np.mean((gbt*ybt).sum(1)) - Egb @ Eyb, " theory", c2*sigma**2)
print("ema  E||yb||^2 - ||Eyb||^2   =", np.mean((ybt**2).sum(1)) - Eyb @ Eyb, " theory", c3*sigma**2)
w = (1 - beta) * beta ** np.arange(K)               # EMA weights of past differences
print("ema  E yb vs EMA of Y        =", np.abs(Eyb - (w[:, None] * Y[::-1][:K]).sum(0)).max())
L_delta = np.abs(Y).max() * np.sqrt(N) * 1.0         # crude bound on ||G_t - G_{t-1}||
print("drift ||Egb - G_t||          =", np.linalg.norm(Egb - G[-1]), " <= bound", np.linalg.norm(Y, axis=1).max() * beta/(1-beta))
