"""
STEP 11 -- Figures and LaTeX tables for the paper from results/*.json
"""
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
TAB = os.path.join(ROOT, "paper", "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

# validated categorical palette (fixed order) + line styles as secondary encoding
STY = {
    "AMSGrad":  ("#2a78d6", "-"),
    "CoBA-HZ":  ("#eb6834", "--"),
    "ACoBA-HZ": ("#1baf7a", "-"),
    "Adam":     ("#eda100", ":"),
    "RMSProp":  ("#e87ba4", "-."),
    "AdaGrad":  ("#008300", (0, (1, 3))),
    "ACoBA-PRP": ("#6250d6", "-"),
    "CoBA-PRP": ("#e34948", ":"),
}
OPTS = ["AdaGrad", "RMSProp", "Adam", "AMSGrad", "CoBA-HZ", "CoBA-HS", "CoBA-FR", "CoBA-PRP", "CoBA-DY",
        "ACoBA-HZ", "ACoBA-HS", "ACoBA-FR", "ACoBA-PRP", "ACoBA-DY"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#8a8984", "legend.frameon": False, "lines.linewidth": 1.6,
                     "savefig.bbox": "tight", "font.family": "serif"})


def load(task, tag=""):
    runs = defaultdict(list)
    for f in glob.glob(os.path.join(RES, task, "*.json")):
        b = os.path.basename(f)[:-5]
        name, seed = b.rsplit("_s", 1)
        runs[name].append(json.load(open(f))["history"])
    return runs


def stack(hists, key):
    L = min(len(h) for h in hists)
    return np.array([[r[key] for r in h[:L]] for h in hists])


def curves(task, fname, title, opts_plot):
    runs = load(task)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.9))
    for o in opts_plot:
        if o not in runs:
            continue
        c, ls = STY[o]
        ep = np.arange(1, stack(runs[o], "train_loss").shape[1] + 1)
        for k, (key, a) in enumerate([("train_loss", ax[0]), ("train_acc", ax[1]), ("test_acc", ax[2])]):
            Y = stack(runs[o], key)
            m = Y.mean(0)
            a.plot(ep, m, color=c, ls=ls, label=o if k == 0 else None)
            if len(Y) > 1:
                a.fill_between(ep, Y.min(0), Y.max(0), color=c, alpha=0.12, lw=0)
    ax[0].set_yscale("log"); ax[0].set_ylabel("training loss"); ax[1].set_ylabel("training accuracy")
    ax[2].set_ylabel("test accuracy")
    for a in ax:
        a.set_xlabel("epoch")
    lo = min(np.percentile(stack(runs[o], "train_acc")[:, min(2, stack(runs[o], "train_acc").shape[1] - 1):].mean(0), 5) for o in opts_plot if o in runs)
    ax[1].set_ylim(max(lo, 0.0), 1.001)
    lo = min(np.percentile(stack(runs[o], "test_acc")[:, min(2, stack(runs[o], "train_acc").shape[1] - 1):].mean(0), 5) for o in opts_plot if o in runs)
    ax[2].set_ylim(lo, None)
    fig.legend(loc="upper center", ncol=len(opts_plot), bbox_to_anchor=(0.5, 1.07))
    fig.suptitle(title, y=1.13, fontsize=10)
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def table(task, fname, caption, label, thr):
    runs = load(task)
    rows = []
    for o in OPTS:
        if o not in runs:
            continue
        L = stack(runs[o], "train_loss"); A = stack(runs[o], "test_acc"); T = stack(runs[o], "time")
        reach = [int(np.argmax(l <= thr)) + 1 if (l <= thr).any() else None for l in L]
        reach_s = "--" if any(r is None for r in reach) else f"{np.mean(reach):.1f}"
        Lf = L[:, -3:].mean(1)                       # mean of the last 3 epochs (robust to batch noise)
        rows.append((o, Lf.mean(), Lf.std(), A.max(1).mean() * 100, A.max(1).std() * 100,
                     reach_s, T[:, -1].mean() / L.shape[1], len(L)))
    best_loss = min(r[1] for r in rows); best_acc = max(r[3] for r in rows)
    with open(os.path.join(TAB, fname), "w") as fh:
        fh.write("\\begin{table}[!htbp]\\centering\\small\n\\caption{" + caption + "}\\label{" + label + "}\n")
        fh.write("\\begin{tabular}{lcccc}\\toprule\n")
        fh.write(f"Optimizer & train loss (last 3 ep.) & best test acc. (\\%) & epochs to loss $\\le {thr}$ & s/epoch\\\\\\midrule\n")
        for i, (o, lm, ls_, am, as_, rs, tpe, n) in enumerate(rows):
            if o in ("AMSGrad", "CoBA-DY") and i < len(rows) - 1:
                pass
            lstr = f"{lm:.2e} $\\pm$ {ls_:.1e}"
            astr = f"{am:.2f} $\\pm$ {as_:.2f}"
            if lm == best_loss:
                lstr = "\\textbf{" + lstr + "}"
            if am == best_acc:
                astr = "\\textbf{" + astr + "}"
            fh.write(f"{o} & {lstr} & {astr} & {rs} & {tpe:.1f}\\\\\n")
            if o in ("AMSGrad", "CoBA-DY"):
                fh.write("\\midrule\n")
        fh.write("\\bottomrule\\end{tabular}\n\\end{table}\n")
    return rows


def ablation():
    runs = load("mnist_lstm")
    names = [("ACoBA-HZ", "ACoBA-HZ (full)"), ("ACoBA-HZ_nosmooth", "-- smoothing of $\\gamma_t$ (raw $g_t$)"),
             ("ACoBA-HZ_noclip", "-- clipping of $\\gamma_t$"), ("ACoBA-HZ_noadapt", "-- step-size adaptation ($\\eta_t\\equiv1$)"),
             ("ACoBA-HZ_vg", "$v_t$ from $g_t$ instead of $d_t$"), ("AMSGrad", "AMSGrad (reference)")]
    rows = []
    with open(os.path.join(TAB, "ablation.tex"), "w") as fh:
        fh.write("\\begin{table}[!htbp]\\centering\\small\n\\caption{Ablation of ACoBA-HZ on the LSTM task (mean $\\pm$ std over 3 seeds, 20 epochs).}\\label{tab:ablation}\n")
        fh.write("\\begin{tabular}{lcc}\\toprule\nVariant & train loss (last 3 ep.) & best test acc. (\\%)\\\\\\midrule\n")
        for k, lab in names:
            if k not in runs:
                continue
            L = stack(runs[k], "train_loss"); A = stack(runs[k], "test_acc")
            Lf = L[:, -3:].mean(1)
            rows.append((k, Lf.mean(), A.max(1).mean()))
            fh.write(f"{lab} & {Lf.mean():.2e} $\\pm$ {Lf.std():.1e} & {A.max(1).mean()*100:.2f} $\\pm$ {A.max(1).std()*100:.2f}\\\\\n")
        fh.write("\\bottomrule\\end{tabular}\n\\end{table}\n")
    return rows


def schedule_table():
    rows = [("AMSGrad", "AMSGrad (constant $\\alpha$)"), ("AMSGrad-cos", "AMSGrad + cosine annealing"),
            ("ACoBA-HZ_noadapt", "ACoBA-HZ, $\\eta_t\\equiv1$ (constant $\\alpha$)"),
            ("ACoBA-HZ-cos_noadapt", "ACoBA-HZ, $\\eta_t\\equiv1$ + cosine annealing"),
            ("ACoBA-HZ", "ACoBA-HZ (hypergradient $\\eta_t$, constant $\\alpha$)")]
    R = {t: load(t) for t in ("mnist_lstm", "cifar")}
    out = []
    with open(os.path.join(TAB, "schedule.tex"), "w") as fh:
        fh.write("\\begin{table}[!htbp]\\centering\\small\n\\caption{Step-size schedules: train loss (mean of last 3 epochs) and best test accuracy, mean over seeds. "
                 "Cosine annealing needs the total number of steps in advance; the hypergradient multiplier does not.}\\label{tab:schedule}\n")
        fh.write("\\begin{tabular}{lcccc}\\toprule\n& \\multicolumn{2}{c}{LSTM} & \\multicolumn{2}{c}{ResNet-8}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
                 "Method & loss & acc.\\ (\\%) & loss & acc.\\ (\\%)\\\\\\midrule\n")
        for k, lab in rows:
            cells = []
            for t in ("mnist_lstm", "cifar"):
                if k in R[t]:
                    L = stack(R[t][k], "train_loss")[:, -3:].mean(1); A = stack(R[t][k], "test_acc").max(1) * 100
                    cells += [f"{L.mean():.2e}", f"{A.mean():.2f}"]
                    out.append((t, k, L.mean(), A.mean()))
                else:
                    cells += ["--", "--"]
            fh.write(lab + " & " + " & ".join(cells) + "\\\\\n")
        fh.write("\\bottomrule\\end{tabular}\n\\end{table}\n")
    return out


def coef_figure():
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.7))
    for a, task, ttl in ((ax[0], "mnist_lstm", "LSTM"), (ax[1], "cifar", "ResNet-8")):
        runs = load(task)
        for o in ("CoBA-HZ", "CoBA-PRP", "ACoBA-HZ", "ACoBA-PRP"):
            if o not in runs:
                continue
            c, ls = STY[o]
            Y = stack(runs[o], "coef_median")
            Y = np.where(Y > 0, Y, np.nan)                 # median exactly 0 = clipped -> gap, not a drop
            a.plot(np.arange(1, Y.shape[1] + 1), np.nanmean(Y, 0), color=c, ls=ls, label=o)
        a.set_yscale("log"); a.set_xlabel("epoch"); a.set_title(ttl, fontsize=9)
    ax[0].set_ylabel(r"median $|c_t\gamma_t|$ per epoch")
    ax[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(os.path.join(FIG, "coef.pdf")); plt.close(fig)


def eta_figure():
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for task, c, lab in (("mnist_lstm", "#2a78d6", "LSTM (α=1e-2)"), ("cifar", "#eb6834", "ResNet-8 (α=1e-3)")):
        runs = load(task)
        if "ACoBA-HZ" not in runs:
            continue
        Y = stack(runs["ACoBA-HZ"], "eta")
        ax.plot(np.arange(1, Y.shape[1] + 1), Y.mean(0), color=c, label=lab)
    ax.set_xlabel("epoch"); ax.set_ylabel(r"step multiplier $\eta_t$"); ax.legend()
    fig.savefig(os.path.join(FIG, "eta.pdf")); plt.close(fig)


def fidelity():
    p = os.path.join(RES, "fidelity")
    S = json.load(open(os.path.join(p, "summary.json")))
    with open(os.path.join(TAB, "fidelity.tex"), "w") as fh:
        fh.write("\\begin{table}[!htbp]\\centering\\small\n\\caption{Fidelity of stochastic CG parameters to the deterministic $\\gamma_t^\\star$ "
                 "along a fixed trajectory (softmax regression, batch 128, 30 noise replications, $t\\ge 20$). "
                 "Bias and spread are normalized by $\\mathrm{median}_t|\\gamma^\\star_t|$; \\emph{sign} is the fraction of estimates with the sign of $\\gamma^\\star_t$; "
                 "\\emph{corr} is the correlation over $t$ between the median estimate and $\\gamma^\\star_t$. "
                 "``Same batch'' needs a second gradient per step and is shown only as a reference.}\\label{tab:fidelity}\n")
        fh.write("\\begin{tabular}{llcccc}\\toprule\nRule & Estimator & rel.\\ bias $\\downarrow$ & rel.\\ spread $\\downarrow$ & sign $\\uparrow$ & corr $\\uparrow$\\\\\\midrule\n")
        names = {"raw": "raw (CoBA)", "smoothed": "smoothed (ACoBA)", "same": "same batch ($2\\times$ cost)"}
        for r in ("HS", "FR", "PRP", "DY", "HZ"):
            for k in ("raw", "smoothed", "same"):
                s = S["bs128"][k][r]
                fh.write(f"{r if k == 'raw' else ''} & {names[k]} & {s['rel_bias']:.2f} & {s['rel_spread']:.2f} & {s['sign_agree']:.2f} & {s['corr']:.2f}\\\\\n")
            if r != "HZ":
                fh.write("\\addlinespace\n")
        fh.write("\\bottomrule\\end{tabular}\n\\end{table}\n")
    # batch-size dependence for PRP
    with open(os.path.join(TAB, "fidelity_bs.tex"), "w") as fh:
        fh.write("\\begin{tabular}{lccc}\\toprule\nPRP rel.\\ bias / spread & $b=32$ & $b=128$ & $b=512$\\\\\\midrule\n")
        for k, n in (("raw", "raw"), ("smoothed", "smoothed"), ("same", "same batch")):
            fh.write(n + " & " + " & ".join(f"{S[f'bs{b}'][k]['PRP']['rel_bias']:.2f} / {S[f'bs{b}'][k]['PRP']['rel_spread']:.2f}" for b in (32, 128, 512)) + "\\\\\n")
        fh.write("\\bottomrule\\end{tabular}\n")
    z = np.load(os.path.join(p, "traces_bs128.npz"))
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.7))
    for a, r in zip(ax, ("PRP", "FR")):
        t = np.arange(len(z[f"star_{r}"]))[20:]
        a.plot(t, z[f"star_{r}"][20:], color="#0b0b0b", lw=1.2, label=r"deterministic $\gamma^\star_t$")
        for k, c, lab in (("raw", "#eb6834", "raw (CoBA)"), ("smoothed", "#1baf7a", "smoothed (ACoBA)")):
            E = z[f"{k}_{r}"][:, 20:]
            a.plot(t, np.median(E, 0), color=c, lw=1.2, label=lab)
            a.fill_between(t, *np.percentile(E, [25, 75], 0), color=c, alpha=0.18, lw=0)
        a.set_title(r, fontsize=9); a.set_xlabel("iteration $t$")
    ax[0].set_ylabel(r"$\gamma_t$ (median, IQR over 30 reps.)")
    ax[0].set_ylim(-0.6, 1.6)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.savefig(os.path.join(FIG, "fidelity.pdf")); plt.close(fig)


def regret():
    R = json.load(open(os.path.join(RES, "convex", "regret.json")))
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.7), sharey=True)
    for a, al in zip(ax, ("0.01", "0.1")):
        for name, c, ls in (("AMSGrad", "#2a78d6", "-"), ("CoBA-HZ", "#eb6834", "--"),
                            ("ACoBA-HZ", "#1baf7a", "-"), ("ACoBA-HZ (no step adapt.)", "#6250d6", ":")):
            y = R[f"{name}|{al}"]
            a.plot(np.arange(1, len(y) + 1), y, color=c, ls=ls, label=name)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("$T$"); a.set_title(rf"$\alpha={al}$", fontsize=9)
    ax[0].set_ylabel("average regret $R(T)/T$")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.1))
    fig.savefig(os.path.join(FIG, "regret.pdf")); plt.close(fig)
    return {k: v[-1] for k, v in R.items() if k != "T"}


def timing():
    f = os.path.join(RES, "timing", "timing_cpu.json")
    if not os.path.exists(f):
        return None
    T = json.load(open(f))
    opts = ["AMSGrad (torch)", "CoBA (reference loop)", "ACoBA (cat/split)", "ACoBA (flat views)"]
    with open(os.path.join(TAB, "timing.tex"), "w") as fh:
        fh.write("\\begin{table}[!htbp]\\centering\\small\n\\caption{Wall-clock time of one optimizer step in ms (CPU, 2 threads, PyTorch 2.15, best of 5 runs of 40 steps; gradient computation excluded; HZ rule). "
                 "Ratios are relative to AMSGrad.}\\label{tab:timing}\n\\begin{tabular}{lrrcccc}\\toprule\n")
        fh.write("Model & tensors & params & AMSGrad & CoBA (ref.) & ACoBA (cat) & ACoBA (flat)\\\\\\midrule\n")
        for m, r in T.items():
            base = r[opts[0]]
            cells = [f"{r[opts[0]]:.2f}"] + [f"{r[o]:.2f} ({r[o]/base:.1f}$\\times$)" for o in opts[1:]]
            fh.write(f"{m.split(' (')[0]} & {r['n_tensors']} & {r['n_params']/1e6:.2f}M & " + " & ".join(cells) + "\\\\\n")
        fh.write("\\bottomrule\\end{tabular}\n\\end{table}\n")
    return T


if __name__ == "__main__":
    main6 = ["AdaGrad", "RMSProp", "Adam", "AMSGrad", "CoBA-HZ", "ACoBA-HZ"]
    out = {}
    if os.path.isdir(os.path.join(RES, "mnist_lstm")):
        curves("mnist_lstm", "lstm_curves.pdf", "LSTM on row-sequential MNIST (20k train, 3 seeds)", main6)
        out["lstm"] = table("mnist_lstm", "lstm_table.tex",
                            "LSTM on row-sequential MNIST ($\\alpha=10^{-2}$, 20 epochs, mean $\\pm$ std over 3 seeds).", "tab:lstm", 0.05)
        out["ablation"] = ablation()
    if os.path.isdir(os.path.join(RES, "cifar")):
        curves("cifar", "cifar_curves.pdf", "ResNet-8 on CIFAR-10 (10k train, 2 seeds)", main6)
        out["cifar"] = table("cifar", "cifar_table.tex",
                             "ResNet-8 on CIFAR-10 ($\\alpha=10^{-3}$, 20 epochs, mean $\\pm$ std over 2 seeds).", "tab:cifar", 0.5)
        coef_figure(); eta_figure()
    if os.path.isdir(os.path.join(RES, "fidelity")):
        fidelity()
    if os.path.isdir(os.path.join(RES, "convex")):
        out["regret"] = regret()
    out["schedule"] = schedule_table()
    out["timing"] = timing()
    for k, v in out.items():
        print("==", k)
        if isinstance(v, list):
            for r in v:
                print("  ", [round(x, 5) if isinstance(x, float) else x for x in r])
        else:
            print("  ", v)
