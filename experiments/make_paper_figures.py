"""
STEP 13 -- Paper-scale figures in the style of Kobayashi & Iiduka (2020), Figures 1-8
====================================================================================
Reads results_paper/imdb/*.json and results_paper/cifar/*.json (written by the
paper-scale runs) and draws, for each task, the four panels of the original paper:
training loss vs epoch, training loss vs elapsed time, training accuracy vs epoch,
training accuracy vs elapsed time. Also writes a LaTeX table with all optimizers.

    python experiments/make_paper_figures.py [--res results_paper]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OPTS = ["AdaGrad", "RMSProp", "Adam", "AMSGrad", "CoBA-HZ", "CoBA-HS", "CoBA-FR", "CoBA-PRP", "CoBA-DY",
        "ACoBA-HZ", "ACoBA-HS", "ACoBA-FR", "ACoBA-PRP", "ACoBA-DY"]
# 8 lines per plot (validated palette, fixed order) + line styles as a second cue
PLOT = {"AdaGrad": ("#008300", (0, (1, 3))), "RMSProp": ("#e87ba4", "-."), "Adam": ("#eda100", ":"),
        "AMSGrad": ("#2a78d6", "-"), "CoBA-HZ": ("#eb6834", "--"), "CoBA-PRP": ("#e34948", ":"),
        "ACoBA-HZ": ("#1baf7a", "-"), "ACoBA-PRP": ("#6250d6", "-")}
TASKS = {"imdb": "LSTM on IMDb", "cifar": "ResNet-34 on CIFAR-10"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 1.5, "savefig.bbox": "tight", "font.family": "serif"})


def load(res, task):
    runs = defaultdict(list)
    for f in glob.glob(os.path.join(ROOT, res, task, "*.json")):
        name = os.path.basename(f)[:-5].rsplit("_s", 1)[0]
        runs[name].append(json.load(open(f))["history"])
    return runs


def arr(hs, key):
    L = min(len(h) for h in hs)
    return np.array([[r[key] for r in h[:L]] for h in hs]).mean(0)


def figure(res, task, out):
    runs = load(res, task)
    if not runs:
        return None
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.4))
    for o, (c, ls) in PLOT.items():
        if o not in runs:
            continue
        loss, acc, tm = arr(runs[o], "train_loss"), arr(runs[o], "train_acc"), arr(runs[o], "time")
        ep = np.arange(1, len(loss) + 1)
        ax[0, 0].plot(ep, loss, color=c, ls=ls, label=o)
        ax[0, 1].plot(tm, loss, color=c, ls=ls)
        ax[1, 0].plot(ep, acc, color=c, ls=ls)
        ax[1, 1].plot(tm, acc, color=c, ls=ls)
    for a in ax[0]:
        a.set_yscale("log"); a.set_ylabel("training loss")
    for a in ax[1]:
        a.set_ylabel("training accuracy")
        lo = min(np.percentile(arr(runs[o], "train_acc")[len(arr(runs[o], "train_acc")) // 10:], 5)
                 for o in PLOT if o in runs)
        a.set_ylim(max(lo, 0), 1.001)
    for a in ax[:, 0]:
        a.set_xlabel("epoch")
    for a in ax[:, 1]:
        a.set_xlabel("elapsed time [s]")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle(TASKS[task], y=1.09, fontsize=10)
    path = os.path.join(out, f"paper_{task}.pdf")
    fig.savefig(path); fig.savefig(path.replace(".pdf", ".png"), dpi=150)
    plt.close(fig)
    return runs


def table(all_runs, out):
    with open(os.path.join(out, "..", "tables", "paper_scale.tex"), "w") as fh:
        fh.write("\\begin{table}[!htbp]\\centering\\small\n\\caption{Paper-scale runs (IMDb LSTM, 100 epochs; "
                 "ResNet-34 on CIFAR-10, 200 epochs). Train loss = mean of the last 3 epochs, "
                 "acc.\\ = best test accuracy (\\%), time = total training time [s].}\\label{tab:paperscale}\n"
                 "\\begin{tabular}{lcccccc}\\toprule\n& \\multicolumn{3}{c}{IMDb (LSTM)} & \\multicolumn{3}{c}{CIFAR-10 (ResNet-34)}\\\\"
                 "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nOptimizer & loss & acc. & time & loss & acc. & time\\\\\\midrule\n")
        for o in OPTS:
            cells = []
            for t in TASKS:
                hs = all_runs.get(t, {}).get(o)
                if hs:
                    L = np.mean([np.mean([r["train_loss"] for r in h[-3:]]) for h in hs])
                    A = np.mean([max(r["test_acc"] for r in h) for h in hs]) * 100
                    T = np.mean([h[-1]["time"] for h in hs])
                    cells += [f"{L:.2e}", f"{A:.2f}", f"{T:.0f}"]
                else:
                    cells += ["--"] * 3
            fh.write(o + " & " + " & ".join(cells) + "\\\\\n")
            if o in ("AMSGrad", "CoBA-DY"):
                fh.write("\\midrule\n")
        fh.write("\\bottomrule\\end{tabular}\n\\end{table}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results_paper")
    a = ap.parse_args()
    out = os.path.join(ROOT, "paper", "figures")
    os.makedirs(out, exist_ok=True); os.makedirs(os.path.join(ROOT, "paper", "tables"), exist_ok=True)
    R = {t: figure(a.res, t, out) for t in TASKS}
    R = {k: v for k, v in R.items() if v}
    table(R, out)
    for t, runs in R.items():
        print(f"\n=== {TASKS[t]} ===")
        for o in OPTS:
            if o in runs:
                hs = runs[o]
                L = np.mean([np.mean([r["train_loss"] for r in h[-3:]]) for h in hs])
                A = np.mean([max(r["test_acc"] for r in h) for h in hs]) * 100
                print(f"{o:10s} loss {L:.3e}  best test acc {A:.2f}%  epochs {len(hs[0])}  time {hs[0][-1]['time']:.0f}s  ({len(hs)} seeds)")
