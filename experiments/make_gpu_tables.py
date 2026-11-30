"""
STEP 12 -- CPU vs GPU replication tables for the paper
======================================================
Reads results/ (CPU runs) and results_gpu/ (the same grid re-run on a GPU) and
writes paper/tables/gpu_replication.tex and paper/tables/gpu_timing.tex.
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
TAB = os.path.join(ROOT, "paper", "tables")
OPTS = ["AdaGrad", "RMSProp", "Adam", "AMSGrad", "CoBA-HZ", "CoBA-HS", "CoBA-FR", "CoBA-PRP", "CoBA-DY",
        "ACoBA-HZ", "ACoBA-HS", "ACoBA-FR", "ACoBA-PRP", "ACoBA-DY"]
EXTRA = [("ACoBA-HZ_noadapt", "ACoBA-HZ, $\\eta_t\\equiv1$"), ("ACoBA-HZ_noclip", "ACoBA-HZ, no clipping"),
         ("AMSGrad-cos", "AMSGrad + cosine"), ("ACoBA-HZ-cos_noadapt", "ACoBA-HZ, $\\eta_t\\equiv1$ + cosine")]


def load(res, task):
    runs = defaultdict(list)
    for f in glob.glob(os.path.join(ROOT, res, task, "*.json")):
        name = os.path.basename(f)[:-5].rsplit("_s", 1)[0]
        h = json.load(open(f))["history"]
        runs[name].append((np.mean([r["train_loss"] for r in h[-3:]]), max(r["test_acc"] for r in h) * 100,
                           h[-1]["time"] / len(h)))
    return {k: np.array(v) for k, v in runs.items()}


def fmt_loss(x):
    return "--" if x is None else (f"{x:.3f}" if x >= 0.1 else f"{x:.4f}") if x < 10 else f"{x:.1f}"


def replication():
    R = {(h, t): load(res, t) for h, res in (("cpu", "results"), ("gpu", "results_gpu"))
         for t in ("mnist_lstm", "cifar")}
    out = {}
    with open(os.path.join(TAB, "gpu_replication.tex"), "w") as fh:
        fh.write("\\begin{table}[!htbp]\\centering\\small\n\\caption{Replication of the whole grid on a second machine "
                 "(NVIDIA RTX 5070 Ti GPU, Windows, PyTorch 2.11/CUDA 12.8) with the same seeds and settings as the CPU runs. "
                 "Train loss = mean of the last 3 epochs, acc.\\ = best test accuracy (\\%), means over 3 (LSTM) / 2 (CIFAR) seeds. "
                 "Bold: best of each column among the 14 main optimizers.}\\label{tab:gpu}\n")
        fh.write("\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{lcccccccc}\\toprule\n"
                 "& \\multicolumn{4}{c}{LSTM (row-MNIST)} & \\multicolumn{4}{c}{ResNet-8 (CIFAR-10)}\\\\"
                 "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
                 "& \\multicolumn{2}{c}{CPU} & \\multicolumn{2}{c}{GPU} & \\multicolumn{2}{c}{CPU} & \\multicolumn{2}{c}{GPU}\\\\"
                 "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
                 "Optimizer & loss & acc. & loss & acc. & loss & acc. & loss & acc.\\\\\\midrule\n")
        cols = [(h, t) for t in ("mnist_lstm", "cifar") for h in ("cpu", "gpu")]
        best = {}
        for c in cols:
            vals = [(R[c][o][:, 0].mean(), R[c][o][:, 1].mean()) for o in OPTS if o in R[c]]
            best[c] = (min(v[0] for v in vals), max(v[1] for v in vals))
        for o in OPTS:
            cells = []
            for c in cols:
                L, A = R[c][o][:, 0].mean(), R[c][o][:, 1].mean()
                out[(c, o)] = (L, A)
                ls, as_ = fmt_loss(L), f"{A:.2f}"
                cells += ["\\textbf{" + ls + "}" if L == best[c][0] else ls, "\\textbf{" + as_ + "}" if A == best[c][1] else as_]
            fh.write(o + " & " + " & ".join(cells) + "\\\\\n")
            if o in ("AMSGrad", "CoBA-DY"):
                fh.write("\\midrule\n")
        fh.write("\\midrule\n")
        for k, lab in EXTRA:
            cells = []
            for c in cols:
                if k in R[c]:
                    L, A = R[c][k][:, 0].mean(), R[c][k][:, 1].mean()
                    out[(c, k)] = (L, A)
                    cells += [fmt_loss(L), f"{A:.2f}"]
                else:
                    cells += ["--", "--"]
            fh.write(lab + " & " + " & ".join(cells) + "\\\\\n")
        fh.write("\\bottomrule\\end{tabular}\n\\end{table}\n")
    # per-epoch wall-clock on the GPU (training only)
    sec = {t: {o: R[("gpu", t)][o][:, 2].mean() for o in ("AMSGrad", "CoBA-HZ", "ACoBA-HZ")} for t in ("mnist_lstm", "cifar")}
    return out, sec


def timing():
    T = json.load(open(os.path.join(ROOT, "results_gpu", "timing", "timing_cuda.json")))
    opts = ["AMSGrad (torch)", "CoBA (reference loop)", "ACoBA (cat/split)", "ACoBA (flat views)"]
    with open(os.path.join(TAB, "gpu_timing.tex"), "w") as fh:
        fh.write("\\begin{table}[!htbp]\\centering\\small\n\\caption{Wall-clock time of one optimizer step in ms on the GPU "
                 "(RTX 5070 Ti, best of 5 runs of 40 steps, HZ rule; ratios relative to AMSGrad).}\\label{tab:gputiming}\n"
                 "\\begin{tabular}{lrrcccc}\\toprule\n"
                 "Model & tensors & params & AMSGrad & CoBA (ref.) & ACoBA (cat) & ACoBA (flat)\\\\\\midrule\n")
        for m, r in T.items():
            base = r[opts[0]]
            cells = [f"{base:.2f}"] + [f"{r[o]:.2f} ({r[o]/base:.1f}$\\times$)" for o in opts[1:]]
            fh.write(f"{m.split(' (')[0]} & {r['n_tensors']} & {r['n_params']/1e6:.2f}M & " + " & ".join(cells) + "\\\\\n")
        fh.write("\\bottomrule\\end{tabular}\n\\end{table}\n")
    return T


if __name__ == "__main__":
    out, sec = replication()
    T = timing()
    for k, v in sorted(out.items()):
        print(k, [round(x, 4) for x in v])
    print("GPU s/epoch", {t: {o: round(s, 2) for o, s in d.items()} for t, d in sec.items()})
    for m, r in T.items():
        print(m, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
