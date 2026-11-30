"""
STEP 6 -- Generic training loop (used for every DNN experiment)
===============================================================
Example:
    python experiments/train.py --task cifar --opt ACoBA-HZ --epochs 20 --n_train 10000 --seed 0
    python experiments/train.py --task imdb --imdb_path aclImdb --opt CoBA-HZ --lr 1e-2   # paper setting (GPU)

Logs one JSON file per run in results/<task>/ with, for every epoch:
train loss / accuracy (mean over the epoch's mini-batches, as in the paper),
test accuracy, elapsed training time [s] and optimizer diagnostics.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from coba import make_optimizer, CoBA, ACoBA            # noqa: E402
from coba import data as D                              # noqa: E402
from coba.models import resnet, resnet34, LSTMClassifier  # noqa: E402


def get_task(args):
    if args.task == "cifar":
        xtr, ytr, xte, yte = D.cifar10(args.n_train, args.n_test, seed=0)
        model = resnet34() if args.arch == "resnet34" else resnet(args.depth)
        return model, (xtr, ytr, xte, yte), F.cross_entropy
    if args.task == "mnist_lstm":
        xtr, ytr, xte, yte = D.mnist_rows(args.n_train, args.n_test, seed=0)
        return LSTMClassifier(28, args.hidden, 10), (xtr, ytr, xte, yte), F.cross_entropy
    if args.task == "imdb":
        xtr, ytr, xte, yte = D.imdb(args.imdb_path)
        model = LSTMClassifier(hidden=args.hidden, num_classes=2, vocab_size=20000)
        return model, (xtr, ytr, xte, yte), F.binary_cross_entropy_with_logits   # BCE, eq. (13)
    raise ValueError(args.task)


def accuracy(logits, y):
    if logits.dim() == 1:
        return ((logits > 0).float() == y).float().mean().item()
    return (logits.argmax(1) == y).float().mean().item()


@torch.no_grad()
def evaluate(model, x, y, bs=1000):
    model.eval()
    acc = 0.0
    for i in range(0, len(y), bs):
        acc += accuracy(model(x[i:i + bs]), y[i:i + bs]) * len(y[i:i + bs])
    model.train()
    return acc / len(y)


def opt_kwargs(args):
    kw = {}
    if args.opt.startswith("CoBA-"):
        kw = dict(M=args.M if args.M is not None else 1e-4, a=args.a if args.a is not None else 1 + 1e-5,
                  sync_free=args.sync_free)
    if args.opt.startswith("ACoBA-"):
        kw = dict(M=args.M if args.M is not None else 0.5, a=args.a if args.a is not None else 0.5,
                  kappa=args.kappa, smooth_gamma=not args.no_smooth, adapt_lr=not args.no_adapt,
                  gamma_max=None if args.no_clip else args.gamma_max,
                  second_moment=args.second_moment, flat=not args.no_flat)
    return kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="cifar", choices=["cifar", "mnist_lstm", "imdb"])
    ap.add_argument("--opt", default="ACoBA-HZ")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--n_test", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--arch", default="cifar_resnet", choices=["cifar_resnet", "resnet34"])
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--imdb_path", default="aclImdb")
    ap.add_argument("--M", type=float, default=None)
    ap.add_argument("--a", type=float, default=None)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--gamma_max", type=float, default=1.0)
    ap.add_argument("--second_moment", default="d")
    ap.add_argument("--no_smooth", action="store_true")
    ap.add_argument("--no_adapt", action="store_true")
    ap.add_argument("--no_clip", action="store_true")
    ap.add_argument("--no_flat", action="store_true")
    ap.add_argument("--sync_free", action="store_true", help="CoBA: same maths without per-tensor host syncs (fast on GPU)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.lr is None:  # paper: 1e-2 for the text task, 1e-3 for the image task
        args.lr = 1e-3 if args.task == "cifar" else 1e-2
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    model, (xtr, ytr, xte, yte), loss_fn = get_task(args)
    dev = torch.device(args.device)
    model.to(dev); xtr, ytr, xte, yte = xtr.to(dev), ytr.to(dev), xte.to(dev), yte.to(dev)
    base = args.opt[:-4] if args.opt.endswith("-cos") else args.opt   # e.g. "AMSGrad-cos" = AMSGrad + cosine decay
    opt = make_optimizer(base, model.parameters(), args.lr, **opt_kwargs(args))  # AFTER .to(dev)
    sched = None
    if args.opt.endswith("-cos"):
        total = args.epochs * ((len(ytr) + args.bs - 1) // args.bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)

    hist, elapsed = [], 0.0
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    n = len(ytr)
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(n, generator=g).to(dev)
        tl, ta, nb, coefs, etas = 0.0, 0.0, 0, [], []
        t0 = time.time()
        for i in range(0, n, args.bs):
            idx = perm[i:i + args.bs]
            xb, yb = xtr[idx], ytr[idx]
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            tl += loss.item(); ta += accuracy(out.detach(), yb); nb += 1
            if isinstance(opt, CoBA):
                coefs.append(opt.last_coef)
            elif isinstance(opt, ACoBA) and opt.diag:
                dg = opt.diagnostics(); coefs.append(dg["coef"]); etas.append(dg["log_eta"])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed += time.time() - t0
        rec = dict(epoch=ep, train_loss=tl / nb, train_acc=ta / nb, test_acc=evaluate(model, xte, yte),
                   time=elapsed)
        if coefs:
            c = np.abs(np.array(coefs))
            rec.update(coef_mean=float(c.mean()), coef_median=float(np.median(c)), coef_max=float(c.max()))
        if etas:
            rec.update(eta=float(etas[-1]))
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if not np.isfinite(rec["train_loss"]):
            break
    os.makedirs(os.path.join(args.out, args.task), exist_ok=True)
    name = f"{args.opt}{args.tag}_s{args.seed}.json"
    with open(os.path.join(args.out, args.task, name), "w") as fh:
        json.dump(dict(args=vars(args), history=hist), fh, indent=1)


if __name__ == "__main__":
    main()
