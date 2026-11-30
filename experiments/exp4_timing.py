"""
STEP 10 -- Cost of one optimizer step (Future work F1)
======================================================
Measures ONLY optimizer.step() (gradients are filled once with random numbers),
so the numbers isolate the overhead of computing conjugate gradients.
Run on an idle machine; on a GPU pass --device cuda.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from coba import CoBA, ACoBA                         # noqa: E402
from coba.models import resnet, LSTMClassifier       # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "timing")
os.makedirs(OUT, exist_ok=True)


def deep_mlp(L=100, w=64):
    return torch.nn.Sequential(*[torch.nn.Linear(w, w) for _ in range(L)])


MODELS = {
    "LSTM (82k)": lambda: LSTMClassifier(28, 128, 10),
    "ResNet-8 (78k)": lambda: resnet(8),
    "ResNet-20 (0.27M)": lambda: resnet(20),
    "ResNet-56 (0.86M)": lambda: resnet(56),
    "ResNet-20x4 (4.3M)": lambda: resnet(20, width=64),
    "MLP-200 layers (0.83M)": lambda: deep_mlp(200),
}
OPTS = {
    "AMSGrad (torch)": lambda p: torch.optim.Adam(p, lr=1e-3, amsgrad=True),
    "CoBA (reference loop)": lambda p: CoBA(p, lr=1e-3, cg_rule="HZ"),
    "ACoBA (cat/split)": lambda p: ACoBA(p, lr=1e-3, cg_rule="HZ", flat=False),
    "ACoBA (flat views)": lambda p: ACoBA(p, lr=1e-3, cg_rule="HZ", flat=True),
}


def bench(mk_model, mk_opt, device, steps=40, warm=5):
    """ms per optimizer.step(); gradients are filled once and kept fixed."""
    torch.manual_seed(0)
    model = mk_model().to(device)
    params = [p for p in model.parameters()]
    opt = mk_opt(params)
    opt.zero_grad()
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        p.grad.copy_(torch.randn_like(p) * 1e-3)
    for _ in range(warm):
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / steps * 1e3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    res = {}
    for mn, mk in MODELS.items():
        params = list(mk().parameters())
        res[mn] = {"n_tensors": len(params), "n_params": sum(p.numel() for p in params)}
        for on, mo in OPTS.items():
            res[mn][on] = min(bench(mk, mo, dev) for _ in range(5))
        print(mn, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res[mn].items()}, flush=True)
    with open(os.path.join(OUT, f"timing_{a.device}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
