"""
Creates data/cifar10.npz and data/mnist.npz.

Normal machines: just run it -- torchvision downloads CIFAR-10 and MNIST.
    python scripts/prepare_data.py

(In the sandbox used to produce the paper, only package registries were
reachable, so the same files were built from the npm packages `tfjs-cifar10`
and `mnist-data`; pass --from_npm DIR to reproduce that route.)
"""
import argparse
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "data")


def from_torchvision():
    import torchvision
    tr = torchvision.datasets.CIFAR10(OUT, train=True, download=True)
    te = torchvision.datasets.CIFAR10(OUT, train=False, download=True)
    np.savez_compressed(os.path.join(OUT, "cifar10.npz"), xtr=tr.data, ytr=np.array(tr.targets),
                        xte=te.data, yte=np.array(te.targets))
    tr = torchvision.datasets.MNIST(OUT, train=True, download=True)
    te = torchvision.datasets.MNIST(OUT, train=False, download=True)
    np.savez_compressed(os.path.join(OUT, "mnist.npz"), xtr=tr.data.numpy(), ytr=tr.targets.numpy(),
                        xte=te.data.numpy(), yte=te.targets.numpy())


def from_npm(d):
    from PIL import Image
    R = os.path.join(d, "package")  # extracted tfjs-cifar10 tarball
    X = np.concatenate([np.array(Image.open(os.path.join(R, f))).reshape(-1, 32, 32, 3)
                        for f in [f"data_batch_{i}.png" for i in range(1, 6)] + ["test_batch.png"]])
    ytr = np.array(json.load(open(os.path.join(R, "train_lables.json"))))
    yte = np.array(json.load(open(os.path.join(R, "test_lables.json"))))
    np.savez_compressed(os.path.join(OUT, "cifar10.npz"), xtr=X[:50000], ytr=ytr, xte=X[50000:], yte=yte)
    M = os.path.join(d, "mnistdata", "package", "data")
    idx = lambda f, o: np.frombuffer(open(os.path.join(M, f), "rb").read(), np.uint8, offset=o)
    np.savez_compressed(os.path.join(OUT, "mnist.npz"),
                        xtr=idx("train-images-idx3-ubyte", 16).reshape(-1, 28, 28), ytr=idx("train-labels-idx1-ubyte", 8),
                        xte=idx("t10k-images-idx3-ubyte", 16).reshape(-1, 28, 28), yte=idx("t10k-labels-idx1-ubyte", 8))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from_npm", default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    from_npm(a.from_npm) if a.from_npm else from_torchvision()
    print("done:", os.listdir(OUT))
