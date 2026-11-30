"""
STEP 5 -- Data loading
======================
All loaders return in-memory tensors (fast on CPU).

* cifar10(n_train)  : reads data/cifar10.npz (made by scripts/prepare_data.py)
                      or falls back to torchvision.datasets.CIFAR10(download=True).
* mnist_rows()      : row-by-row MNIST (28 time steps x 28 features) for the LSTM.
* imdb(path)        : IMDb (aclImdb folder, as in the paper) -> padded token ids.
"""
import os
import re
from collections import Counter

import numpy as np
import torch

ROOT = os.environ.get("COBA_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32)
CIFAR_STD = np.array([0.2470, 0.2435, 0.2616], np.float32)


def _subset(x, y, n, seed):
    if n is None or n >= len(y):
        return x, y
    rng = np.random.RandomState(seed)
    idx = np.concatenate([rng.permutation(np.where(y == c)[0])[: n // 10] for c in range(10)])
    rng.shuffle(idx)
    return x[idx], y[idx]


def cifar10(n_train=None, n_test=None, seed=0):
    f = os.path.join(ROOT, "cifar10.npz")
    if os.path.exists(f):
        z = np.load(f)
        xtr, ytr, xte, yte = z["xtr"], z["ytr"], z["xte"], z["yte"]
    else:
        import torchvision
        tr = torchvision.datasets.CIFAR10(ROOT, train=True, download=True)
        te = torchvision.datasets.CIFAR10(ROOT, train=False, download=True)
        xtr, ytr, xte, yte = tr.data, np.array(tr.targets), te.data, np.array(te.targets)
    xtr, ytr = _subset(xtr, ytr, n_train, seed)
    xte, yte = _subset(xte, yte, n_test, seed + 1)
    prep = lambda x: torch.from_numpy(((x.astype(np.float32) / 255 - CIFAR_MEAN) / CIFAR_STD).transpose(0, 3, 1, 2).copy())
    return prep(xtr), torch.from_numpy(ytr).long(), prep(xte), torch.from_numpy(yte).long()


def mnist_rows(n_train=None, n_test=None, seed=0):
    z = np.load(os.path.join(ROOT, "mnist.npz"))
    xtr, ytr = _subset(z["xtr"], z["ytr"], n_train, seed)
    xte, yte = _subset(z["xte"], z["yte"], n_test, seed + 1)
    prep = lambda x: torch.from_numpy((x.astype(np.float32) / 255 - 0.1307) / 0.3081)
    return prep(xtr), torch.from_numpy(ytr).long(), prep(xte), torch.from_numpy(yte).long()


def imdb(path, vocab_size=20000, max_len=200):
    """Paper's text task. `path` = the extracted `aclImdb` folder."""
    cache = os.path.join(os.path.dirname(os.path.abspath(path)), f"imdb_v{vocab_size}_L{max_len}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return (torch.from_numpy(z["xtr"]), torch.from_numpy(z["ytr"]).float(),
                torch.from_numpy(z["xte"]), torch.from_numpy(z["yte"]).float())
    tok = lambda s: re.findall(r"[a-z0-9']+", re.sub(r"<br\s*/?>", " ", s.lower()))

    def read(split):
        texts, labels = [], []
        for lab, sub in ((1, "pos"), (0, "neg")):
            d = os.path.join(path, split, sub)
            for fn in os.listdir(d):
                with open(os.path.join(d, fn), encoding="utf8") as fh:
                    texts.append(tok(fh.read()))
                labels.append(lab)
        return texts, labels

    tr_x, tr_y = read("train")
    te_x, te_y = read("test")
    cnt = Counter(w for s in tr_x for w in s)
    vocab = {w: i + 2 for i, (w, _) in enumerate(cnt.most_common(vocab_size - 2))}  # 0 pad, 1 unk

    def encode(texts):
        out = np.zeros((len(texts), max_len), np.int64)
        for i, s in enumerate(texts):
            ids = [vocab.get(w, 1) for w in s][-max_len:]
            if ids:
                out[i, -len(ids):] = ids                  # left padding
        return torch.from_numpy(out)

    xtr, xte = encode(tr_x), encode(te_x)
    np.savez_compressed(cache, xtr=xtr.numpy(), ytr=np.array(tr_y, np.float32), xte=xte.numpy(), yte=np.array(te_y, np.float32))
    return xtr, torch.tensor(tr_y).float(), xte, torch.tensor(te_y).float()
