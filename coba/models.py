"""
STEP 4 -- Models used in the experiments
========================================
* LSTMClassifier : LSTM + affine layer (paper Sec. 4.1).  With
  `vocab_size` it embeds tokens (IMDb); without it it reads real-valued
  sequences (row-by-row MNIST, used when IMDb is not available).
* resnet(depth)  : CIFAR-style ResNet (He et al. 2016).  depth=20 is the small
  model we can train on CPU; `resnet34()` is the ImageNet-style
  ResNet-34 used in the paper (paper Sec. 4.2) for full GPU runs.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMClassifier(nn.Module):
    def __init__(self, input_dim=28, hidden=128, num_classes=10, vocab_size=None,
                 embed_dim=100, num_layers=1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0) if vocab_size else None
        self.lstm = nn.LSTM(embed_dim if vocab_size else input_dim, hidden,
                            num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden, 1 if num_classes == 2 else num_classes)
        self.binary = num_classes == 2

    def forward(self, x):
        if self.embed is not None:
            x = self.embed(x)
        out, (h, _) = self.lstm(x)
        z = self.fc(h[-1])
        return z.squeeze(-1) if self.binary else z   # logits; sigmoid/softmax live in the loss


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.short = nn.Sequential()
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        out = self.b2(self.c2(out))
        return F.relu(out + self.short(x))          # identity shortcut


class CifarResNet(nn.Module):
    def __init__(self, depth=20, num_classes=10, width=16):
        super().__init__()
        assert (depth - 2) % 6 == 0
        n = (depth - 2) // 6
        self.conv = nn.Conv2d(3, width, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(width)
        layers, cin = [], width
        for i, w in enumerate([width, 2 * width, 4 * width]):
            for j in range(n):
                layers.append(BasicBlock(cin, w, 2 if (j == 0 and i > 0) else 1))
                cin = w
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        x = self.layers(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


def resnet(depth=20, num_classes=10, width=16):
    return CifarResNet(depth, num_classes, width)


def resnet34(num_classes=10):
    """ResNet-34 as in the paper (needs torchvision; use on a GPU)."""
    import torchvision
    return torchvision.models.resnet34(num_classes=num_classes)
