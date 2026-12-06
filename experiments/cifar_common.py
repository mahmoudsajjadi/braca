"""Shared CIFAR utilities: data in GPU memory, ResNet-18 (CIFAR stem), evaluation."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import pickle
import tarfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

CACHE = pathlib.Path(os.environ.get("BRACA_CACHE", pathlib.Path.home() / "data_cache" / "11_LowRankEdge"))
CHECKSUMS = json.loads((pathlib.Path(__file__).resolve().parents[1] / "data" / "cifar_checksums.json").read_text())
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
CORRUPTIONS = ["gaussian_noise", "defocus_blur", "fog", "jpeg_compression", "contrast"]


def resnet18_cifar(num_classes=10):
    m = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


def load_cifar10(device):
    root = CACHE / "cifar10"
    torchvision.datasets.CIFAR10(str(root), train=True, download=False)  # integrity check
    base = root / "cifar-10-batches-py"
    xs, ys = [], []
    for i in range(1, 6):
        with open(base / f"data_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="latin1")
        xs.append(d["data"])
        ys += d["labels"]
    with open(base / "test_batch", "rb") as f:
        d = pickle.load(f, encoding="latin1")
    xtr = torch.tensor(np.concatenate(xs).reshape(-1, 3, 32, 32), dtype=torch.uint8, device=device)
    xte = torch.tensor(d["data"].reshape(-1, 3, 32, 32), dtype=torch.uint8, device=device)
    return xtr, torch.tensor(ys, device=device), xte, torch.tensor(d["labels"], device=device)


_VERIFIED: set = set()


def verify_file(path: pathlib.Path, expected: str | None, algo: str = "sha256"):
    """Check a data file against the checksum recorded in data/cifar_checksums.json (once per process).
    Set BRACA_SKIP_CHECKSUM=1 to skip (e.g. for a different copy of the data)."""
    if expected is None or os.environ.get("BRACA_SKIP_CHECKSUM") == "1" or path in _VERIFIED:
        return
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise RuntimeError(f"{path.name}: {algo} {h.hexdigest()} does not match the recorded {expected}")
    _VERIFIED.add(path)


def load_cifar10c(corruption, severity, device):
    """CIFAR-10-C (Hendrycks & Dietterich 2019): 50k images = 5 severities x the 10k test images."""
    d = CACHE / "CIFAR-10-C"
    sums = CHECKSUMS.get("CIFAR-10-C_sha256", {})
    verify_file(d / f"{corruption}.npy", sums.get(f"{corruption}.npy"))
    verify_file(d / "labels.npy", sums.get("labels.npy"))
    x = np.load(d / f"{corruption}.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(d / "labels.npy", allow_pickle=False)
    sl = slice((severity - 1) * 10000, severity * 10000)
    x = torch.tensor(np.ascontiguousarray(x[sl]).transpose(0, 3, 1, 2), dtype=torch.uint8, device=device)
    return x, torch.tensor(y[sl], dtype=torch.long, device=device)


def norm(x_uint8):
    x = x_uint8.float() / 255.0
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(x_uint8):
    """Random crop (pad 4) + horizontal flip, on GPU."""
    n = x_uint8.shape[0]
    x = F.pad(x_uint8.float(), (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (n,), device=x.device)
    j = torch.randint(0, 9, (n,), device=x.device)
    idx = torch.arange(32, device=x.device)
    rows = (i[:, None] + idx[None]).view(n, 1, 32, 1).expand(n, 3, 32, 40)
    cols = (j[:, None] + idx[None]).view(n, 1, 1, 32).expand(n, 3, 32, 32)
    x = x.gather(2, rows).gather(3, cols)
    flip = torch.rand(n, device=x.device) < 0.5
    x[flip] = x[flip].flip(3)
    return x.clamp(0, 255)


@torch.no_grad()
def accuracy(model, x, y, bs=1000):
    model.eval()
    correct = 0
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(norm(x[i:i + bs]))
        correct += (out.argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(x)
