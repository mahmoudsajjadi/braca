"""Train the CIFAR-10 source ViT-Tiny (protocol amendment 1.13) from scratch.

Same 45k/5k train/validation split of the CIFAR-10 training set as the ResNet-18 source (experiments/cifar_source.py,
seed 0), crop+flip augmentation, bf16 autocast. AdamW (lr 1e-3, weight decay 0.05, betas 0.9/0.999), batch 256,
linear warm-up for 5 epochs then cosine decay, label smoothing 0.1. The checkpoint with the best validation accuracy
is kept; the CIFAR-10 test accuracy of that checkpoint is recorded for reference only (it selects nothing).
Usage: python experiments/vit_source.py --epochs 100
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cifar_common import CACHE, accuracy, augment, load_cifar10, norm  # noqa: E402
from vit_common import ViTTiny  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
CKPT = "vit_tiny_cifar10_seed0.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda"
    xtr, ytr, xte, yte = load_cifar10(dev)
    g = torch.Generator(device="cpu").manual_seed(a.seed)
    perm = torch.randperm(50000, generator=g).to(dev)
    tr, va = perm[:45000], perm[45000:]  # identical to cifar_source.py
    model = ViTTiny().to(dev)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1 and n not in ("cls", "pos")]
    rest = [p for n, p in model.named_parameters() if not (p.ndim > 1 and n not in ("cls", "pos"))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": rest, "weight_decay": 0.0}], lr=1e-3)
    bs = 256
    per = 45000 // bs
    total, warm = a.epochs * per, 5 * per
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    out = CACHE / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    best, hist, t0 = 0.0, [], time.time()
    for ep in range(a.epochs):
        model.train()
        order = tr[torch.randperm(45000, device=dev)]
        for i in range(0, per * bs, bs):
            idx = order[i:i + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(norm(augment(xtr[idx]).to(torch.uint8))), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        acc = accuracy(model, xtr[va], ytr[va])
        hist.append(dict(epoch=ep + 1, val_acc=acc, loss=float(loss), seconds=time.time() - t0))
        print(hist[-1], flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), out / CKPT)
    model.load_state_dict(torch.load(out / CKPT, map_location=dev, weights_only=True))
    test = accuracy(model, xte, yte)
    sha = hashlib.sha256((out / CKPT).read_bytes()).hexdigest()
    res = ROOT / "results" / "vit"
    res.mkdir(parents=True, exist_ok=True)
    (res / "source_training.json").write_text(json.dumps(dict(
        best_val_acc=best, clean_test_acc=test, params=sum(p.numel() for p in model.parameters()), history=hist,
        checkpoint=CKPT, sha256=sha, seed=a.seed, epochs=a.epochs, torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0), protocol_version="1.13"), indent=1))
    print(dict(best_val_acc=best, clean_test_acc=test))


if __name__ == "__main__":
    main()
