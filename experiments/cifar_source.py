"""Train the CIFAR-10 source ResNet-18 (protocol section `cifar.source_model`).

45k/5k train/validation split of the CIFAR-10 training set (seeded); SGD momentum 0.9, lr 0.1 with
cosine decay, weight decay 5e-4, batch 256, 30 epochs, crop+flip, bf16 autocast. The checkpoint with
the best validation accuracy is saved. The CIFAR-10 test set is not used here.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cifar_common import CACHE, accuracy, augment, load_cifar10, norm, resnet18_cifar  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main(epochs=30, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    xtr, ytr, _, _ = load_cifar10(dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(50000, generator=g).to(dev)
    tr, va = perm[:45000], perm[45000:]
    model = resnet18_cifar().to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = epochs * (45000 // 256)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=steps, pct_start=0.15, anneal_strategy="cos")
    lossf = nn.CrossEntropyLoss()
    best, hist, t0 = 0.0, [], time.time()
    out = CACHE / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    for ep in range(epochs):
        model.train()
        order = tr[torch.randperm(45000, device=dev)]
        for i in range(0, 45000 - 255, 256):
            idx = order[i:i + 256]
            x = norm(augment(xtr[idx]).to(torch.uint8)).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        acc = accuracy(model, xtr[va], ytr[va])
        hist.append(dict(epoch=ep + 1, val_acc=acc, loss=float(loss), seconds=time.time() - t0))
        print(hist[-1], flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), out / "resnet18_cifar10_seed0.pt")
    ck = out / "resnet18_cifar10_seed0.pt"
    sha = hashlib.sha256(ck.read_bytes()).hexdigest()
    res = ROOT / "results" / "cifar"
    res.mkdir(parents=True, exist_ok=True)
    (res / "source_training.json").write_text(json.dumps(dict(best_val_acc=best, history=hist, checkpoint=str(ck.name),
                                                              sha256=sha, seed=seed, epochs=epochs, torch=torch.__version__,
                                                              gpu=torch.cuda.get_device_name(0)), indent=1))


if __name__ == "__main__":
    main()
