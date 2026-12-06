"""Train the clean source keyword-spotting CNN on the Speech Commands v0.02 training list (protocol 1.5).

Epoch selection uses the 5% of training-list speakers with crc32(speaker) mod 20 = 0 (never validation- or
testing-list clips). Reports clean accuracy on the official testing list and zero-shot accuracy under each noise.
Usage: python experiments/speech_source.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from speech_common import (NOISES, SPEECH, SpeechCNN, accuracy, bucket, features, load_split, norm, prepare,  # noqa: E402
                           shift, target_sets)

DEV = "cuda"
EPOCHS, BS, LR, WD = 30, 256, 0.1, 5e-4


def main():
    t0 = time.time()
    man = prepare()
    wav, _, y, spk = load_split("train")
    is_val = np.array([bucket(s, 20) == 0 for s in spk])
    x = features(torch.from_numpy(np.ascontiguousarray(wav)), DEV)
    y = torch.tensor(y, device=DEV)
    tr, va = torch.tensor(np.where(~is_val)[0], device=DEV), torch.tensor(np.where(is_val)[0], device=DEV)
    torch.manual_seed(0)
    model = SpeechCNN(len(man["words"])).to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, nesterov=True, weight_decay=WD)
    steps = EPOCHS * math.ceil(len(tr) / BS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.15)
    lossf = nn.CrossEntropyLoss()
    best, hist = -1.0, []
    for ep in range(EPOCHS):
        model.train()
        perm = tr[torch.randperm(len(tr), device=DEV)]
        for i in range(0, len(perm), BS):
            idx = perm[i:i + BS]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(shift(x[idx])), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        acc = accuracy(model, x[va], y[va])
        hist.append(acc)
        print(ep, round(float(loss), 4), round(acc, 4), flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), SPEECH / "speech_cnn_seed0.pt")
    model.load_state_dict(torch.load(SPEECH / "speech_cnn_seed0.pt", weights_only=True))
    wt, _, yt, _ = load_split("test")
    clean = accuracy(model, features(torch.from_numpy(np.ascontiguousarray(wt)), DEV), torch.tensor(yt, device=DEV))
    noisy = {}
    for nz in NOISES:
        t = target_sets(nz, DEV)
        noisy[nz] = dict(test=accuracy(model, t["xte"], t["yte"]), val=accuracy(model, t["xva"], t["yva"]),
                         n_pool=len(t["xpool"]), n_val=len(t["xva"]), n_test=len(t["xte"]))
    out = ROOT / "results" / "speech"
    out.mkdir(parents=True, exist_ok=True)
    rec = dict(manifest=man, source_val_speakers_bucket="crc32 mod 20 == 0", n_source_train=int(len(tr)), n_source_val=int(len(va)),
               best_source_val_acc=best, val_history=hist, clean_test_acc=clean, zero_shot_noisy=noisy, epochs=EPOCHS,
               params=sum(p.numel() for p in model.parameters()), wall_seconds=time.time() - t0, torch=torch.__version__,
               gpu=torch.cuda.get_device_name(0))
    (out / "source_training.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k not in ("val_history", "manifest")}, indent=1))


if __name__ == "__main__":
    main()
