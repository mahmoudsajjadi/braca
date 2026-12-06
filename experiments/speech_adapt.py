"""Speech Commands v0.02 under background noise (0 dB): budgeted adaptation of the source CNN (protocol 1.5).

Runs, per (noise, seed) cell, exactly the CIFAR method set with the shared code: the protocol-1.2 methods
(cifar_adapt.run_cell), the v1.3 activation-aware rule (cifar_adapt_v13.run_cell) and AdaLoRA
(cifar_adalora.run_adalora). Only the data, the augmentation (time shift) and the model differ.
Usage: python experiments/speech_adapt.py --noises all --n_loc 1000 --seeds 0-2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import pandas as pd
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
import cifar_adapt  # noqa: E402
import cifar_adapt_v13  # noqa: E402
from cifar_adalora import run_adalora  # noqa: E402
from speech_common import NOISES, SNR_DB, SPEECH, SpeechCNN, accuracy, norm, shift, target_sets  # noqa: E402

DEV = "cuda"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noises", default="all")
    ap.add_argument("--n_loc", type=int, default=1000)
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    cifar_adapt.set_domain(norm, shift, accuracy)
    noises = NOISES if a.noises == "all" else a.noises.split(",")
    lo, hi = map(int, a.seeds.split("-"))
    man = json.loads((SPEECH / "manifest.json").read_text())
    source = SpeechCNN(len(man["words"]))
    source.load_state_dict(torch.load(SPEECH / "speech_cnn_seed0.pt", map_location="cpu", weights_only=True))
    source.eval()
    out = ROOT / "results" / "speech" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    fname = out / f"runs_snr{int(SNR_DB)}_n{a.n_loc}.csv"
    rows = pd.read_csv(fname).to_dict("records") if fname.exists() else []
    done = {(r["corruption"], r["seed"]) for r in rows if r["method"] == "adalora" and r["budget_frac"] == cifar_adapt.BUDGETS[-1]}
    t0 = time.time()
    for s in range(lo, hi + 1):
        for nz in noises:
            if (nz, s) in done:
                continue
            t = target_sets(nz, DEV)
            g = torch.Generator().manual_seed(s)
            pool = torch.randperm(len(t["xpool"]), generator=g)[:a.n_loc].to(DEV)
            d = dict(xtr=t["xpool"][pool], ytr=t["ypool"][pool], xva=t["xva"], yva=t["yva"], xte=t["xte"], yte=t["yte"])
            keys = dict(corruption=nz, severity=SNR_DB, n_loc=a.n_loc, seed=s)
            new, c0 = [], time.time()
            torch.manual_seed(s)
            cifar_adapt.run_cell(d, keys, source, new, a.epochs, s)
            torch.manual_seed(s)
            cifar_adapt_v13.run_cell(d, keys, source, new, a.epochs, s)
            for frac in cifar_adapt.BUDGETS:
                r = dict(keys, method="adalora", budget_frac=frac, **run_adalora(source, d, frac, a.epochs, s))
                new.append(r)
                print({k: v for k, v in r.items() if "plan" not in k}, flush=True)
            for r in new:
                r["cell_seconds"] = time.time() - c0
            rows += new
            pd.DataFrame(rows).to_csv(fname, index=False)
    meta = dict(wall_seconds=time.time() - t0, epochs=a.epochs, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                snr_db=SNR_DB, noises=noises, budgets=cifar_adapt.BUDGETS, lr_adapt=cifar_adapt.LR_ADAPT,
                lr_full=cifar_adapt.LR_FULL, protocol_version=1.5)
    (out / f"meta_snr{int(SNR_DB)}_n{a.n_loc}.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
