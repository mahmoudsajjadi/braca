"""Protocol amendment 1.3: activation-aware BRaCA (braca_wrel) on the same CIFAR-10-C cells as the main run.

Same data indices, seeds, epochs, lr grid, probes and evaluation as cifar_adapt.py; results go to
results/cifar/v13/ and are paired with the main run by (corruption, severity, n_loc, seed, budget_frac).
Usage: python experiments/cifar_adapt_v13.py --corruptions all --severity 5 --n_loc 1000 --seeds 0-2
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
from braca import allocation, recovery  # noqa: E402
from cifar_adapt import (BUDGETS, DEV, DOMAIN, LR_ADAPT, LR_FULL, accuracy, build, conv_names, dense_conv_values,  # noqa: E402
                         fixed_values, get, load_cifar10c, plan_of, recalibrate_bn, select_lr, storage_bytes,
                         summarize_plan, train)
from cifar_common import CACHE, CORRUPTIONS, resnet18_cifar  # noqa: E402
from cifar_gain_dev import patch_covariances, sqrtm_psd  # noqa: E402


def wrel_specs(source, d, epochs, seed):
    names = conv_names(source)
    ref = copy.deepcopy(source).to(DEV)
    recalibrate_bn(ref, d["xtr"])
    C = patch_covariances(ref, names, d["xtr"][:256], prep=DOMAIN["norm"])
    half = len(d["xtr"]) // 2
    deltas = []
    t0 = time.time()
    for sl in (slice(0, half), slice(half, None)):  # identical probes to cifar_adapt.specs_with_probes
        torch.manual_seed(seed)
        m = copy.deepcopy(ref)
        for p in m.parameters():
            p.requires_grad_(True)
        m, _ = train(m, d["xtr"][sl], d["ytr"][sl], d["xva"], d["yva"], LR_FULL[0], epochs)
        deltas.append({n: (get(m, n).weight - get(ref, n).weight).detach().double().view(get(ref, n).weight.shape[0], -1).cpu().numpy() for n in names})
    specs = []
    for n in names:
        W = get(source, n).weight.detach().double().view(get(source, n).weight.shape[0], -1).cpu().numpy()
        S = sqrtm_psd(C[n])
        WS = W @ S
        tot = float(np.sum(WS ** 2))
        base = np.linalg.svd(WS, compute_uv=False) ** 2 / tot
        dbar = (deltas[0][n] + deltas[1][n]) / 2 @ S
        noise = (deltas[0][n] - deltas[1][n]) / 2 @ S
        adapter = recovery.sure_adapter_gains(dbar, float(np.mean(noise ** 2)), weight=1.0 / tot)
        specs.append(allocation.LayerSpec(n, W.shape[0], W.shape[1], base, adapter, min_base_rank=1))
    return specs, time.time() - t0


def run(corruption, severity, n_loc, seed, source, rows, epochs):
    torch.manual_seed(seed)
    x, y = load_cifar10c(corruption, severity, DEV)
    g = torch.Generator().manual_seed(seed)
    pool = torch.randperm(5000, generator=g)[:n_loc].to(DEV)
    d = dict(xtr=x[pool], ytr=y[pool], xva=x[5000:6000], yva=y[5000:6000], xte=x[6000:10000], yte=y[6000:10000])
    run_cell(d, dict(corruption=corruption, severity=severity, n_loc=n_loc, seed=seed), source, rows, epochs, seed)


def run_cell(d, keys, source, rows, epochs, seed):
    accuracy = DOMAIN["accuracy"]
    specs, sel_s = wrel_specs(source, d, epochs, seed)
    for frac in BUDGETS:
        alloc = int(frac * dense_conv_values(source) * 4)
        p0 = plan_of(allocation.base_only_greedy(specs, alloc))
        m0 = build(source, p0)
        recalibrate_bn(m0, d["xtr"])
        rows.append(dict(**keys, method="zero_shot_compressed_wrel",
                         budget_frac=frac, bytes=storage_bytes(source, p0), val_acc=accuracy(m0, d["xva"], d["yva"]),
                         test_acc=accuracy(m0, d["xte"], d["yte"]), **summarize_plan(p0)))
        pb = plan_of(allocation.greedy_allocate(specs, alloc))
        res = select_lr(lambda: build(source, pb), d, LR_ADAPT, epochs)
        rows.append(dict(**keys, method="braca_wrel",
                         budget_frac=frac, bytes=storage_bytes(source, pb), selection_seconds=sel_s, **res, **summarize_plan(pb)))
        print({k: v for k, v in rows[-1].items() if k != "plan"}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruptions", default="all")
    ap.add_argument("--severity", type=int, default=5)
    ap.add_argument("--n_loc", type=int, default=1000)
    ap.add_argument("--seeds", default="0-2")
    a = ap.parse_args()
    corrs = CORRUPTIONS if a.corruptions == "all" else a.corruptions.split(",")
    lo, hi = map(int, a.seeds.split("-"))
    epochs = 20 if a.n_loc <= 1000 else 8
    source = resnet18_cifar()
    source.load_state_dict(torch.load(CACHE / "checkpoints" / "resnet18_cifar10_seed0.pt", map_location="cpu", weights_only=True))
    source.eval()
    out = ROOT / "results" / "cifar" / "v13"
    out.mkdir(parents=True, exist_ok=True)
    fname = out / f"runs_sev{a.severity}_n{a.n_loc}.csv"
    rows = pd.read_csv(fname).to_dict("records") if fname.exists() else []
    done = {(r["corruption"], r["seed"]) for r in rows if r["method"] == "braca_wrel" and r["budget_frac"] == BUDGETS[-1]}
    for s in range(lo, hi + 1):
        for c in corrs:
            if (c, s) in done:
                continue
            new = []
            run(c, a.severity, a.n_loc, s, source, new, epochs)
            rows += new
            pd.DataFrame(rows).to_csv(fname, index=False)
    (out / f"meta_sev{a.severity}_n{a.n_loc}.json").write_text(json.dumps(dict(protocol_version=1.3, epochs=epochs), indent=1))


if __name__ == "__main__":
    main()
