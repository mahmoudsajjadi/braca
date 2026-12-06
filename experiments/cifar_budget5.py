"""Protocol amendments 1.6 (5%) and 1.7 (8%, 12.5%): extra storage budgets on the CIFAR-10-C cells of the main run.

Methods (all code paths reused unchanged from cifar_adapt.py, cifar_adapt_v13.py and cifar_adalora.py):
zero_shot_compressed, svd_then_lora_r4, magnitude_then_lora_r4, uniform_half, validation_ratio,
zero_shot_compressed_wrel, braca_wrel, adalora, and quant_then_lora_r4 when a quantized base with a rank-4
adapter fits the cap at 8, 4, 3 or 2 bits (otherwise it is recorded as infeasible in the meta file; no run).
Same data indices, seeds, epochs, lr grid, probes, BN recalibration and validation-only selection; the
budget-independent methods (full fine-tuning, dense LoRA, BN recalibration) are taken from the main run.
Results: results/cifar/<tag>/ (b05, b08, b125), paired with the other runs by (corruption, severity, n_loc, seed, budget_frac).
Usage: python experiments/cifar_budget5.py --frac 0.05 --tag b05 --protocol 1.6 (or --frac 0.08 --tag b08 --protocol 1.7)
"""
from __future__ import annotations

import argparse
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
from braca import allocation, memory  # noqa: E402
import cifar_adalora  # noqa: E402
import cifar_adapt_v13  # noqa: E402
from cifar_adapt import (B, DEV, DOMAIN, LR_ADAPT, RATIOS, build, conv_names, dense_conv_values, fixed_values,  # noqa: E402
                         plan_of, recalibrate_bn, select_lr, specs_with_probes, storage_bytes, summarize_plan)
from cifar_common import CACHE, CORRUPTIONS, load_cifar10c, resnet18_cifar  # noqa: E402

FRAC = 0.05


def quant_feasibility(source):
    names = conv_names(source)
    budget = int(FRAC * dense_conv_values(source) * B) + fixed_values(source) * B
    lora4 = {n: (0, 4, True) for n in names}
    need = {bits: storage_bytes(source, lora4, "quant", bits=bits) for bits in (8, 4, 3, 2)}
    fit = [b for b in (8, 4, 3, 2) if need[b] <= budget]
    return dict(budget_bytes=budget, quant_lora_r4_bytes_by_bits=need, quant_feasible_bits=fit[0] if fit else None)


def run_cell(d, keys, source, rows, epochs, seed):
    accuracy = DOMAIN["accuracy"]
    frac = FRAC

    def rec(method, res, nbytes, plan=None, extra=None):
        r = dict(keys, method=method, budget_frac=frac, bytes=nbytes, **res)
        if plan:
            r.update(summarize_plan(plan))
        if extra:
            r.update(extra)
        rows.append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if "plan" not in k}, flush=True)

    names = conv_names(source)
    specs, probe_seconds, _, _ = specs_with_probes(source, d, epochs, seed)
    budget = int(frac * dense_conv_values(source) * B) + fixed_values(source) * B
    alloc = budget - fixed_values(source) * B
    p0 = plan_of(allocation.base_only_greedy(specs, alloc))
    m0 = build(source, p0)
    recalibrate_bn(m0, d["xtr"])
    rec("zero_shot_compressed", dict(val_acc=accuracy(m0, d["xva"], d["yva"]), test_acc=accuracy(m0, d["xte"], d["yte"])),
        storage_bytes(source, p0), p0)
    pseq = plan_of(allocation.sequential_allocation(specs, alloc, adapter_rank=4))
    rec("svd_then_lora_r4", select_lr(lambda: build(source, pseq), d, LR_ADAPT, epochs), storage_bytes(source, pseq), pseq)
    nnz = {}
    for sp in specs:
        k, r, dense = pseq[sp.name]
        nnz[sp.name] = memory.max_nnz_for_bytes(sp.m, sp.n, (sp.m * sp.n if dense else (sp.m + sp.n) * k) * B)
    rec("magnitude_then_lora_r4", select_lr(lambda: build(source, pseq, "sparse", nnz), d, LR_ADAPT, epochs),
        storage_bytes(source, pseq, "sparse", nnz), pseq)
    vbest = None
    for rho in RATIOS:
        pu = plan_of(allocation.uniform_allocation(specs, alloc, rho))
        res = select_lr(lambda: build(source, pu), d, LR_ADAPT, epochs)
        if rho == 0.5:
            rec("uniform_half", res, storage_bytes(source, pu), pu)
        if vbest is None or res["val_acc"] > vbest[0]["val_acc"]:
            vbest = (res, pu, rho)
    rec("validation_ratio", vbest[0], storage_bytes(source, vbest[1]), vbest[1], {"selected_ratio": vbest[2]})
    lora4 = {n: (0, 4, True) for n in names}
    for bits in (8, 4, 3, 2):
        if storage_bytes(source, lora4, "quant", bits=bits) <= budget:
            rec("quant_then_lora_r4", select_lr(lambda: build(source, lora4, "quant", bits=bits), d, LR_ADAPT, epochs),
                storage_bytes(source, lora4, "quant", bits=bits), lora4, {"bits": bits})
            break
    # activation-aware BRaCA (protocol 1.3 code path)
    wspecs, sel_s = cifar_adapt_v13.wrel_specs(source, d, epochs, seed)
    pw0 = plan_of(allocation.base_only_greedy(wspecs, alloc))
    mw0 = build(source, pw0)
    recalibrate_bn(mw0, d["xtr"])
    rec("zero_shot_compressed_wrel", dict(val_acc=accuracy(mw0, d["xva"], d["yva"]), test_acc=accuracy(mw0, d["xte"], d["yte"])),
        storage_bytes(source, pw0), pw0)
    pb = plan_of(allocation.greedy_allocate(wspecs, alloc))
    rec("braca_wrel", select_lr(lambda: build(source, pb), d, LR_ADAPT, epochs), storage_bytes(source, pb), pb,
        {"selection_seconds": sel_s})
    # AdaLoRA (protocol 1.4 code path); its row carries its own bytes and budget_bytes
    r = cifar_adalora.run_adalora(source, d, frac, epochs, seed)
    rows.append(dict(keys, method="adalora", budget_frac=frac, **r))
    print({k: v for k, v in rows[-1].items() if "plan" not in k}, flush=True)
    for row in rows:
        row.setdefault("budget_bytes", budget)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruptions", default="all")
    ap.add_argument("--severity", type=int, default=5)
    ap.add_argument("--n_loc", type=int, default=1000)
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--tag", default="b05")
    ap.add_argument("--frac", type=float, default=0.05)
    ap.add_argument("--protocol", type=float, default=1.6)
    a = ap.parse_args()
    global FRAC
    FRAC = a.frac
    corrs = CORRUPTIONS if a.corruptions == "all" else a.corruptions.split(",")
    lo, hi = map(int, a.seeds.split("-"))
    epochs = 20 if a.n_loc <= 1000 else 8
    source = resnet18_cifar()
    source.load_state_dict(torch.load(CACHE / "checkpoints" / "resnet18_cifar10_seed0.pt", map_location="cpu", weights_only=True))
    source.eval()
    out = ROOT / "results" / "cifar" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    fname = out / f"runs_sev{a.severity}_n{a.n_loc}.csv"
    rows = pd.read_csv(fname).to_dict("records") if fname.exists() else []
    done = {(r["corruption"], r["seed"]) for r in rows if r["method"] == "adalora"}
    feas = quant_feasibility(source)
    print(feas, flush=True)
    t0 = time.time()
    for s in range(lo, hi + 1):
        for c in corrs:
            if (c, s) in done:
                continue
            torch.manual_seed(s)
            x, y = load_cifar10c(c, a.severity, DEV)
            g = torch.Generator().manual_seed(s)
            pool = torch.randperm(5000, generator=g)[:a.n_loc].to(DEV)
            d = dict(xtr=x[pool], ytr=y[pool], xva=x[5000:6000], yva=y[5000:6000], xte=x[6000:10000], yte=y[6000:10000])
            new = []
            run_cell(d, dict(corruption=c, severity=a.severity, n_loc=a.n_loc, seed=s), source, new, epochs, s)
            rows += new
            pd.DataFrame(rows).to_csv(fname, index=False)
    meta = dict(wall_seconds=time.time() - t0, epochs=epochs, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                budget_frac=FRAC, ratios=RATIOS, lr_adapt=LR_ADAPT, protocol_version=a.protocol, **feas)
    (out / f"meta_sev{a.severity}_n{a.n_loc}.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
