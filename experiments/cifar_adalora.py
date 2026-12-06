"""Protocol amendment 1.4: AdaLoRA baseline on the CIFAR-10-C cells of the main run (reviewer comment R2-5).

Base: the truncated-SVD plan of svd_then_lora_r4 (energy-greedy base with a rank-4 reserve in every layer),
recomputed from the same recalibrated model and local images. Adapter: AdaLoRA (src/braca/adalora.py) with
r0 = 6 triplets per layer at the start and a final byte budget equal to the rank-4 reserve, so the stored model
never exceeds the budget. Same data indices, seeds, epochs, lr grid, BN recalibration and validation-only
model selection as cifar_adapt.py; only epochs in which the final budget is enforced can be selected.
Results: results/cifar/adalora/, paired with the main run by (corruption, severity, n_loc, seed, budget_frac).
Usage: python experiments/cifar_adalora.py --corruptions all --severity 5 --n_loc 1000 --seeds 0-2
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
from braca import allocation  # noqa: E402
from braca.adalora import AdaLoRAConv2d, ByteRankAllocator, adalora_modules, adapter_values, orth_penalty  # noqa: E402
from cifar_adapt import (B, BUDGETS, DEV, DOMAIN, LR_ADAPT, build, conv_names, dense_conv_values, fixed_values,  # noqa: E402
                         get, input_energy, plan_of, recalibrate_bn, set_, storage_bytes)
from cifar_common import CACHE, CORRUPTIONS, load_cifar10c, resnet18_cifar  # noqa: E402

R0, R_TARGET, ORTH = 6, 4, 0.1
T_INIT, T_FINAL = 0.1, 0.3


def base_specs(source, d):
    """Energy-weighted base gains, identical to the base gains of cifar_adapt.specs_with_probes."""
    names = conv_names(source)
    ref = copy.deepcopy(source).to(DEV)
    recalibrate_bn(ref, d["xtr"])
    s = input_energy(ref, names, d["xtr"])
    specs = []
    for n in names:
        W = get(source, n).weight.detach().float().view(get(source, n).weight.shape[0], -1).cpu().numpy().astype(float)
        sv = np.linalg.svd(W, compute_uv=False)
        specs.append(allocation.LayerSpec(n, W.shape[0], W.shape[1], s[n] * sv ** 2, np.zeros(0), min_base_rank=1))
    return specs


def build_adalora(source, plan, seed):
    base_plan = {n: (k, 0, dense) for n, (k, _, dense) in plan.items()}
    m = build(source, base_plan)
    for i, n in enumerate(plan):
        set_(m, n, AdaLoRAConv2d(get(m, n), get(source, n), R0, seed=seed * 1000 + i).to(DEV))
    return m, base_plan


def train_adalora(model, d, lr, epochs, target_values, bs=128):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    per_epoch = math.ceil(len(d["xtr"]) / bs)
    total = epochs * per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    alloc = ByteRankAllocator(model, target_values, total, int(T_INIT * total), int(T_FINAL * total))
    lossf = nn.CrossEntropyLoss()
    best, best_state, step = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(d["xtr"]), device=DEV)
        final = False
        for i in range(0, len(d["xtr"]), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(DOMAIN["train_prep"](d["xtr"][idx])), d["ytr"][idx])
            loss = loss + ORTH * orth_penalty(model)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            final = alloc.step(step)
        if not final:  # the budget is not yet at its final value; this epoch cannot be selected
            continue
        assert adapter_values(model) <= target_values
        acc = DOMAIN["accuracy"](model, d["xva"], d["yva"])
        if acc > best:
            best, best_state = acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best


def run_adalora(source, d, frac, epochs, seed):
    """One budget of one cell. Returns the result row fields."""
    specs = base_specs(source, d)
    alloc_bytes = int(frac * dense_conv_values(source) * B)
    pseq = plan_of(allocation.sequential_allocation(specs, alloc_bytes, adapter_rank=R_TARGET))
    target_values = sum((sp.m + sp.n) * R_TARGET for sp in specs)
    best, t0 = None, time.time()
    for lr in LR_ADAPT:
        torch.manual_seed(seed)
        m, base_plan = build_adalora(source, pseq, seed)
        recalibrate_bn(m, d["xtr"])
        m, v = train_adalora(m, d, lr, epochs, target_values)
        if best is None or v > best[1]:
            best = (m, v, lr)
    m, v, lr = best
    ranks = {n: mod.kept() for n, mod in zip(pseq, adalora_modules(m))}
    nbytes = storage_bytes(source, base_plan) + adapter_values(m) * B
    plan = {n: (k, ranks[n], dense) for n, (k, _, dense) in base_plan.items()}
    return dict(val_acc=v, test_acc=DOMAIN["accuracy"](m, d["xte"], d["yte"]), lr=lr, bytes=nbytes,
                budget_bytes=alloc_bytes + fixed_values(source) * B,
                trainable=sum(p.numel() for p in m.parameters() if p.requires_grad), train_seconds=time.time() - t0,
                sum_k=int(sum(v[0] for v in plan.values())), sum_r=int(sum(ranks.values())),
                n_dense=int(sum(v[2] for v in plan.values())), plan=json.dumps(plan),
                lora_r4_plan=json.dumps({n: tuple(v) for n, v in pseq.items()}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruptions", default="all")
    ap.add_argument("--severity", type=int, default=5)
    ap.add_argument("--n_loc", type=int, default=1000)
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--tag", default="adalora")
    a = ap.parse_args()
    corrs = CORRUPTIONS if a.corruptions == "all" else a.corruptions.split(",")
    lo, hi = map(int, a.seeds.split("-"))
    epochs = a.epochs or (20 if a.n_loc <= 1000 else 8)
    source = resnet18_cifar()
    source.load_state_dict(torch.load(CACHE / "checkpoints" / "resnet18_cifar10_seed0.pt", map_location="cpu", weights_only=True))
    source.eval()
    out = ROOT / "results" / "cifar" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    fname = out / f"runs_sev{a.severity}_n{a.n_loc}.csv"
    rows = pd.read_csv(fname).to_dict("records") if fname.exists() else []
    done = {(r["corruption"], r["seed"]) for r in rows if r["budget_frac"] == BUDGETS[-1]}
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
            for frac in BUDGETS:
                r = dict(corruption=c, severity=a.severity, n_loc=a.n_loc, seed=s, method="adalora", budget_frac=frac,
                         **run_adalora(source, d, frac, epochs, s))
                rows.append(r)
                print({k: v for k, v in r.items() if "plan" not in k}, flush=True)
            pd.DataFrame(rows).to_csv(fname, index=False)
    meta = dict(wall_seconds=time.time() - t0, epochs=epochs, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                r0=R0, r_target_bytes_equivalent=R_TARGET, orth_weight=ORTH, t_init=T_INIT, t_final=T_FINAL,
                beta=0.85, lr_adapt=LR_ADAPT, protocol_version=1.4)
    (out / f"meta_sev{a.severity}_n{a.n_loc}.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
