"""CIFAR-10 -> CIFAR-10-C adaptation of a ResNet-18 under a total storage budget (protocol section `cifar`).

Compressible: every conv except the stem (incl. 1x1 downsample convs). Fixed and charged to every budgeted
method: stem conv (frozen), all BatchNorm parameters and running statistics, and the fc layer (trainable).
BatchNorm statistics of every model (including zero-shot compressed) are recalibrated on the unlabeled
local training images before adaptation. Selection (lr, split ratio, rank) uses the validation indices only.

Usage: python experiments/cifar_adapt.py --corruptions all --severity 5 --n_loc 1000 --seeds 0-2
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
from braca import allocation, memory, recovery  # noqa: E402
from braca.adapters import BudgetedConv2d  # noqa: E402
from cifar_common import CACHE, CORRUPTIONS, accuracy, augment, load_cifar10c, norm, resnet18_cifar  # noqa: E402

DEV = "cuda"
B = 4
BUDGETS = [0.1, 0.2, 0.35]
RATIOS = [0.0, 0.125, 0.25, 0.5]
LR_ADAPT = [3e-4, 1e-3]
LR_FULL = [1e-4, 3e-4]

# Data-domain hooks (CIFAR by default). Other benchmarks (speech) swap these with set_domain(); the training,
# selection and allocation code is shared unchanged.
DOMAIN = {"norm": norm, "train_prep": lambda xb: norm(augment(xb).to(torch.uint8)), "accuracy": accuracy}


def set_domain(norm_fn, train_prep, accuracy_fn):
    DOMAIN.update(norm=norm_fn, train_prep=train_prep, accuracy=accuracy_fn)


def conv_names(model):
    return [n for n, m in model.named_modules() if isinstance(m, nn.Conv2d) and n != "conv1"]


def get(model, name):
    for p in name.split("."):
        model = getattr(model, p)
    return model


def set_(model, name, mod):
    parts = name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], mod)


def fixed_values(model):
    if hasattr(model, "fixed_values"):  # models that declare their own fixed storage (experiments/vit_common.py)
        return model.fixed_values()
    v = model.conv1.weight.numel() + model.fc.weight.numel() + model.fc.bias.numel()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            v += 4 * m.num_features
    return v


def dense_conv_values(model):
    return sum(get(model, n).weight.numel() for n in conv_names(model))


@torch.no_grad()
def recalibrate_bn(model, x):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
    model.train()
    for i in range(0, len(x), 250):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(DOMAIN["norm"](x[i:i + 250]))
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.1
    model.eval()


def build(source, plan, mode="lowrank", nnz=None, bits=8, seed=0):
    """mode: lowrank | lowrank_trainable | lowrank_random | sparse | quant."""
    m = copy.deepcopy(source)
    for p in m.parameters():
        p.requires_grad_(False)
    for name, (k, r, dense) in plan.items():
        conv = get(m, name)
        if mode == "sparse":
            mod = BudgetedConv2d(conv, "sparse", r=r, base_nnz=nnz[name])
        elif mode == "quant":
            mod = BudgetedConv2d(conv, "quant", r=r, bits=bits)
        else:
            mod = BudgetedConv2d(conv, "dense" if dense else mode, k=k, r=r, seed=seed)
        set_(m, name, mod)
    for mod in m.modules():
        if isinstance(mod, (nn.BatchNorm2d, nn.LayerNorm)):  # normalization layers train with the head (no LayerNorm in ResNet-18)
            for p in mod.parameters():
                p.requires_grad_(True)
    for p in m.fc.parameters():
        p.requires_grad_(True)
    return m.to(DEV)


def storage_bytes(source, plan, mode="lowrank", nnz=None, bits=8):
    tot = fixed_values(source) * B
    for name, (k, r, dense) in plan.items():
        w = get(source, name).weight
        mo, ni = w.shape[0], w[0].numel()
        if mode == "sparse":
            tot += memory.sparse_bytes(mo, ni, nnz[name]).total
        elif mode == "quant":
            tot += -(-mo * ni * bits // 8) + 4 * mo
        else:
            tot += (mo * ni if dense else (mo + ni) * k) * B
        tot += (mo + ni) * r * B
    return tot


def train(model, xtr, ytr, xva, yva, lr, epochs, bs=128):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    steps = epochs * math.ceil(len(xtr) / bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    lossf = nn.CrossEntropyLoss()
    best, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=DEV)
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(DOMAIN["train_prep"](xtr[idx])), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        acc = DOMAIN["accuracy"](model, xva, yva)
        if acc > best:
            best, best_state = acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best


def fit_lr(make, d, lrs, epochs):
    """Return the checkpoint, score and learning rate selected solely on validation."""
    best = None
    for lr in lrs:
        m = make()
        recalibrate_bn(m, d["xtr"])
        m, v = train(m, d["xtr"], d["ytr"], d["xva"], d["yva"], lr, epochs)
        if best is None or v > best[1]:
            best = (m, v, lr)
    return best


def select_lr(make, d, lrs, epochs):
    t0 = time.time()
    m, v, lr = fit_lr(make, d, lrs, epochs)
    return dict(val_acc=v, test_acc=DOMAIN["accuracy"](m, d["xte"], d["yte"]), lr=lr,
                trainable=sum(p.numel() for p in m.parameters() if p.requires_grad), train_seconds=time.time() - t0)


def input_energy(model, names, x):
    """Mean squared input activation per coordinate for each conv (hooks on the dense model)."""
    acc = {n: [0.0, 0] for n in names}
    hooks = []
    for n in names:
        def h(mod, inp, out, n=n):
            acc[n][0] += float((inp[0].float() ** 2).mean()) * len(inp[0])
            acc[n][1] += len(inp[0])
        hooks.append(get(model, n).register_forward_hook(h))
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x), 250):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(DOMAIN["norm"](x[i:i + 250]))
    for h in hooks:
        h.remove()
    return {n: acc[n][0] / acc[n][1] for n in names}


def specs_with_probes(source, d, epochs, seed):
    names = conv_names(source)
    ref = copy.deepcopy(source).to(DEV)
    recalibrate_bn(ref, d["xtr"])
    s = input_energy(ref, names, d["xtr"])
    half = len(d["xtr"]) // 2
    deltas = []
    t0 = time.time()
    for sl in (slice(0, half), slice(half, None)):
        torch.manual_seed(seed)
        m = copy.deepcopy(ref)
        for p in m.parameters():
            p.requires_grad_(True)
        m, _ = train(m, d["xtr"][sl], d["ytr"][sl], d["xva"], d["yva"], LR_FULL[0], epochs)
        deltas.append({n: (get(m, n).weight - get(ref, n).weight).detach().float().view(get(ref, n).weight.shape[0], -1).cpu().numpy().astype(float) for n in names})
    probe_seconds = time.time() - t0
    specs, specs_sure = [], []
    for n in names:
        W = get(source, n).weight.detach().float().view(get(source, n).weight.shape[0], -1).cpu().numpy().astype(float)
        sv = np.linalg.svd(W, compute_uv=False)
        g = allocation.adapter_gains_from_probes(deltas[0][n], deltas[1][n], weight=s[n])
        specs.append(allocation.LayerSpec(n, W.shape[0], W.shape[1], s[n] * sv ** 2, g["gains"], min_base_rank=1))
        dbar = (deltas[0][n] + deltas[1][n]) / 2
        sig2 = float(np.mean(((deltas[0][n] - deltas[1][n]) / 2) ** 2))
        specs_sure.append(allocation.LayerSpec(n, W.shape[0], W.shape[1], s[n] * sv ** 2,
                                               recovery.sure_adapter_gains(dbar, sig2, weight=s[n]), min_base_rank=1))
    return specs, probe_seconds, s, specs_sure


def plan_of(a):
    return {n: tuple(v) for n, v in a.ranks.items()}


def summarize_plan(plan):
    ks = [v[0] for v in plan.values()]
    rs = [v[1] for v in plan.values()]
    return dict(sum_k=int(sum(ks)), sum_r=int(sum(rs)), n_dense=int(sum(v[2] for v in plan.values())), plan=json.dumps(plan))


def run(corruption, severity, n_loc, seed, source, out_rows, epochs):
    torch.manual_seed(seed)
    x, y = load_cifar10c(corruption, severity, DEV)
    g = torch.Generator().manual_seed(seed)
    pool = torch.randperm(5000, generator=g)[:n_loc].to(DEV)
    d = dict(xtr=x[pool], ytr=y[pool], xva=x[5000:6000], yva=y[5000:6000], xte=x[6000:10000], yte=y[6000:10000])
    run_cell(d, dict(corruption=corruption, severity=severity, n_loc=n_loc, seed=seed), source, out_rows, epochs, seed)


def run_cell(d, base, source, out_rows, epochs, seed):
    """All protocol-1.2 methods on one cell; d holds xtr/ytr/xva/yva/xte/yte, base the cell keys."""
    accuracy = DOMAIN["accuracy"]
    dense_vals = sum(p.numel() for p in source.parameters()) + 4 * sum(m.num_features for m in source.modules() if isinstance(m, nn.BatchNorm2d))

    def rec(method, frac, res, nbytes, plan=None, extra=None):
        r = dict(base, method=method, budget_frac=frac, bytes=nbytes, **res)
        if plan:
            r.update(summarize_plan(plan))
        if extra:
            r.update(extra)
        out_rows.append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "plan"}, flush=True)

    src = copy.deepcopy(source).to(DEV)
    rec("zero_shot_dense", np.nan, dict(val_acc=accuracy(src, d["xva"], d["yva"]), test_acc=accuracy(src, d["xte"], d["yte"])), dense_vals * B)
    recalibrate_bn(src, d["xtr"])
    rec("bn_recal_dense", np.nan, dict(val_acc=accuracy(src, d["xva"], d["yva"]), test_acc=accuracy(src, d["xte"], d["yte"])), dense_vals * B)

    def make_full():
        m = copy.deepcopy(source).to(DEV)
        for p in m.parameters():
            p.requires_grad_(True)
        return m

    rec("full_ft_dense", np.nan, select_lr(make_full, d, LR_FULL, epochs), dense_vals * B)
    names = conv_names(source)
    plan_lora = {n: (0, 8, True) for n in names}
    rec("lora_dense_r8", np.nan, select_lr(lambda: build(source, plan_lora), d, LR_ADAPT, epochs), storage_bytes(source, plan_lora), plan_lora)

    specs, probe_seconds, energy, specs_sure = specs_with_probes(source, d, epochs, seed)
    total_conv = dense_conv_values(source)
    for frac in BUDGETS:
        budget = int(frac * total_conv * B) + fixed_values(source) * B
        alloc = budget - fixed_values(source) * B
        p0 = plan_of(allocation.base_only_greedy(specs, alloc))
        m0 = build(source, p0)
        recalibrate_bn(m0, d["xtr"])
        rec("zero_shot_compressed", frac, dict(val_acc=accuracy(m0, d["xva"], d["yva"]), test_acc=accuracy(m0, d["xte"], d["yte"])),
            storage_bytes(source, p0), p0)
        pseq = plan_of(allocation.sequential_allocation(specs, alloc, adapter_rank=4))
        rec("svd_then_lora_r4", frac, select_lr(lambda: build(source, pseq), d, LR_ADAPT, epochs), storage_bytes(source, pseq), pseq)
        nnz = {}
        for sp in specs:
            k, r, dense = pseq[sp.name]
            nnz[sp.name] = memory.max_nnz_for_bytes(sp.m, sp.n, (sp.m * sp.n if dense else (sp.m + sp.n) * k) * B)
        rec("magnitude_then_lora_r4", frac, select_lr(lambda: build(source, pseq, "sparse", nnz), d, LR_ADAPT, epochs),
            storage_bytes(source, pseq, "sparse", nnz), pseq)
        vbest = None
        for rho in RATIOS:
            pu = plan_of(allocation.uniform_allocation(specs, alloc, rho))
            res = select_lr(lambda: build(source, pu), d, LR_ADAPT, epochs)
            if rho == 0.5:
                rec("uniform_half", frac, res, storage_bytes(source, pu), pu)
            if vbest is None or res["val_acc"] > vbest[0]["val_acc"]:
                vbest = (res, pu, rho)
        rec("validation_ratio", frac, vbest[0], storage_bytes(source, vbest[1]), vbest[1], {"selected_ratio": vbest[2]})
        pb = plan_of(allocation.greedy_allocate(specs, alloc))
        rec("braca_greedy", frac, select_lr(lambda: build(source, pb), d, LR_ADAPT, epochs), storage_bytes(source, pb), pb,
            {"selection_seconds": probe_seconds})
        ps = plan_of(allocation.greedy_allocate(specs_sure, alloc))
        rec("braca_sure", frac, select_lr(lambda: build(source, ps), d, LR_ADAPT, epochs), storage_bytes(source, ps), ps,
            {"selection_seconds": probe_seconds})
        rec("random_base_control", frac, select_lr(lambda: build(source, ps, "lowrank_random", seed=seed), d, LR_ADAPT, epochs),
            storage_bytes(source, ps), ps)
        rec("trainable_rankK", frac, select_lr(lambda: build(source, p0, "lowrank_trainable"), d, LR_ADAPT, epochs),
            storage_bytes(source, p0), p0)
        lora4 = {n: (0, 4, True) for n in names}
        for bits in (8, 4, 3, 2):
            if storage_bytes(source, lora4, "quant", bits=bits) <= budget:
                rec("quant_then_lora_r4", frac, select_lr(lambda: build(source, lora4, "quant", bits=bits), d, LR_ADAPT, epochs),
                    storage_bytes(source, lora4, "quant", bits=bits), lora4, {"bits": bits})
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruptions", default="all")
    ap.add_argument("--severity", type=int, default=5)
    ap.add_argument("--n_loc", type=int, default=1000)
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--tag", default="main")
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
    done = {(r["corruption"], r["seed"]) for r in rows if r["method"] == "quant_then_lora_r4" and r["budget_frac"] == BUDGETS[-1]}
    t0 = time.time()
    for s in range(lo, hi + 1):
        for c in corrs:
            if (c, s) in done:
                continue
            new = []
            run(c, a.severity, a.n_loc, s, source, new, epochs)
            rows += new
            pd.DataFrame(rows).to_csv(fname, index=False)  # checkpoint after each (corruption, seed)
    meta = dict(wall_seconds=time.time() - t0, epochs=epochs, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                budgets=BUDGETS, ratios=RATIOS, lr_adapt=LR_ADAPT, lr_full=LR_FULL, protocol_version=1.2)
    (out / f"meta_sev{a.severity}_n{a.n_loc}.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
