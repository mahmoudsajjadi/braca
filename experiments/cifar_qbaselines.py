"""Protocol amendment 1.12: the validation-selected split and magnitude pruning with LoRA with a q-bit frozen base.

Answers whether BRaCA's quantized base (amendment 1.9) wins only because its competitors stored fp32 values. Both
baselines are the code paths of cifar_budget5.py / cifar_adapt.py with one change, the storage precision of the base:
  validation_ratio_q{q}      uniform rank across layers, adapter share rho in {0, 1/8, 1/4, 1/2} chosen on validation
                             accuracy; base units cost ceil(q(m+n)/8)+8 bytes, a dense q-bit base ceil(qmn/8)+4m
                             (qbraca.uniform_allocation_quant), base factors fake-quantized as BRaCA's.
  magnitude_q{q}_lora_r4     fp32 rank-4 LoRA in every layer; each layer's base allotment is its base bytes in the
                             q-bit compress-then-adapt plan (qbraca.sequential_allocation_quant, the analogue of the
                             fp32 baseline's per-layer allotment); the largest-magnitude entries that fit are kept,
                             charged q-bit packed values + indices (cheapest of CSR/COO/bitmap, narrowest index) + one
                             fp32 scale per row (qbraca.sparse_bytes_q), and fake-quantized per row.
Base gains are those of the fp32 baselines (input power x squared singular values, protocol 1.2); they need no pilot
fits. Same cells, indices, seeds, epochs, lr grid, BN recalibration, validation-only selection and byte caps.
Results: results/cifar/qbase/runs_sev5_n1000.csv, meta_sev5_n1000.json.
Usage: python experiments/cifar_qbaselines.py --bits 4 --fracs 0.05,0.08,0.1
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
from braca import allocation, qbraca  # noqa: E402
from cifar_adapt import (B, DEV, DOMAIN, LR_ADAPT, RATIOS, build, conv_names, dense_conv_values, fit_lr, fixed_values, get,  # noqa: E402
                         input_energy, recalibrate_bn, select_lr, summarize_plan)
from cifar_common import CACHE, CORRUPTIONS, load_cifar10c, resnet18_cifar  # noqa: E402


def base_specs(source, d):
    """Protocol-1.2 base gains s_l * sigma_i(W_l)^2 (identical to cifar_adapt.specs_with_probes, without the probes)."""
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


def lowrank_q_bytes(source, plan, q):
    tot = fixed_values(source) * B
    for name, (k, r, dense) in plan.items():
        w = get(source, name).weight
        tot += qbraca.layer_bytes(w.shape[0], w[0].numel(), k, r, dense, q)
    return tot


def lowrank_q_build(source, plan, q):
    m = build(source, plan)
    with torch.no_grad():
        for name, (k, r, dense) in plan.items():
            qbraca.quantize_factors_(get(m, name), q, dense)
    return m


def sparse_q_bytes(source, plan, nnz, q):
    tot = fixed_values(source) * B
    for name, (k, r, dense) in plan.items():
        w = get(source, name).weight
        mo, ni = w.shape[0], w[0].numel()
        tot += qbraca.sparse_bytes_q(mo, ni, nnz[name], q) + (mo + ni) * r * B
    return tot


def sparse_q_build(source, plan, nnz, q):
    m = build(source, plan, "sparse", nnz)
    with torch.no_grad():
        for name in plan:
            qbraca.quantize_sparse_(get(m, name), q)
    return m


def run_budget(source, d, specs, frac, q, epochs):
    """Both quantized baselines at one budget; returns result rows (without the cell keys)."""
    out = []
    budget = int(frac * dense_conv_values(source) * B) + fixed_values(source) * B
    alloc = budget - fixed_values(source) * B
    # validation-selected split, q-bit base
    vbest = None
    selection_start = time.time()
    for rho in RATIOS:
        pu, used = qbraca.uniform_allocation_quant(specs, alloc, rho, q)
        nb = lowrank_q_bytes(source, pu, q)
        assert nb <= budget and nb == used + fixed_values(source) * B
        candidate_start = time.time()
        model, val, lr = fit_lr(lambda: lowrank_q_build(source, pu, q), d, LR_ADAPT, epochs)
        if vbest is None or val > vbest[0]:
            vbest = (val, model, pu, rho, nb, lr, time.time() - candidate_start)
    val, model, plan, rho, nbytes, lr, train_seconds = vbest
    selection_seconds = time.time() - selection_start
    out.append(dict(method=f"validation_ratio_q{q}", budget_frac=frac, budget_bytes=budget, bytes=int(nbytes), bits=q,
                    selected_ratio=rho, val_acc=val, test_acc=DOMAIN["accuracy"](model, d["xte"], d["yte"]),
                    lr=lr, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    train_seconds=train_seconds, selection_seconds=selection_seconds, **summarize_plan(plan)))
    del model, vbest
    # magnitude pruning with rank-4 LoRA, q-bit kept values
    pseq, _ = qbraca.sequential_allocation_quant(specs, alloc, 4, q)
    nnz = {}
    for sp in specs:
        k, r, dense = pseq[sp.name]
        nnz[sp.name] = qbraca.max_nnz_q(sp.m, sp.n, qbraca.base_bytes_q(sp.m, sp.n, k, dense, q), q)
    nb = sparse_q_bytes(source, pseq, nnz, q)
    assert nb <= budget
    res = select_lr(lambda: sparse_q_build(source, pseq, nnz, q), d, LR_ADAPT, epochs)
    dens = sum(nnz.values()) / dense_conv_values(source)
    out.append(dict(method=f"magnitude_q{q}_lora_r4", budget_frac=frac, budget_bytes=budget, bytes=int(nb), bits=q,
                    kept_fraction=dens, nnz=json.dumps(nnz), **res, **summarize_plan(pseq)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--fracs", default="0.05,0.08,0.1")
    ap.add_argument("--protocol", default="1.12")
    ap.add_argument("--tag", default="qbase")
    ap.add_argument("--corruptions", default="all")
    a = ap.parse_args()
    q = a.bits
    fracs = [float(x) for x in a.fracs.split(",")]
    corrs = CORRUPTIONS if a.corruptions == "all" else a.corruptions.split(",")
    epochs, n_loc = 20, 1000
    source = resnet18_cifar()
    source.load_state_dict(torch.load(CACHE / "checkpoints" / "resnet18_cifar10_seed0.pt", map_location="cpu", weights_only=True))
    source.eval()
    out = ROOT / "results" / "cifar" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    fname = out / f"runs_sev5_n{n_loc}.csv"
    rows = pd.read_csv(fname).to_dict("records") if fname.exists() else []
    done = {(r["corruption"], int(r["seed"]), round(float(r["budget_frac"]), 3)) for r in rows if r["method"].startswith("magnitude")}
    caps = {f: int(f * dense_conv_values(source) * B) + fixed_values(source) * B for f in fracs}
    lo, hi = map(int, a.seeds.split("-"))
    t0 = time.time()
    for s in range(lo, hi + 1):
        for c in corrs:
            todo = [f for f in fracs if (c, s, round(f, 3)) not in done]
            if not todo:
                continue
            torch.manual_seed(s)
            x, y = load_cifar10c(c, 5, DEV)
            g = torch.Generator().manual_seed(s)
            pool = torch.randperm(5000, generator=g)[:n_loc].to(DEV)
            d = dict(xtr=x[pool], ytr=y[pool], xva=x[5000:6000], yva=y[5000:6000], xte=x[6000:10000], yte=y[6000:10000])
            del x, y
            specs = base_specs(source, d)
            for frac in todo:
                for r in run_budget(source, d, specs, frac, q, epochs):
                    r = dict(corruption=c, severity=5, n_loc=n_loc, seed=s, **r)
                    rows.append(r)
                    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("plan", "nnz")}, flush=True)
                pd.DataFrame(rows).to_csv(fname, index=False)
            del d
            torch.cuda.empty_cache()
    meta = dict(wall_seconds_this_invocation=time.time() - t0, epochs=epochs, torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0), bits=q, fracs=fracs, n_loc=n_loc, ratios=RATIOS, lr_adapt=LR_ADAPT,
                budget_bytes_by_frac={str(f): v for f, v in caps.items()}, protocol_version=a.protocol)
    (out / f"meta_sev5_n{n_loc}.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
