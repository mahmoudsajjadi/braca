"""Standalone diagnostic (not part of the paper protocol): BRaCA with quantized base factors.

Question: does storing BRaCA's low-rank base factors at 8 or 4 bits (fp32 LoRA adapters) beat fp32 BRaCA and the
dense quantized base + LoRA baseline under the same byte caps?

Byte accounting (same cap as the paper: int(frac * dense_conv_values * 4) + fixed_values * 4):
  fixed layers (conv1, fc, BN)                fp32, as in the paper
  low-rank base unit of layer (m x n)         ceil((m + n) * q / 8) + 8 bytes  (int-q entries of one column of U and
                                              one row of V, plus one fp32 scale for each)
  dense base of a layer (allocator option)    ceil(m * n * q / 8) + 4 * m bytes (per-row fp32 scales), as the
                                              quant_then_lora_r4 baseline
  adapter unit                                (m + n) * 4 bytes (fp32 LoRA, as every method in the paper)
The allocation reruns BRaCA's greedy gain-per-byte rule with these costs on the unchanged BRaCA gains
(experiments/cifar_adapt_v13.wrel_specs), so cheaper base units can buy more rank. Base factors are fake-quantized
(symmetric round-to-nearest, quantize-dequantize), the same scheme as the quantized baseline.

Cells: seed 0, the 5 corruptions, severity 5, 1,000 local images (same indices as the paper). Budgets 8, 10, 12.5, 20%.
Also reruns fp32 BRaCA in this process as a harness check. Reference numbers for fp32 BRaCA and dense quantized +
LoRA (seed 0) are read from the paper's result files (v13, main, b08, b125); nothing there is modified.
Usage: python results/cifar/quantized_braca_diag/run_diag.py
"""
from __future__ import annotations

import heapq
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch

OUT = pathlib.Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
from braca import allocation  # noqa: E402
from braca.adapters import BudgetedConv2d, quantize_rows  # noqa: E402
import cifar_adapt_v13  # noqa: E402
from cifar_adapt import (B, DEV, LR_ADAPT, build, conv_names, dense_conv_values, fixed_values, get,  # noqa: E402
                         plan_of, select_lr, storage_bytes)
from cifar_common import CACHE, CORRUPTIONS, load_cifar10c, resnet18_cifar  # noqa: E402

FRACS = [0.08, 0.10, 0.125, 0.20]
QBITS = [8, 4]
SEED = 0
CSV = OUT / "runs_diag_seed0.csv"


def base_unit_bytes(L, q):
    return -(-(L.m + L.n) * q // 8) + 8


def dense_bytes(L, q):
    return -(-(L.m * L.n * q) // 8) + 4 * L.m


def greedy_q(layers, budget, q):
    """allocation.greedy_allocate with separate base (int-q) and adapter (fp32) unit costs; ties toward the base."""
    state = {L.name: [L.min_base_rank, 0, False] for L in layers}
    used = sum(base_unit_bytes(L, q) * L.min_base_rank for L in layers)
    assert used <= budget
    heap = []

    def push(L):
        k, r, dense = state[L.name]
        cb, ca = base_unit_bytes(L, q), (L.m + L.n) * B
        if not dense and k < L.k_cap:
            heapq.heappush(heap, (-(L.base_gains[k] / cb), 0, L.name, "base"))
        elif not dense and k < len(L.base_gains):
            extra = dense_bytes(L, q) - cb * k
            heapq.heappush(heap, (-(float(np.sum(L.base_gains[k:])) / max(extra, 1)), 0, L.name, "dense"))
        if r < len(L.adapter_gains) and L.adapter_gains[r] > 0:
            heapq.heappush(heap, (-(L.adapter_gains[r] / ca), 1, L.name, "adapter"))

    by = {L.name: L for L in layers}
    for L in layers:
        push(L)
    while heap:
        _, _, name, kind = heapq.heappop(heap)
        L = by[name]
        k, r, dense = state[name]
        if kind == "base" and (dense or k >= L.k_cap):
            continue
        if kind == "adapter" and r >= len(L.adapter_gains):
            continue
        if kind == "dense" and dense:
            continue
        cost = {"base": base_unit_bytes(L, q), "adapter": (L.m + L.n) * B, "dense": dense_bytes(L, q) - base_unit_bytes(L, q) * k}[kind]
        if used + cost > budget:
            continue
        if kind == "base":
            state[name][0] += 1
        elif kind == "adapter":
            state[name][1] += 1
        else:
            state[name][0], state[name][2] = 0, True
        used += cost
        heap = [h for h in heap if h[2] != name]
        heapq.heapify(heap)
        push(L)
    return {n: tuple(s) for n, s in state.items()}, used


def q_storage(source, plan, q):
    tot = fixed_values(source) * B
    for name, (k, r, dense) in plan.items():
        w = get(source, name).weight
        mo, ni = w.shape[0], w[0].numel()
        L = allocation.LayerSpec(name, mo, ni, np.zeros(1))
        tot += dense_bytes(L, q) if dense else base_unit_bytes(L, q) * k
        tot += (mo + ni) * r * B
    return tot


def q_build(source, plan, q):
    """fp32 BRaCA model for the plan, then fake-quantize the frozen base: U per column (rank component), V per row,
    dense bases per output row."""
    m = build(source, plan)
    with torch.no_grad():
        for name, (k, r, dense) in plan.items():
            mod = get(m, name)
            assert isinstance(mod, BudgetedConv2d)
            if dense:
                mod.Wd.copy_(quantize_rows(mod.Wd.view(mod.m, -1), q).view_as(mod.Wd))
            elif k > 0:
                U = mod.U.view(mod.m, k)
                mod.U.copy_(quantize_rows(U.T.contiguous(), q).T.contiguous().view_as(mod.U))
                mod.V.copy_(quantize_rows(mod.V.view(k, -1), q).view_as(mod.V))
    return m


def reference(source_rows):
    """Seed-0 fp32 BRaCA and dense quantized + LoRA from the paper's result files (read only)."""
    res = ROOT / "results" / "cifar"
    out = []
    for f, fr in ((res / "v13" / "runs_sev5_n1000.csv", None), (res / "main" / "runs_sev5_n1000.csv", None),
                  (res / "b08" / "runs_sev5_n1000.csv", 0.08), (res / "b125" / "runs_sev5_n1000.csv", 0.125)):
        d = pd.read_csv(f)
        d = d[(d.seed == SEED) & d.method.isin(["braca_wrel", "quant_then_lora_r4"])]
        out.append(d[["corruption", "method", "budget_frac", "test_acc", "val_acc", "bytes"] + (["bits"] if "bits" in d else [])])
    ref = pd.concat(out)
    ref = ref[ref.budget_frac.round(3).isin([round(f, 3) for f in FRACS])]
    return ref


def main():
    source = resnet18_cifar()
    source.load_state_dict(torch.load(CACHE / "checkpoints" / "resnet18_cifar10_seed0.pt", map_location="cpu", weights_only=True))
    source.eval()
    epochs = 20
    rows = pd.read_csv(CSV).to_dict("records") if CSV.exists() else []
    done = {r["corruption"] for r in rows if r["method"] == "braca_q4" and r["budget_frac"] == FRACS[-1]}
    t0 = time.time()
    for c in CORRUPTIONS:
        if c in done:
            continue
        torch.manual_seed(SEED)
        x, y = load_cifar10c(c, 5, DEV)
        g = torch.Generator().manual_seed(SEED)
        pool = torch.randperm(5000, generator=g)[:1000].to(DEV)
        d = dict(xtr=x[pool], ytr=y[pool], xva=x[5000:6000], yva=y[5000:6000], xte=x[6000:10000], yte=y[6000:10000])
        specs, _ = cifar_adapt_v13.wrel_specs(source, d, epochs, SEED)
        for frac in FRACS:
            budget = int(frac * dense_conv_values(source) * B) + fixed_values(source) * B
            alloc = budget - fixed_values(source) * B

            def rec(method, res, nbytes, plan, extra=None):
                assert nbytes <= budget, (method, frac, nbytes, budget)
                r = dict(corruption=c, severity=5, n_loc=1000, seed=SEED, method=method, budget_frac=frac,
                         budget_bytes=budget, bytes=int(nbytes), sum_k=int(sum(v[0] for v in plan.values())),
                         sum_r=int(sum(v[1] for v in plan.values())), n_dense=int(sum(v[2] for v in plan.values())),
                         plan=json.dumps(plan), **res, **(extra or {}))
                rows.append(r)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "plan"}, flush=True)
                pd.DataFrame(rows).to_csv(CSV, index=False)

            pb = plan_of(allocation.greedy_allocate(specs, alloc))
            rec("braca_fp32_rerun", select_lr(lambda: build(source, pb), d, LR_ADAPT, epochs), storage_bytes(source, pb), pb)
            for q in QBITS:
                pq, _ = greedy_q(specs, alloc, q)
                rec(f"braca_q{q}", select_lr(lambda: q_build(source, pq, q), d, LR_ADAPT, epochs), q_storage(source, pq, q), pq,
                    {"bits": q})
        del x, y, d
        torch.cuda.empty_cache()
    (OUT / "meta_diag_seed0.json").write_text(json.dumps(dict(
        wall_seconds_this_invocation=time.time() - t0, fracs=FRACS, qbits=QBITS, seed=SEED, epochs=epochs, lr_adapt=LR_ADAPT,
        torch=torch.__version__, gpu=torch.cuda.get_device_name(0), note="diagnostic only; not part of the paper protocol"), indent=1))
    summarize()


def summarize():
    d = pd.read_csv(CSV)
    ref = reference(None)
    ref = ref.assign(method=ref.method.map({"braca_wrel": "braca_fp32_paper", "quant_then_lora_r4": "quant_lora_paper"}))
    allr = pd.concat([d, ref], ignore_index=True)
    allr["budget_frac"] = allr.budget_frac.round(3)
    order = ["braca_q8", "braca_q4", "braca_fp32_rerun", "braca_fp32_paper", "quant_lora_paper"]
    acc = allr.pivot_table(index="method", columns="budget_frac", values="test_acc", aggfunc="mean").reindex(order) * 100
    n = allr.pivot_table(index="method", columns="budget_frac", values="test_acc", aggfunc="count").reindex(order)
    mib = allr.pivot_table(index="method", columns="budget_frac", values="bytes", aggfunc="mean").reindex(order) / 2 ** 20
    acc.to_csv(OUT / "summary_test_acc.csv")
    print("\nMean test accuracy (%), seed 0, 5 corruptions (cells per entry in brackets)")
    print(acc.round(1).astype(str).where(n.isna(), acc.round(1).astype(str) + " [" + n.fillna(0).astype(int).astype(str) + "]").to_string())
    print("\nMean stored MiB")
    print(mib.round(2).to_string())
    for q in QBITS:
        for other in ("braca_fp32_rerun", "braca_fp32_paper", "quant_lora_paper"):
            a = allr[allr.method == f"braca_q{q}"].set_index(["corruption", "budget_frac"]).test_acc
            b = allr[allr.method == other].set_index(["corruption", "budget_frac"]).test_acc
            j = (a - b).dropna() * 100
            if len(j):
                g = j.groupby(level=1)
                print(f"braca_q{q} - {other}: " + ", ".join(f"{f:g}: {m:+.1f} ({(x > 0).sum()}/{len(x)} cells up)"
                                                         for f, m, x in ((f, x.mean(), x) for f, x in g)))
    bits = allr[allr.method == "quant_lora_paper"].groupby("budget_frac")["bits"].first() if "bits" in allr else None
    if bits is not None:
        print("\nDense quantized + LoRA bits by budget:", bits.to_dict())
    plans = d.groupby(["method", "budget_frac"])[["sum_k", "sum_r", "n_dense"]].mean().round(1)
    print("\nMean plan (total base rank, total adapter rank, layers stored dense):")
    print(plans.to_string())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarize()
    else:
        main()
