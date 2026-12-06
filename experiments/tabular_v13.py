"""Protocol amendment 1.3 on the tabular benchmark: activation-aware BRaCA (braca_wrel), paired with the main run.

Same partitions, source models, probes (CPU, deterministic) and training as tabular.py; results in
results/tabular/v13/runs.csv keyed by (dataset, n_loc, noise, budget_frac, seed).
Usage: python experiments/tabular_v13.py [--workers 6]
"""
from __future__ import annotations

import argparse
import copy
import os
import pathlib
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from braca import allocation, recovery  # noqa: E402
from tabular import (B, PROTO, adapt_select, auc_of, build, conditions, fixed_values, make_partition, model_bytes,  # noqa: E402
                     plan_from, train_source)

torch.set_num_threads(1)


def sqrtm_psd(C, eps=1e-6):
    w, V = np.linalg.eigh(C + eps * np.trace(C) / len(C) * np.eye(len(C)))
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def run_cell(args):
    dataset, n_loc_spec, noise, seed = args
    d = make_partition(dataset, seed, noise)
    n_loc = d["sizes"]["pool"] if n_loc_spec == "all" else int(n_loc_spec)
    source = train_source(d, seed)
    Xtr, ytr = d["pool"][0][:n_loc], d["pool"][1][:n_loc]
    with torch.no_grad():
        inputs = {"fc1": Xtr.double().numpy(), "fc2": torch.relu(source.fc1(Xtr)).double().numpy()}
    half = n_loc // 2
    deltas = []
    for idx in (slice(0, half), slice(half, n_loc)):  # identical to tabular.layer_specs
        torch.manual_seed(seed)
        m = copy.deepcopy(source)
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        for _ in range(100):
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(m(Xtr[idx]), ytr[idx]).backward()
            opt.step()
        deltas.append({n: (getattr(m, n).weight - getattr(source, n).weight).detach().double().numpy() for n in ("fc1", "fc2")})
    specs = []
    for n in ("fc1", "fc2"):
        W = getattr(source, n).weight.detach().double().numpy()
        S = sqrtm_psd(inputs[n].T @ inputs[n] / len(inputs[n]))
        WS = W @ S
        tot = float(np.sum(WS ** 2))
        base = np.linalg.svd(WS, compute_uv=False) ** 2 / tot
        dbar = (deltas[0][n] + deltas[1][n]) / 2 @ S
        nz = (deltas[0][n] - deltas[1][n]) / 2 @ S
        specs.append(allocation.LayerSpec(n, W.shape[0], W.shape[1], base,
                                          recovery.sure_adapter_gains(dbar, float(np.mean(nz ** 2)), 1.0 / tot), min_base_rank=1))
    dense_vals = sum(p.numel() for p in source.parameters())
    rows = []
    for frac in PROTO["budgets_fraction_of_dense_weight_bytes"]:
        alloc = int(frac * dense_vals * B) - fixed_values(source) * B
        key = dict(dataset=dataset, n_loc=n_loc, noise=noise, seed=seed, budget_frac=frac)
        p0 = plan_from(allocation.base_only_greedy(specs, alloc))
        m0 = build(source, p0, seed)
        rows.append(dict(key, method="zero_shot_compressed_wrel", bytes=model_bytes(source, p0),
                         val_auc=auc_of(m0, *d["val"]), test_auc=auc_of(m0, *d["test"])))
        pb = plan_from(allocation.greedy_allocate(specs, alloc))
        rows.append(dict(key, method="braca_wrel", bytes=model_bytes(source, pb), **adapt_select(source, pb, d, n_loc, seed),
                         fc1_k=pb["fc1"][0], fc1_r=pb["fc1"][1], fc2_k=pb["fc2"][0], fc2_r=pb["fc2"][1]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    jobs = [(ds, n, z, s) for (ds, n, z) in conditions() for s in range(10)]
    from multiprocessing import Pool

    with Pool(a.workers) as pool:
        rows = [r for res in pool.imap_unordered(run_cell, jobs) for r in res]
    out = HERE.parent / "results" / "tabular" / "v13"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    print("done", len(rows))


if __name__ == "__main__":
    main()
