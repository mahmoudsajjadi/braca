"""Tabular shift-adaptation benchmark under a total storage budget (protocol section `tabular`).

Pima: source = Age < 40, target site = Age >= 40 (real covariate and prior shift).
WDBC: target site = 200 records per seed with a seeded per-feature offset; optional label noise on
local train/validation labels only. Every choice is made on target validation AUC; test AUC is
computed once for each selected configuration.

Usage: python experiments/tabular.py [--seeds 0-9] [--workers 4] [--smoke]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from braca import allocation, memory, recovery  # noqa: E402
from braca.adapters import BudgetedLinear  # noqa: E402

torch.set_num_threads(1)
PROTO = yaml.safe_load((ROOT / "configs" / "experimental_protocol.yaml").read_text())["tabular"]
LRS = [1e-3, 3e-3, 1e-2]
B = memory.BYTES["fp32"]


# ------------------------------------------------------------------ data
def load_pima():
    sys.path.insert(0, str(ROOT / "experiments"))
    from braca_data import load_pima as lp  # noqa

    return lp()


def make_partition(dataset, seed, noise=0.0):
    rng = np.random.default_rng(1000 + seed)
    if dataset == "pima":
        X, y = load_pima()
        tgt = X[:, 7] >= 40
        Xs, ys, Xt, yt = X[~tgt], y[~tgt], X[tgt], y[tgt]
    else:
        from sklearn.datasets import load_breast_cancer

        d = load_breast_cancer()
        X, y = d.data, d.target.astype(float)
        idx_t, idx_s = train_test_split(np.arange(len(y)), train_size=200, stratify=y, random_state=1000 + seed)
        Xs, ys, Xt, yt = X[idx_s], y[idx_s], X[idx_t].copy(), y[idx_t]
        shift = rng.normal(0, 1.2, size=X.shape[1])
        Xt = Xt + shift * Xs.std(axis=0)
    Xs_tr, Xs_va, ys_tr, ys_va = train_test_split(Xs, ys, test_size=0.15, stratify=ys, random_state=seed)
    Xt_rest, Xt_te, yt_rest, yt_te = train_test_split(Xt, yt, test_size=0.4, stratify=yt, random_state=seed)
    Xt_pool, Xt_va, yt_pool, yt_va = train_test_split(Xt_rest, yt_rest, test_size=1 / 3, stratify=yt_rest, random_state=seed)
    sc = StandardScaler().fit(Xs_tr)
    f = lambda a: torch.tensor(sc.transform(a), dtype=torch.float32)  # noqa: E731
    order = rng.permutation(len(yt_pool))
    yt_pool_n, yt_va_n = yt_pool.copy(), yt_va.copy()
    if noise > 0:
        flip = rng.random(len(yt_pool)) < noise
        yt_pool_n[flip] = 1 - yt_pool_n[flip]
        flipv = rng.random(len(yt_va)) < noise
        yt_va_n[flipv] = 1 - yt_va_n[flipv]
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    return dict(src_tr=(f(Xs_tr), t(ys_tr)), src_va=(f(Xs_va), t(ys_va)),
                pool=(f(Xt_pool)[order], t(yt_pool_n)[order]), val=(f(Xt_va), t(yt_va_n)), test=(f(Xt_te), t(yt_te)),
                sizes=dict(source=len(ys), target=len(yt), pool=len(yt_pool), val=len(yt_va), test=len(yt_te)))


# ------------------------------------------------------------------ model
class MLP(nn.Module):
    def __init__(self, d_in, h=128):
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(d_in, h), nn.Linear(h, h), nn.Linear(h, 1)

    def forward(self, x):
        return self.fc3(torch.relu(self.fc2(torch.relu(self.fc1(x))))).squeeze(-1)


def auc_of(model, X, y):
    with torch.no_grad():
        s = model(X).numpy()
    if len(np.unique(y.numpy())) < 2:
        return float("nan")
    return float(roc_auc_score(y.numpy(), s))


def train(model, Xtr, ytr, Xva, yva, lr, max_epochs=300, patience=30, wd=0.0, metric="auc", project=None):
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return model, auc_of(model, Xva, yva), 0
    opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, bad, ep = -np.inf, copy.deepcopy(model.state_dict()), 0, 0
    for ep in range(max_epochs):
        model.train()
        opt.zero_grad()
        lossf(model(Xtr), ytr).backward()
        opt.step()
        if project:
            project()
        model.eval()
        if metric == "auc":
            v = auc_of(model, Xva, yva)
        else:
            with torch.no_grad():
                v = -float(lossf(model(Xva), yva))
        if v > best + 1e-6:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, ep + 1


def train_source(d, seed):
    torch.manual_seed(seed)
    m = MLP(d["src_tr"][0].shape[1])
    m, _, _ = train(m, *d["src_tr"], *d["src_va"], lr=1e-3, max_epochs=300, patience=20, wd=1e-4, metric="loss")
    return m


# ------------------------------------------------------------------ budgeted models
def build(source, plan, seed, base_mode="lowrank", base_nnz=None, bits=8):
    """plan: {'fc1': (k, r, dense), 'fc2': (...)}; fc3 dense trainable; biases trainable.
    base_mode: lowrank | lowrank_trainable | lowrank_random | sparse | quant."""
    torch.manual_seed(seed)
    m = copy.deepcopy(source)
    for name in ("fc1", "fc2"):
        lin = getattr(m, name)
        k, r, dense = plan[name]
        if base_mode == "sparse":
            mod = BudgetedLinear(lin.weight, lin.bias, "sparse", r=r, base_nnz=base_nnz[name])
        elif base_mode == "quant":
            mod = BudgetedLinear(lin.weight, lin.bias, "quant", r=r, bits=bits)
        else:
            mod = BudgetedLinear(lin.weight, lin.bias, "dense" if dense else base_mode, k=k, r=r, seed=seed)
        setattr(m, name, mod)
    for p in m.fc3.parameters():
        p.requires_grad_(True)
    return m


def fixed_values(source):
    return source.fc3.weight.numel() + sum(getattr(source, n).bias.numel() for n in ("fc1", "fc2", "fc3"))


def model_bytes(source, plan, base_mode="lowrank", base_nnz=None, bits=8):
    tot = fixed_values(source) * B
    for name in ("fc1", "fc2"):
        mo, ni = getattr(source, name).weight.shape
        k, r, dense = plan[name]
        if base_mode == "sparse":
            tot += memory.sparse_bytes(mo, ni, base_nnz[name]).total
        elif base_mode == "quant":
            tot += -(-mo * ni * bits // 8) + 4 * mo
        else:
            tot += (mo * ni if dense else (mo + ni) * k) * B
        tot += (mo + ni) * r * B
    return tot


def adapt_select(source, plan, d, n_loc, seed, **kw):
    """Train with each lr, select by validation AUC; return metrics of the selected run."""
    Xtr, ytr = d["pool"][0][:n_loc], d["pool"][1][:n_loc]
    best = None
    for lr in LRS:
        m = build(source, plan, seed, **kw)
        proj = None
        m, v, ep = train(m, Xtr, ytr, *d["val"], lr=lr, project=proj)
        if best is None or v > best[1]:
            best = (m, v, lr, ep)
    m, v, lr, ep = best
    return dict(val_auc=v, test_auc=auc_of(m, *d["test"]), lr=lr, epochs=ep,
                trainable=sum(p.numel() for p in m.parameters() if p.requires_grad))


def layer_specs(source, d, n_loc, seed, with_probe):
    """Base gains s_l * sigma_i(W_l)^2; adapter gains from two split-half probe fine-tunes."""
    Xtr = d["pool"][0][:n_loc]
    with torch.no_grad():
        a1 = Xtr
        a2 = torch.relu(source.fc1(Xtr))
    s = {"fc1": float((a1 ** 2).mean()), "fc2": float((a2 ** 2).mean())}
    gains = {}
    if with_probe:
        ytr = d["pool"][1][:n_loc]
        half = n_loc // 2
        deltas = []
        for idx in (slice(0, half), slice(half, n_loc)):
            torch.manual_seed(seed)
            m = copy.deepcopy(source)
            opt = torch.optim.Adam(m.parameters(), lr=3e-3)
            for _ in range(100):
                opt.zero_grad()
                nn.functional.binary_cross_entropy_with_logits(m(Xtr[idx]), ytr[idx]).backward()
                opt.step()
            deltas.append({n: (getattr(m, n).weight - getattr(source, n).weight).detach().numpy().astype(float) for n in ("fc1", "fc2")})
        for n in ("fc1", "fc2"):
            gains[n] = allocation.adapter_gains_from_probes(deltas[0][n], deltas[1][n], weight=s[n])
            dbar = (deltas[0][n] + deltas[1][n]) / 2
            sig2 = float(np.mean(((deltas[0][n] - deltas[1][n]) / 2) ** 2))
            gains[n]["sure_gains"] = recovery.sure_adapter_gains(dbar, sig2, weight=s[n])
            gains[n]["sigma2"] = sig2
    specs, specs_sure = [], []
    for n in ("fc1", "fc2"):
        W = getattr(source, n).weight.detach().numpy().astype(float)
        sv = np.linalg.svd(W, compute_uv=False)
        specs.append(allocation.LayerSpec(n, W.shape[0], W.shape[1], s[n] * sv ** 2,
                                          gains[n]["gains"] if with_probe else np.zeros(0), min_base_rank=1))
        specs_sure.append(allocation.LayerSpec(n, W.shape[0], W.shape[1], s[n] * sv ** 2,
                                               gains[n]["sure_gains"] if with_probe else np.zeros(0), min_base_rank=1))
    return specs, gains, specs_sure


def plan_from(alloc):
    return {n: tuple(v) for n, v in alloc.ranks.items()}


# ------------------------------------------------------------------ one (dataset, condition, seed)
def run_cell(args):
    dataset, n_loc_spec, noise, seed = args
    t0 = time.time()
    d = make_partition(dataset, seed, noise)
    n_loc = d["sizes"]["pool"] if n_loc_spec == "all" else int(n_loc_spec)
    source = train_source(d, seed)
    dense_vals = sum(p.numel() for p in source.parameters())
    rows = []
    base = dict(dataset=dataset, n_loc=n_loc, noise=noise, seed=seed, **{f"size_{k}": v for k, v in d["sizes"].items()})

    def rec(method, budget, res, nbytes, plan=None, extra=None):
        r = dict(base, method=method, budget_frac=budget, bytes=nbytes, **res)
        if plan:
            r.update({f"{n}_k": plan[n][0] for n in plan}, **{f"{n}_r": plan[n][1] for n in plan},
                     **{f"{n}_dense": bool(plan[n][2]) for n in plan})
        if extra:
            r.update(extra)
        rows.append(r)

    # unbudgeted references
    rec("zero_shot_dense", np.nan, dict(val_auc=auc_of(source, *d["val"]), test_auc=auc_of(source, *d["test"])), dense_vals * B)
    best = None
    for lr in LRS:
        torch.manual_seed(seed)
        m = copy.deepcopy(source)
        Xtr, ytr = d["pool"][0][:n_loc], d["pool"][1][:n_loc]
        m, v, ep = train(m, Xtr, ytr, *d["val"], lr=lr)
        if best is None or v > best[1]:
            best = (m, v, lr, ep)
    rec("full_ft_dense", np.nan, dict(val_auc=best[1], test_auc=auc_of(best[0], *d["test"]), lr=best[2], epochs=best[3],
                                       trainable=dense_vals), dense_vals * B)
    best = None
    for r in (1, 2, 4, 8):
        plan = {"fc1": (0, min(r, 8), True), "fc2": (0, r, True)}
        res = adapt_select(source, plan, d, n_loc, seed)
        if best is None or res["val_auc"] > best[0]["val_auc"]:
            best = (res, plan)
    rec("lora_dense", np.nan, best[0], model_bytes(source, best[1]), best[1])

    t_probe = time.time()
    specs, gains, specs_sure = layer_specs(source, d, n_loc, seed, with_probe=True)
    probe_seconds = time.time() - t_probe
    for frac in PROTO["budgets_fraction_of_dense_weight_bytes"]:
        budget = int(frac * dense_vals * B)
        alloc_budget = budget - fixed_values(source) * B
        # compressed zero-shot: all budget to the base, no training
        a0 = allocation.base_only_greedy(specs, alloc_budget)
        p0 = plan_from(a0)
        m0 = build(source, p0, seed)
        rec("zero_shot_compressed", frac, dict(val_auc=auc_of(m0, *d["val"]), test_auc=auc_of(m0, *d["test"])),
            model_bytes(source, p0), p0)
        # sequential SVD -> LoRA r=4 ; magnitude -> LoRA r=4 with the same per-layer base bytes
        try:
            aseq = allocation.sequential_allocation(specs, alloc_budget, adapter_rank=4)
            pseq = plan_from(aseq)
            rec("svd_then_lora_r4", frac, adapt_select(source, pseq, d, n_loc, seed), model_bytes(source, pseq), pseq)
            nnz = {}
            for sp in specs:
                k, r, dense = pseq[sp.name]
                base_bytes = (sp.m * sp.n if dense else (sp.m + sp.n) * k) * B
                nnz[sp.name] = memory.max_nnz_for_bytes(sp.m, sp.n, base_bytes)
            rec("magnitude_then_lora_r4", frac, adapt_select(source, pseq, d, n_loc, seed, base_mode="sparse", base_nnz=nnz),
                model_bytes(source, pseq, "sparse", nnz), pseq, {f"{n}_nnz": v for n, v in nnz.items()})
        except ValueError:
            pass
        # uniform split with fixed ratio, and validation-selected ratio
        val_best = None
        for rho in PROTO["validation_ratio_grid"]:
            au = allocation.uniform_allocation(specs, alloc_budget, rho)
            pu = plan_from(au)
            res = adapt_select(source, pu, d, n_loc, seed)
            if rho == 0.5:
                rec("uniform_half", frac, res, model_bytes(source, pu), pu)
            if val_best is None or res["val_auc"] > val_best[0]["val_auc"]:
                val_best = (res, pu, rho)
        rec("validation_ratio", frac, val_best[0], model_bytes(source, val_best[1]), val_best[1], {"selected_ratio": val_best[2]})
        # BRaCA greedy byte-aware allocation
        ab = allocation.greedy_allocate(specs, alloc_budget)
        pb = plan_from(ab)
        rec("braca_greedy", frac, adapt_select(source, pb, d, n_loc, seed), model_bytes(source, pb), pb,
            {"selection_seconds": probe_seconds, "noise_op_sq_fc2": gains["fc2"]["noise_op_sq"]})
        # BRaCA with risk-aware (SURE) adapter gains
        ps = plan_from(allocation.greedy_allocate(specs_sure, alloc_budget))
        rec("braca_sure", frac, adapt_select(source, ps, d, n_loc, seed), model_bytes(source, ps), ps,
            {"selection_seconds": probe_seconds, "sigma2_fc2": gains["fc2"]["sigma2"]})
        # negative control: same plan, random singular vectors with the pretrained singular values
        rec("random_base_control", frac, adapt_select(source, ps, d, n_loc, seed, base_mode="lowrank_random"),
            model_bytes(source, ps), ps)
        # unrestricted trainable rank-K (all factors trainable, initialised at the truncated SVD), same storage
        rec("trainable_rankK", frac, adapt_select(source, p0, d, n_loc, seed, base_mode="lowrank_trainable"),
            model_bytes(source, p0), p0)
        # quantized dense base (largest bit width that fits) + LoRA r=4
        lora4 = {n: (0, 4, True) for n in ("fc1", "fc2")}
        for bits in (8, 4, 3, 2):
            if model_bytes(source, lora4, "quant", bits=bits) <= budget:
                rec("quant_then_lora_r4", frac, adapt_select(source, lora4, d, n_loc, seed, base_mode="quant", bits=bits),
                    model_bytes(source, lora4, "quant", bits=bits), lora4, {"bits": bits})
                break
    return rows, dict(dataset=dataset, n_loc=n_loc, noise=noise, seed=seed, seconds=time.time() - t0)


def conditions(smoke=False):
    c = [("pima", n, 0.0) for n in ("25", "50", "all")] + [("wdbc", n, z) for z in (0.0, 0.25) for n in ("25", "50")]
    return c[:1] if smoke else c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    jobs = [(ds, n, z, s) for (ds, n, z) in conditions(a.smoke) for s in seeds]
    out = ROOT / "results" / "tabular" / ("smoke" if a.smoke else "main")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from multiprocessing import Pool

    rows, meta = [], []
    with Pool(a.workers) as pool:
        for i, (r_, m_) in enumerate(pool.imap_unordered(run_cell, jobs)):
            rows += r_
            meta.append(m_)
            print(f"{i + 1}/{len(jobs)} {m_} total {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(out / "runs_partial.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    (out / "runs_partial.csv").unlink()
    (out / "run_meta.json").write_text(json.dumps(dict(jobs=meta, wall_seconds=time.time() - t0, torch=torch.__version__,
                                                       numpy=np.__version__, protocol_version=1.2, seeds=seeds), indent=1))


if __name__ == "__main__":
    main()
