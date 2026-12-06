"""Synthetic matrix-sensing study of the base/adapter budget split (protocol section synthetic_sensing).

For each configuration and seed: draw W0, Delta*, the operator and noise; for each budget K and every
split (k, r=K-k): truncate W0, fit a rank-r adapter by SVP on residual measurements, and record the true
errors and whether the solver satisfied the premise of Theorem A (objective <= comparator objective).
Selection rules (validation, BRaCA merged-spectrum, fixed rules) are evaluated against the oracle-best split.

Usage: python experiments/synthetic.py --suite ofat|phase|smoke [--workers 16]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from braca import allocation, compression, recovery, sensing  # noqa: E402

PROTO = yaml.safe_load((ROOT / "configs" / "experimental_protocol.yaml").read_text())["synthetic_sensing"]


def orth(m, k, rng):
    q, _ = np.linalg.qr(rng.standard_normal((m, k)))
    return q


def base_spectrum(kind, p):
    i = np.arange(1, p + 1)
    if kind == "exp":
        return 10 * 0.92 ** (i - 1)
    if kind == "poly":
        return 10 / i
    if kind == "flat":
        return 10 * (1 - 0.5 * (i - 1) / max(p - 1, 1))
    if kind == "spiked":
        s = np.ones(p)
        s[:4] = [10, 8, 6, 4]
        return s
    raise ValueError(kind)


def draw_problem(cfg, seed):
    rng = np.random.default_rng(10_000 + seed)
    m, n, rstar = cfg["m"], cfg["n"], cfg["rstar"]
    p = min(m, n)
    U0, V0 = orth(m, p, rng), orth(n, p, rng)
    s0 = base_spectrum(cfg["spectrum"], p)
    W0 = (U0 * s0) @ V0.T
    shape = np.array([1.0, 0.8, 0.6][:rstar] + [0.6] * max(0, rstar - 3))
    if cfg["alignment"] == "random":
        Ud, Vd = orth(m, rstar, rng), orth(n, rstar, rng)
    elif cfg["alignment"] == "head":
        Ud, Vd = U0[:, :rstar], V0[:, :rstar]
    elif cfg["alignment"] == "tail":
        Ud, Vd = U0[:, p - rstar:], V0[:, p - rstar:]
    else:
        raise ValueError(cfg["alignment"])
    Delta = cfg["task_strength"] * s0[0] * (Ud * shape) @ Vd.T
    Wstar = W0 + Delta
    N = int(cfg["N_multiple"] * rstar * (m + n))
    dtype = np.float32 if m * n >= 8192 else np.float64
    if cfg["operator"] in ("gaussian", "rademacher"):
        op = sensing.make(cfg["operator"], m, n, N, rng)
        op.M = op.M.astype(dtype)
    else:
        op = sensing.make(cfg["operator"], m, n, N, rng)
    s = cfg["noise_level"] * np.linalg.norm(Delta) / np.sqrt(N)
    y = op(Wstar) + s * rng.standard_normal(N)
    return dict(W0=W0, Delta=Delta, Wstar=Wstar, op=op, y=y, N=N, rng=rng)


def fit_split(op, y, W0, k, r):
    Wk = compression.truncate(W0, k)
    z = y - op(Wk)
    D, obj, its = recovery.rank_constrained_ls(op, z, r, iters=300)
    return Wk, D, z, obj, its


def run_one(args):
    """Wrapper: per-job result file (resumable); failures are recorded, never dropped silently."""
    cfg, seed, budgets, do_select, jobdir = args
    f = pathlib.Path(jobdir) / f"{cfg['id']}__{seed}.json"
    if f.exists():
        d = json.loads(f.read_text())
        return d["rows"], d["sel"], d["meta"]
    try:
        rows, sel, meta = _run_one((cfg, seed, budgets, do_select))
        meta["status"] = "ok"
    except Exception as e:  # recorded as a failed run
        rows, sel, meta = [], [], dict(cfg_id=cfg["id"], seed=seed, status="failed", error=repr(e))
    f.write_text(json.dumps(dict(rows=rows, sel=sel, meta=meta), default=float))
    return rows, sel, meta


def _run_one(args):
    cfg, seed, budgets, do_select = args
    t0 = time.time()
    P = draw_problem(cfg, seed)
    W0, Wstar, Delta, op, y, N = P["W0"], P["Wstar"], P["Delta"], P["op"], P["y"], P["N"]
    rng = np.random.default_rng(20_000 + seed)
    norm_w = np.linalg.norm(Wstar)
    s0 = compression.singular_values(W0)
    rows, sel_rows = [], []
    # validation split of measurements (fixed per seed)
    perm = rng.permutation(N)
    n_val = int(0.2 * N)
    val_idx, fit_idx = perm[:n_val], perm[n_val:]
    op_fit, op_val = op.subset(fit_idx), op.subset(val_idx)
    scale_fit, scale_val = np.sqrt(N / len(fit_idx)), np.sqrt(N / len(val_idx))
    y_fit, y_val = y[fit_idx] * scale_fit, y[val_idx] * scale_val
    # BRaCA pilot: split-half backprojection of the shift relative to the full base
    half = rng.permutation(N)
    h1, h2 = half[: N // 2], half[N // 2:]
    z0 = y - op(W0)
    op1, op2 = op.subset(h1), op.subset(h2)
    D1 = op1.adjoint(z0[h1] * np.sqrt(N / len(h1)))
    D2 = op2.adjoint(z0[h2] * np.sqrt(N / len(h2)))
    pilot = allocation.adapter_gains_from_probes(D1, D2)
    for K in budgets:
        errs, val_res = {}, {}
        for r in range(0, K + 1):
            k = K - r
            Wk, D, z, obj, its = fit_split(op, y, W0, k, r)
            T = Wstar - Wk
            comp = compression.truncate(T, r)
            comp_obj = recovery.objective(op, z, comp)
            err = float(np.linalg.norm(Wk + D - Wstar))
            errs[r] = err
            rows.append(dict(cfg_id=cfg["id"], seed=seed, K=K, k=k, r=r, rel_error=err / norm_w,
                             abs_error=err, task_error=float(np.linalg.norm(D - Delta)),
                             approx_error=compression.tail(T, r),
                             upper_split_invariant=compression.tail(s0, max(K - cfg["rstar"], 0)) if r >= cfg["rstar"] else np.nan,
                             lower_unrestricted=compression.tail(Wstar, K),
                             objective=obj, comparator_objective=comp_obj,
                             premise_holds=bool(obj <= comp_obj + 1e-9 * max(1, comp_obj)), iters=its))
            if do_select:
                Wk_f = compression.truncate(W0, k)
                zf = y_fit - op_fit(Wk_f)
                Df, _, _ = recovery.rank_constrained_ls(op_fit, zf, r, iters=300)
                val_res[r] = float(np.linalg.norm(y_val - op_val(Wk_f + Df)))
        if not do_select:
            continue
        r_oracle = min(errs, key=errs.get)
        k_b, r_b = allocation.merged_spectrum_split(s0, pilot["gains"], K)
        choices = {"oracle_best": r_oracle, "base_only": 0, "adapter_only": K, "half_half": K // 2,
                   "validation": min(val_res, key=val_res.get), "braca": r_b}
        for name, r in choices.items():
            sel_rows.append(dict(cfg_id=cfg["id"], seed=seed, K=K, method=name, r=r, k=K - r,
                                 rel_error=errs[r] / norm_w, regret=(errs[r] - errs[r_oracle]) / errs[r_oracle]))
    return rows, sel_rows, dict(cfg_id=cfg["id"], seed=seed, seconds=time.time() - t0,
                                pilot_noise_op_sq=pilot["noise_op_sq"])


def build_configs(suite):
    d = dict(PROTO["defaults"])
    cfgs = []

    def add(cid, **kw):
        c = dict(d, **kw)
        c["id"] = cid
        cfgs.append(c)

    if suite == "smoke":
        add("default")
        return cfgs, PROTO["budgets_K"], [0, 1, 2], True
    if suite == "ofat":
        add("default")
        for (m, n) in PROTO["one_factor_at_a_time"]["m_n"]:
            add(f"dim_{m}x{n}", m=m, n=n)
        for key in ("spectrum", "operator", "noise_level", "N_multiple", "alignment", "task_strength"):
            for v in PROTO["one_factor_at_a_time"][key]:
                add(f"{key}_{v}", **{key: v})
        return cfgs, PROTO["budgets_K"], list(range(10)), True
    if suite == "phase":
        ph = PROTO["phase_diagram"]
        for g, eta in itertools.product(ph["task_strength"], ph["noise_level"]):
            add(f"phase_g{g}_eta{eta}", task_strength=g, noise_level=eta)
        return cfgs, [ph["K"]], list(range(10)), True
    raise ValueError(suite)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="smoke")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfgs, budgets, seeds, sel = build_configs(a.suite)
    out = pathlib.Path(a.out or ROOT / "results" / "synthetic" / a.suite)
    out.mkdir(parents=True, exist_ok=True)
    jobdir = out / "jobs"
    jobdir.mkdir(parents=True, exist_ok=True)
    jobs = [(c, s, budgets, sel, str(jobdir)) for c in cfgs for s in seeds]
    # put the heaviest jobs first
    jobs.sort(key=lambda j: -(j[0]["m"] * j[0]["n"]))
    t0 = time.time()
    from multiprocessing import Pool

    rows, sels, meta = [], [], []
    with Pool(a.workers) as pool:
        for i, (r_, s_, m_) in enumerate(pool.imap_unordered(run_one, jobs)):
            rows += r_
            sels += s_
            meta.append(m_)
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(jobs)} jobs, {time.time() - t0:.0f}s", flush=True)
                pd.DataFrame(rows).to_csv(out / "runs_partial.csv", index=False)
    pd.DataFrame(rows).sort_values(["cfg_id", "seed", "K", "r"]).to_csv(out / "runs.csv", index=False)
    pd.DataFrame(sels).sort_values(["cfg_id", "seed", "K", "method"]).to_csv(out / "selections.csv", index=False)
    pd.DataFrame(cfgs).to_csv(out / "configs.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps({"suite": a.suite, "seeds": seeds, "budgets": budgets,
                                                    "n_jobs": len(jobs), "wall_seconds": time.time() - t0,
                                                    "workers": a.workers, "jobs": meta,
                                                    "numpy": np.__version__, "protocol_version": 1.0}, indent=1))
    if (out / "runs_partial.csv").exists():
        (out / "runs_partial.csv").unlink()
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
