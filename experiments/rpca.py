"""Robust PCA (principal component pursuit) phase transitions and hard-thresholding sensitivity
(protocol section `rpca`). This is a diagnostic study of the decomposition model, not of adaptation.

L* = X Y^T with X, Y ~ N(0, 1/n) (incoherent) or supported on 2r random rows/cols (coherent);
S* has +-1 entries on a random support (or concentrated in 20% of the columns).
Usage: python experiments/rpca.py [--workers 20] [--smoke]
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
from braca import recovery  # noqa: E402

P = yaml.safe_load((ROOT / "configs" / "experimental_protocol.yaml").read_text())["rpca"]


def draw(n, rank, sf, cond, rng):
    if cond["coherence"] == "random":
        X, Y = rng.standard_normal((n, rank)) / np.sqrt(n), rng.standard_normal((n, rank)) / np.sqrt(n)
    else:
        X, Y = np.zeros((n, rank)), np.zeros((n, rank))
        rx, ry = rng.choice(n, 2 * rank, replace=False), rng.choice(n, 2 * rank, replace=False)
        X[rx] = rng.standard_normal((2 * rank, rank)) / np.sqrt(2 * rank)
        Y[ry] = rng.standard_normal((2 * rank, rank)) / np.sqrt(2 * rank)
    L = X @ Y.T * n / max(rank, 1) ** 0.5 / 4  # entries of order 1 for moderate rank
    mask = np.zeros((n, n), bool)
    if cond["support"] == "random":
        mask = rng.random((n, n)) < sf
    else:
        cols = rng.choice(n, max(1, int(0.2 * n)), replace=False)
        sub = rng.random((n, len(cols))) < min(1.0, sf / 0.2)
        mask[:, cols] = sub
    S = np.zeros((n, n))
    S[mask] = rng.choice([-1.0, 1.0], mask.sum())
    D = L + S
    if cond["noise"] > 0:
        Z = rng.standard_normal((n, n))
        D = D + cond["noise"] * np.linalg.norm(L) / np.linalg.norm(Z) * Z
    return L, S, D, mask


def run_cell(args):
    n, rf, sf, ci, cond, trials = args
    rank = max(1, int(round(rf * n)))
    out = []
    for t in range(trials):
        rng = np.random.default_rng(hash((n, rf, sf, ci, t)) % (2 ** 32))
        L, S, D, mask = draw(n, rank, sf, cond, rng)
        Lh, Sh, its = recovery.rpca_ialm(D, max_iter=500)
        rel = float(np.linalg.norm(Lh - L) / np.linalg.norm(L))
        sv = np.linalg.svd(Lh, compute_uv=False)
        est_mask = np.abs(Sh) > 1e-3 * max(np.abs(Sh).max(), 1e-12)
        tp = np.sum(est_mask & mask)
        out.append(dict(n=n, rank_frac=rf, sparsity_frac=sf, rank=rank, cond=ci, **cond, trial=t, rel_err_L=rel,
                        success=rel < 1e-2, rank_hat=int(np.sum(sv > 1e-3 * sv[0])), iters=its,
                        precision=float(tp / max(est_mask.sum(), 1)), recall=float(tp / max(mask.sum(), 1)),
                        nnz_true=int(mask.sum())))
    return out


def run_iht(args):
    mult, t = args
    c = P["iht_sensitivity"]
    n = c["size"]
    rank = max(1, int(round(c["rank_frac"] * n)))
    rng = np.random.default_rng(777 + t)
    L, S, D, mask = draw(n, rank, c["true_sparsity"], {"coherence": "random", "support": "random", "noise": 0.0}, rng)
    s_true = int(mask.sum())
    Lh, Sh = recovery.lowrank_sparse_altproj(D, rank, int(round(mult * s_true)), iters=200)
    return dict(multiplier=mult, trial=t, rel_err_L=float(np.linalg.norm(Lh - L) / np.linalg.norm(L)), s_true=s_true)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    trials = 3 if a.smoke else P["trials_per_cell"]
    sizes = P["sizes"][:1] if a.smoke else P["sizes"]
    jobs = [(n, rf, sf, ci, cond, trials) for n in sizes for ci, cond in enumerate(P["conditions"])
            for rf, sf in itertools.product(P["rank_fracs"], P["sparsity_fracs"])]
    out = ROOT / "results" / "rpca" / ("smoke" if a.smoke else "main")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from multiprocessing import Pool

    with Pool(a.workers) as pool:
        rows = [r for res in pool.imap_unordered(run_cell, jobs) for r in res]
        iht = pool.map(run_iht, [(m, t) for m in P["iht_sensitivity"]["assumed_sparsity_multipliers"]
                                 for t in range(P["iht_sensitivity"]["trials"])])
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    pd.DataFrame(iht).to_csv(out / "iht_sensitivity.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps(dict(wall_seconds=time.time() - t0, trials=trials, sizes=sizes,
                                                       numpy=np.__version__, protocol_version=1.0), indent=1))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
