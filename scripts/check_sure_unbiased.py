"""Known-variance Monte Carlo check of the per-split SURE (Hansen 2018, Cor. 1: unbiased for fixed rank).

The denoising study reuses one noise draw per seed across all task strengths and noise levels (common random
numbers), so its pooled SURE-minus-error averages are not independent Monte Carlo estimates. Here each
configuration is a FIXED instance (W0, Delta*) with fresh, independent Gaussian noise in every replicate and the
true sigma. Spectra: exp and poly as in the study, and 'tie', whose base has exactly repeated singular values at
every truncation boundary used (the case where the truncation map is discontinuous).
For every (spectrum, eta, r) at K = 16 reports the mean of SURE - squared error, its standard error, the relative
difference and the z-score. Output: results/theory_checks/sure_unbiased.json
Usage: python scripts/check_sure_unbiased.py [--reps 4000] [--workers 16]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from braca import compression, recovery  # noqa: E402
from synthetic import base_spectrum, orth  # noqa: E402

M = N = 64
K, RSTAR, GAMMA = 16, 3, 0.2
ETAS = [0.3, 1.0, 3.0]


def instance(spectrum):
    rng = np.random.default_rng(7)
    U0, V0 = orth(M, M, rng), orth(N, N, rng)
    if spectrum == "tie":  # pairs of equal singular values: s_{2i-1} = s_{2i}; every boundary at odd k is a tie
        s0 = np.repeat(10 * 0.85 ** np.arange(M // 2), 2)
    else:
        s0 = base_spectrum(spectrum, M)
    W0 = (U0 * s0) @ V0.T
    Delta = GAMMA * s0[0] * (orth(M, RSTAR, rng) * np.array([1.0, 0.8, 0.6])) @ orth(N, RSTAR, rng).T
    return W0, Delta


def job(args):
    spectrum, eta, seed, reps = args
    W0, Delta = instance(spectrum)
    Ws = W0 + Delta
    s = eta * np.linalg.norm(Delta) / np.sqrt(M * N)
    Wk = [compression.truncate(W0, K - r) for r in range(K + 1)]
    rng = np.random.default_rng(10_000 + seed)
    diff = np.zeros((reps, K + 1))
    err = np.zeros((reps, K + 1))
    for t in range(reps):
        Y = Ws + s * rng.standard_normal((M, N))
        for r in range(K + 1):
            R = Y - Wk[r]
            e = float(np.sum((Wk[r] + compression.truncate(R, r) - Ws) ** 2))
            diff[t, r] = recovery.sure_trunc(R, r, s ** 2) - e
            err[t, r] = e
    return spectrum, eta, diff, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    chunks = 8
    jobs = [(sp, e, c, a.reps // chunks) for sp in ("exp", "poly", "tie") for e in ETAS for c in range(chunks)]
    acc: dict = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for sp, e, d, er in ex.map(job, jobs):
            dd, ee = acc.setdefault((sp, e), ([], []))
            dd.append(d)
            ee.append(er)
    out = []
    for (sp, e), (dd, ee) in sorted(acc.items()):
        d, er = np.concatenate(dd), np.concatenate(ee)
        for r in range(K + 1):
            mu, se, me = d[:, r].mean(), d[:, r].std(ddof=1) / np.sqrt(len(d)), er[:, r].mean()
            out.append(dict(spectrum=sp, eta=e, K=K, r=r, reps=len(d), mean_diff=mu, se=se, mean_err=me,
                            rel_diff=mu / me, rel_se=se / me, z=mu / se if se > 0 else 0.0))
    z = np.array([o["z"] for o in out])
    summary = dict(comparisons=len(out), reps=int(out[0]["reps"]), max_abs_z=float(np.abs(z).max()),
                   n_abs_z_gt_3=int((np.abs(z) > 3).sum()), n_abs_z_gt_2=int((np.abs(z) > 2).sum()),
                   max_abs_rel_diff_pct=float(100 * max(abs(o["rel_diff"]) for o in out)),
                   max_abs_rel_diff_pct_tie=float(100 * max(abs(o["rel_diff"]) for o in out if o["spectrum"] == "tie")),
                   bonferroni_z_5pct=float(abs(__import__("scipy.stats", fromlist=["norm"]).norm.ppf(0.025 / len(out)))))
    p = ROOT / "results" / "theory_checks" / "sure_unbiased.json"
    p.write_text(json.dumps(dict(summary=summary, rows=out), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
