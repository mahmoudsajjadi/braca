"""Direct-observation (denoising) study of the budget split and of SURE-based split selection.

Model: Y = W* + Z, Z_ij ~ N(0, s^2), s = eta * ||Delta*||_F / sqrt(mn). With n_eff independent noisy copies
the noise level scales as 1/sqrt(n_eff), so eta plays the role of an inverse square-root sample size.
For each split (k, r = K - k) the estimator is [W0]_k + [Y - [W0]_k]_r (exact rank-constrained least squares
here, no iterative solver). Records the true error of every split, the SURE estimate (true and estimated
noise level), and the split chosen by each selection rule.

Usage: python experiments/denoising.py [--seeds 20] [--workers 16]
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
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from braca import allocation, compression, recovery  # noqa: E402
from synthetic import base_spectrum, orth  # noqa: E402

GAMMAS = [0.025, 0.05, 0.1, 0.2, 0.4]
ETAS = [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
SPECTRA = ["exp", "poly"]
KS = [8, 16]


NOISE = "gaussian"


def draw_noise(rng, shape, kind):
    """Unit-variance noise: gaussian, student-t with 3 dof (heavy tails), or row-correlated gaussian."""
    if kind == "gaussian":
        return rng.standard_normal(shape)
    if kind == "t3":
        return rng.standard_t(3, size=shape) / np.sqrt(3.0)
    if kind == "rowcorr":
        L = np.linalg.cholesky(0.5 * np.eye(shape[0]) + 0.5 * np.ones((shape[0], shape[0])) / shape[0] * 8 + 1e-9 * np.eye(shape[0]))
        Z = L @ rng.standard_normal(shape)
        return Z / Z.std()
    raise ValueError(kind)


def run(args):
    spectrum, gamma, eta, seed, noise_kind = args
    m = n = 64
    rstar = 3
    rng = np.random.default_rng(50_000 + seed)
    U0, V0 = orth(m, m, rng), orth(n, n, rng)
    s0 = base_spectrum(spectrum, m)
    W0 = (U0 * s0) @ V0.T
    Delta = gamma * s0[0] * (orth(m, rstar, rng) * np.array([1.0, 0.8, 0.6])) @ orth(n, rstar, rng).T
    Ws = W0 + Delta
    s = eta * np.linalg.norm(Delta) / np.sqrt(m * n)
    Y = Ws + s * draw_noise(rng, (m, n), noise_kind)
    s_hat = recovery.noise_sigma_median(Y - W0)
    rows, sel = [], []
    for K in KS:
        err2 = []
        for r in range(K + 1):
            Wk = compression.truncate(W0, K - r)
            est = Wk + compression.truncate(Y - Wk, r)
            err2.append(float(np.sum((est - Ws) ** 2)))
        sure_true = recovery.sure_split(Y, W0, K, s ** 2)
        sure_est = recovery.sure_split(Y, W0, K, s_hat ** 2)
        for r in range(K + 1):
            rows.append(dict(noise_kind=noise_kind, spectrum=spectrum, gamma=gamma, eta=eta, seed=seed, K=K, r=r, err2=err2[r],
                             sure_true=sure_true[r], sure_est=sure_est[r]))
        err2 = np.array(err2)
        # merged-spectrum rule with a Marchenko-Pastur noise edge as the per-rank penalty
        tau = s_hat ** 2 * (np.sqrt(m) + np.sqrt(n)) ** 2
        sv = np.linalg.svd(Y - W0, compute_uv=False)
        _, r_merge = allocation.merged_spectrum_split(s0, np.clip(sv ** 2 - tau, 0, None), K)
        choices = {"oracle_best": int(np.argmin(err2)), "sure_true_sigma": int(np.argmin(sure_true)),
                   "sure_est_sigma": int(np.argmin(sure_est)), "merged_mp_edge": int(r_merge),
                   "base_only": 0, "adapter_only": K, "task_rank": min(rstar, K)}
        for name, r in choices.items():
            sel.append(dict(noise_kind=noise_kind, spectrum=spectrum, gamma=gamma, eta=eta, seed=seed, K=K, method=name, r=r,
                            err2=err2[r], rel_err=np.sqrt(err2[r]) / np.linalg.norm(Ws),
                            regret=(err2[r] - err2.min()) / err2.min(), sigma=s, sigma_hat=s_hat))
    return rows, sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--spectra", default=",".join(SPECTRA))
    ap.add_argument("--noise", default="gaussian")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    spectra = a.spectra.split(",")
    jobs = [(sp, g, e, s, nk) for sp in spectra for g in GAMMAS for e in ETAS for s in range(a.seeds) for nk in a.noise.split(",")]
    t0 = time.time()
    from multiprocessing import Pool

    with Pool(a.workers) as pool:
        res = pool.map(run, jobs, chunksize=8)
    out = ROOT / "results" / ("denoising" + (f"_{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r for x in res for r in x[0]]).to_csv(out / "splits.csv", index=False)
    pd.DataFrame([r for x in res for r in x[1]]).to_csv(out / "selections.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps(dict(seeds=a.seeds, gammas=GAMMAS, etas=ETAS, spectra=spectra, noise=a.noise, Ks=KS,
                                                       m=64, n=64, rstar=3, wall_seconds=time.time() - t0,
                                                       numpy=np.__version__), indent=1))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
