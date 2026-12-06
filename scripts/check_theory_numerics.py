"""Numerical sanity checks for the mathematical audit (not proofs).

Checks
  1. Eckart-Young-Mirsky: non-uniqueness with repeated singular values (Frobenius)
     and non-uniqueness in the spectral norm even with a spectral gap.
  2. Approximation sandwich (Proposition 1): for r >= r*,
        rho_{K+r*}(W0) <= rho_K(W*) <= e(K-r, r) <= rho_{K-r*}(W0).
  3. Monotonicity: e(k-1, r+1) <= e(k, r) (moving rank from base to adapter never
     increases the noiseless oracle approximation error).
  4. Lower bound for r < r*: e(k,r)^2 >= sum_{i=r+1}^{r*} (sigma_i(D*) - sigma_{k+1}(W0))_+^2.
  5. Tightness of the upper bound when the task subspaces are orthogonal to the base.
  6. Block lemma: sum_j ||R_j||_F <= ||R||_F + ||R||_* / sqrt(r).
  7. Basic inequality: for the exact rank-r LS minimiser found by exhaustive SVP
     restarts, ||A(H)|| <= 2 ||w||.
Writes a JSON report to results/theory_checks/theory_numerics.json.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "theory_checks"
OUT.mkdir(parents=True, exist_ok=True)
TOL = 1e-9


def sv(x):
    return np.linalg.svd(x, compute_uv=False)


def rho(x, j):
    s = sv(x)
    return float(np.sqrt(np.sum(s[j:] ** 2)))


def trunc(x, j):
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    return (u[:, :j] * s[:j]) @ vt[:j]


def spectrum(kind, p, rng):
    i = np.arange(1, p + 1)
    if kind == "exp":
        return 10 * np.exp(-0.25 * (i - 1))
    if kind == "poly":
        return 10 * i ** -1.0
    if kind == "flat":
        return 3 + 0.05 * rng.standard_normal(p)
    if kind == "spiked":
        s = np.ones(p) * 0.5
        s[:4] = [12, 9, 7, 5]
        return s
    raise ValueError(kind)


def rand_orth(m, k, rng):
    q, _ = np.linalg.qr(rng.standard_normal((m, k)))
    return q


def make_w0(m, n, kind, rng):
    p = min(m, n)
    s = np.sort(np.abs(spectrum(kind, p, rng)))[::-1]
    return (rand_orth(m, p, rng) * s) @ rand_orth(n, p, rng).T


def make_delta(m, n, rstar, scale, rng):
    return scale * rand_orth(m, rstar, rng) @ np.diag(np.linspace(1.0, 0.5, rstar)) @ rand_orth(n, rstar, rng).T


def main():
    rng = np.random.default_rng(20261130)
    report = {}

    # 1. EYM uniqueness counterexamples
    eye = np.eye(2)
    a1 = np.diag([1.0, 0.0])
    a2 = np.diag([0.0, 1.0])
    u = np.array([[np.cos(0.3)], [np.sin(0.3)]])
    a3 = u @ u.T
    errs = [float(np.linalg.norm(eye - a, "fro")) for a in (a1, a2, a3)]
    w = np.diag([2.0, 1.0])
    spec = [float(np.linalg.norm(w - np.diag([2.0 + t, 0.0]), 2)) for t in (0.0, 0.5, -0.9)]
    report["eym_frobenius_identity_rank1_errors"] = errs
    report["eym_spectral_gap_case_errors"] = spec
    assert np.allclose(errs, 1.0) and np.allclose(spec, 1.0)

    # 2-4. sandwich, monotonicity, lower bound
    n_checks = 0
    viol = {"sandwich": 0, "monotone": 0, "lower": 0}
    worst_gap = []
    for kind in ("exp", "poly", "flat", "spiked"):
        for (m, n) in ((24, 24), (32, 20), (16, 40)):
            for rstar in (1, 3, 5):
                for scale in (0.3, 3.0, 30.0):
                    for _ in range(3):
                        w0 = make_w0(m, n, kind, rng)
                        dstar = make_delta(m, n, rstar, scale, rng)
                        ws = w0 + dstar
                        p = min(m, n)
                        sw0 = sv(w0)
                        sd = sv(dstar)
                        for K in range(1, p):
                            e = {}
                            for r in range(0, K + 1):
                                k = K - r
                                t = ws - trunc(w0, k)
                                e[r] = rho(t, r)
                            for r in range(0, K + 1):
                                k = K - r
                                n_checks += 1
                                if r >= rstar:
                                    lo1 = rho(w0, min(K + rstar, p))
                                    lo2 = rho(ws, K)
                                    hi = rho(w0, K - rstar)
                                    if not (lo1 <= lo2 + TOL and lo2 <= e[r] + TOL and e[r] <= hi + TOL):
                                        viol["sandwich"] += 1
                                    worst_gap.append(e[r] ** 2 - lo2 ** 2 - np.sum(sw0[K - rstar:K + rstar] ** 2))
                                else:
                                    lb = np.sum(np.clip(sd[r:rstar] - (sw0[k] if k < p else 0.0), 0, None) ** 2)
                                    if e[r] ** 2 + TOL < lb:
                                        viol["lower"] += 1
                                if r >= 1 and e[r] > e[r - 1] + 1e-8:
                                    viol["monotone"] += 1
    report["sandwich_checks"] = n_checks
    report["violations"] = viol
    report["max_price_minus_bound"] = float(np.max(worst_gap))  # must be <= 0

    # 5. tightness: W0 rank-deficient, task orthogonal to W0's singular subspaces
    m = n = 30
    q_l = rand_orth(m, m, rng)
    q_r = rand_orth(n, n, rng)
    s0 = 10 * np.exp(-0.3 * np.arange(20))
    w0 = (q_l[:, :20] * s0) @ q_r[:, :20].T
    rstar = 3
    dstar = (q_l[:, 20:23] * np.array([40.0, 30.0, 20.0])) @ q_r[:, 20:23].T
    ws = w0 + dstar
    tight = []
    for K in (6, 10, 15):
        for r in range(rstar, K + 1):
            e = rho(ws - trunc(w0, K - r), r)
            tight.append(abs(e - rho(w0, K - rstar)))
    report["orthogonal_tightness_max_abs_gap"] = float(max(tight))

    # 6. block lemma
    blk = []
    for _ in range(200):
        r_ = int(rng.integers(1, 6))
        x = rng.standard_normal((25, 18)) @ np.diag(rng.exponential(1.0, 18))
        s = sv(x)
        blocks = [np.sqrt(np.sum(s[i:i + r_] ** 2)) for i in range(0, len(s), r_)]
        blk.append(sum(blocks) - (np.linalg.norm(s) + np.sum(s) / np.sqrt(r_)))
    report["block_lemma_max_slack"] = float(max(blk))  # must be <= 0

    # 7. basic inequality with a near-global rank-r LS solution (many SVP restarts)
    m, n, r_, N = 12, 10, 2, 400
    w0 = make_w0(m, n, "exp", rng)
    dstar = make_delta(m, n, r_, 3.0, rng)
    k = 3
    t = w0 + dstar - trunc(w0, k)
    amat = rng.standard_normal((N, m * n)) / np.sqrt(N)
    eps = 0.05 * rng.standard_normal(N) / np.sqrt(N)
    z = amat @ t.ravel() + eps
    dcomp = trunc(t, r_)
    best, bestobj = None, np.inf
    lip = np.linalg.norm(amat, 2) ** 2
    for rs in range(20):
        d = trunc(rng.standard_normal((m, n)), r_) * (rs > 0)
        for _ in range(3000):
            g = amat.T @ (amat @ d.ravel() - z)
            d = trunc(d - g.reshape(m, n) / lip, r_)
        obj = np.linalg.norm(z - amat @ d.ravel())
        if obj < bestobj:
            best, bestobj = d, obj
    compobj = np.linalg.norm(z - amat @ dcomp.ravel())
    h = best - dcomp
    wvec = amat @ (t - dcomp).ravel() + eps
    report["basic_ineq"] = {
        "objective_estimator": float(bestobj),
        "objective_comparator": float(compobj),
        "premise_holds": bool(bestobj <= compobj + 1e-12),
        "norm_AH": float(np.linalg.norm(amat @ h.ravel())),
        "two_norm_w": float(2 * np.linalg.norm(wvec)),
    }
    (OUT / "theory_numerics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
