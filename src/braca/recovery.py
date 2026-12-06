"""Estimators and theory terms for joint base compression + adapter recovery.

``rank_constrained_ls`` is singular value projection (projected gradient on the
rank-r set; Jain, Meka & Dhillon 2010). It is a heuristic for a nonconvex problem:
it is not guaranteed to reach the global minimiser assumed in Theorem A. In
synthetic experiments the premise of Theorem A is checked explicitly via
``objective(D_hat) <= objective([T]_r)``.
"""
from __future__ import annotations

import numpy as np

from .compression import singular_values, svd, tail, truncate


def rank_constrained_ls(op, z, r, iters=300, tol=1e-9, init=None, step=None, restarts=0, rng=None):
    """Approximately solve min_{rank D <= r} ||z - A(D)||_2. Returns (D, objective, n_iter).

    Initialisation: spectral ([A^*(z)]_r) unless ``init`` is given; optional random restarts
    keep the best objective."""
    m, n = op.m, op.n
    if r == 0:
        return np.zeros((m, n)), float(np.linalg.norm(z)), 0
    starts = [truncate(op.adjoint(z), r) if init is None else init]
    rng = rng or np.random.default_rng(0)
    for _ in range(restarts):
        starts.append(truncate(rng.standard_normal((m, n)), r) * np.linalg.norm(starts[0]) / np.sqrt(m * n))
    best = None
    for D in starts:
        # unit step (standard for near-isometric operators) with a monotone backtracking safeguard
        eta = 1.0 if step is None else step
        res = op(D) - z
        obj = float(np.linalg.norm(res))
        it = 0
        for it in range(iters):
            while True:
                Dn = truncate(D - eta * op.adjoint(res), r)
                resn = op(Dn) - z
                objn = float(np.linalg.norm(resn))
                if objn <= obj or eta < 1e-6:
                    break
                eta *= 0.5
            improved = obj - objn
            D, res, obj = Dn, resn, objn
            if improved < tol * max(1.0, obj):
                break
        obj = float(np.linalg.norm(z - op(D)))
        if best is None or obj < best[1]:
            best = (D, obj, it + 1)
    return best


def objective(op, z, D):
    return float(np.linalg.norm(z - op(D)))


# --------------------------------------------------------------------- theory terms
def approximation_sandwich(W0, Wstar, K, rstar):
    """Proposition A bounds (valid for every split with r >= r*)."""
    s0 = singular_values(W0)
    ss = singular_values(Wstar)
    p = len(s0)
    return {
        "lower_base": tail(s0, min(K + rstar, p)),
        "lower_unrestricted": tail(ss, K),
        "upper_split_invariant": tail(s0, max(K - rstar, 0)),
        "price_bound_sq": float(np.sum(s0[max(K - rstar, 0):min(K + rstar, p)] ** 2)),
    }


def split_approx_error(W0, Wstar, k, r):
    """e(k, r) = rho_r(W* - [W0]_k): noiseless, full-information approximation error."""
    return tail(Wstar - truncate(W0, k), r)


def lower_bound_rank_deficient(W0, Delta, k, r, rstar):
    """Proposition A(4): e(k,r)^2 >= sum_{i=r+1}^{r*} (sigma_i(Delta) - sigma_{k+1}(W0))_+^2."""
    s0 = singular_values(W0)
    sd = singular_values(Delta)
    sk1 = s0[k] if k < len(s0) else 0.0
    return float(np.sqrt(np.sum(np.clip(sd[r:rstar] - sk1, 0, None) ** 2)))


def corollary_a_bound(rho_r, r, m, n, N, sigma, delta, x=3.0, t=3.0):
    """Right-hand side of Corollary A for a given lower RIP constant delta (< 1).
    delta is not computable for a given operator; callers pass an assumed value."""
    cx = np.sqrt(1 + 2 * np.sqrt(x / N) + 2 * x / N)
    approx = (1 + 2 * cx / np.sqrt(1 - delta)) * rho_r
    est = 2 * np.sqrt(2 * r) * cx / (1 - delta) * sigma * (np.sqrt(m) + np.sqrt(n) + t) / np.sqrt(N)
    return {"approx_term": float(approx), "estimation_term": float(est), "total": float(approx + est)}


# --------------------------------------------------------------------- risk estimation (SURE)
def trunc_divergence(s: np.ndarray, r: int, m: int, n: int) -> float:
    """Divergence of X -> [X]_r at a matrix with distinct singular values s (descending).

    From the spectral-function divergence formula (Candes, Sing-Long & Trzasko 2013) with
    f_i(s) = s for i <= r and 0 otherwise:
        div = r (1 + |m - n|) + r (r - 1) + 2 sum_{i<=r} sum_{j>r} s_i^2 / (s_i^2 - s_j^2).
    For r = min(m, n) this equals m n (identity map)."""
    p = min(m, n)
    r = int(min(r, p))
    if r == 0:
        return 0.0
    s2 = np.asarray(s, float)[:p] ** 2
    top, rest = s2[:r, None], s2[None, r:]
    cross = np.sum(top / (top - rest)) if rest.size else 0.0
    return float(r * (1 + abs(m - n)) + r * (r - 1) + 2 * cross)


def sure_trunc(R: np.ndarray, r: int, sigma2: float) -> float:
    """Stein's unbiased risk estimate of E||[R]_r - theta||_F^2 for R = theta + N(0, sigma2 I), fixed rank r.
    Unbiased for known sigma2 although [.]_r is discontinuous where s_r = s_{r+1} (a null set): the fixed-rank
    reduced-rank estimator is weakly differentiable (Hansen 2018, Stat. Probab. Lett. 135, Cor. 1). A plug-in
    sigma2, selection of r by the minimum, and non-Gaussian noise are not covered (scripts/check_sure_unbiased.py)."""
    m, n = R.shape
    s = svd(R, compute_uv=False)
    resid = float(np.sum(s[r:] ** 2))
    return resid - m * n * sigma2 + 2 * sigma2 * trunc_divergence(s, r, m, n)


def sure_split(Y: np.ndarray, W0: np.ndarray, K: int, sigma2: float) -> np.ndarray:
    """SURE of the joint estimator [W0]_k + [Y - [W0]_k]_r for every split r = 0..K (k = K - r)."""
    return np.array([sure_trunc(Y - truncate(W0, K - r), r, sigma2) for r in range(K + 1)])


def mp_median(beta: float, grid: int = 200000) -> float:
    """Median of the Marchenko-Pastur law with aspect ratio beta in (0, 1] (unit variance)."""
    lo, hi = (1 - np.sqrt(beta)) ** 2, (1 + np.sqrt(beta)) ** 2
    x = np.linspace(lo, hi, grid)[1:-1]
    dens = np.sqrt((hi - x) * (x - lo)) / (2 * np.pi * beta * x)
    cdf = np.cumsum(dens) * (x[1] - x[0])
    return float(x[np.searchsorted(cdf / cdf[-1], 0.5)])


def noise_sigma_median(R: np.ndarray) -> float:
    """Gavish-Donoho median singular value estimate of the entry noise level of R (low rank + noise)."""
    m, n = R.shape
    big, small = max(m, n), min(m, n)
    s = svd(R, compute_uv=False)
    return float(np.median(s) / np.sqrt(big * mp_median(small / big)))


def sure_adapter_gains(Dbar: np.ndarray, sigma2: float, weight: float = 1.0) -> np.ndarray:
    """Risk-aware adapter gains: decrease of the SURE of [Dbar]_r when r grows by one,
    clipped at zero and made nonincreasing (cumulative minimum) so the greedy rule takes prefixes."""
    m, n = Dbar.shape
    s = svd(Dbar, compute_uv=False)
    p = min(m, n)
    divs = [trunc_divergence(s, r, m, n) for r in range(p + 1)]
    dec = np.array([s[r] ** 2 - 2 * sigma2 * (divs[r + 1] - divs[r]) for r in range(p)])
    dec = np.minimum.accumulate(np.clip(dec, 0, None))
    return weight * dec


# --------------------------------------------------------------------- robust PCA
def svt(M, tau):
    u, s, vt = svd(M)
    return (u * np.clip(s - tau, 0, None)) @ vt


def soft(M, tau):
    return np.sign(M) * np.clip(np.abs(M) - tau, 0, None)


def rpca_ialm(D, lam=None, tol=1e-7, max_iter=500, rho=1.5):
    """Principal component pursuit min ||L||_* + lam ||S||_1 s.t. L + S = D (Lin, Chen & Ma 2010)."""
    m, n = D.shape
    lam = 1.0 / np.sqrt(max(m, n)) if lam is None else lam
    normD = np.linalg.norm(D)
    two = np.linalg.norm(D, 2)
    Y = D / max(two, np.abs(D).max() / lam)
    mu = 1.25 / two
    mu_bar = mu * 1e7
    L = np.zeros_like(D)
    S = np.zeros_like(D)
    for it in range(max_iter):
        L = svt(D - S + Y / mu, 1.0 / mu)
        S = soft(D - L + Y / mu, lam / mu)
        Z = D - L - S
        Y = Y + mu * Z
        mu = min(mu * rho, mu_bar)
        if np.linalg.norm(Z) / normD < tol:
            break
    return L, S, it + 1


def lowrank_sparse_altproj(D, r, s, iters=200):
    """Nonconvex decomposition with prescribed rank r and sparsity s (alternating projections /
    iterative hard thresholding). Used to study sensitivity to a misspecified s."""
    from .compression import hard_threshold

    S = np.zeros_like(D)
    L = np.zeros_like(D)
    for _ in range(iters):
        L = truncate(D - S, r)
        S = hard_threshold(D - L, s)
    return L, S
