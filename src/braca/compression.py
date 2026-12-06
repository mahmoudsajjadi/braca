"""Low-rank and sparse compression of weight matrices (NumPy).

Conventions
-----------
* ``W`` has shape ``(m, n)``; ``p = min(m, n)``.
* ``truncate(W, k)`` returns *a* best rank-``k`` approximation (a truncated SVD).
  It is unique only if ``k == 0``, ``sigma_{k+1} == 0`` or ``sigma_k > sigma_{k+1}``
  (Frobenius norm). The approximation error ``tail(W, k)`` does not depend on the
  choice among tied singular vectors.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def svd(W: np.ndarray, compute_uv: bool = True):
    """Thin SVD with a fallback to LAPACK gesvd when the default gesdd driver fails to converge."""
    W = np.asarray(W, dtype=float)
    try:
        return np.linalg.svd(W, full_matrices=False, compute_uv=compute_uv)
    except np.linalg.LinAlgError:
        import scipy.linalg

        return scipy.linalg.svd(W, full_matrices=False, compute_uv=compute_uv, lapack_driver="gesvd")


def singular_values(W: np.ndarray) -> np.ndarray:
    return svd(W, compute_uv=False)


def tail(W_or_s: np.ndarray, k: int, kind: str = "fro") -> float:
    """Frobenius (``fro``), nuclear (``nuc``) or spectral (``op``) norm of the
    residual of the best rank-k approximation: rho_k, nu_k or sigma_{k+1}."""
    s = W_or_s if np.ndim(W_or_s) == 1 else singular_values(W_or_s)
    t = s[k:]
    if kind == "fro":
        return float(np.sqrt(np.sum(t ** 2)))
    if kind == "nuc":
        return float(np.sum(t))
    if kind == "op":
        return float(t[0]) if t.size else 0.0
    raise ValueError(kind)


@dataclass
class LowRankFactors:
    """W_hat = U @ V with U (m, k) and V (k, n); singular values absorbed into U."""

    U: np.ndarray
    V: np.ndarray

    @property
    def rank(self) -> int:
        return self.U.shape[1]

    def dense(self) -> np.ndarray:
        return self.U @ self.V


def truncate_factors(W: np.ndarray, k: int) -> LowRankFactors:
    W = np.asarray(W, dtype=float)
    m, n = W.shape
    k = int(max(0, min(k, min(m, n))))
    if k == 0:
        return LowRankFactors(np.zeros((m, 0)), np.zeros((0, n)))
    u, s, vt = svd(W)
    return LowRankFactors(u[:, :k] * s[:k], vt[:k])


def truncate(W: np.ndarray, k: int) -> np.ndarray:
    return truncate_factors(W, k).dense()


def whitened_truncate_factors(W: np.ndarray, C: np.ndarray, k: int, eps: float = 1e-6) -> LowRankFactors:
    """Activation-aware truncation: minimise ||(W - W_hat) C^{1/2}||_F over rank-k W_hat,
    with W of shape (out, in) acting as y = W x and C = E[x x^T] (in x in).
    Closed form: W_hat = [W S]_k S^{-1} with S = C^{1/2} (regularised)."""
    W = np.asarray(W, dtype=float)
    evals, evecs = np.linalg.eigh(C + eps * np.trace(C) / C.shape[0] * np.eye(C.shape[0]))
    evals = np.clip(evals, eps, None)
    S = (evecs * np.sqrt(evals)) @ evecs.T
    Sinv = (evecs / np.sqrt(evals)) @ evecs.T
    f = truncate_factors(W @ S, k)
    return LowRankFactors(f.U, f.V @ Sinv)


def magnitude_prune(W: np.ndarray, nnz: int) -> np.ndarray:
    """Keep exactly ``nnz`` largest-magnitude entries (ties broken by index order)."""
    W = np.asarray(W, dtype=float)
    nnz = int(max(0, min(nnz, W.size)))
    out = np.zeros_like(W)
    if nnz == 0:
        return out
    idx = np.argsort(-np.abs(W).ravel(), kind="stable")[:nnz]
    out.ravel()[idx] = W.ravel()[idx]
    return out


def hard_threshold(S: np.ndarray, s: int) -> np.ndarray:
    """Top-s hard thresholding with exactly s survivors (unlike a >= threshold rule)."""
    return magnitude_prune(S, s)
