"""Linear measurement operators A: R^{m x n} -> R^N, normalised so E||A(X)||^2 = ||X||_F^2.

Only the Gaussian and Rademacher ensembles are covered by the RIP-based theory
(with high probability, for N of order r(m+n)). Entry sampling never satisfies
RIP uniformly over low-rank matrices (it annihilates sparse ones); rank-one
measurements y_i = a_i^T X b_i satisfy RIP only in weaker (l1/l2) senses. They are
included as structured, theory-mismatched operators.
"""
from __future__ import annotations

import numpy as np


class Operator:
    m: int
    n: int
    N: int
    name: str

    def __call__(self, X: np.ndarray) -> np.ndarray:  # forward
        raise NotImplementedError

    def adjoint(self, v: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def subset(self, idx: np.ndarray) -> "Operator":
        raise NotImplementedError

    def norm_sq_upper(self) -> float:
        """Upper bound on ||A||_op^2 used for the projected-gradient step size."""
        raise NotImplementedError


class DenseOperator(Operator):
    def __init__(self, M: np.ndarray, m: int, n: int, name: str):
        self.M, self.m, self.n, self.N, self.name = M, m, n, M.shape[0], name
        self._L = None

    def __call__(self, X):
        return self.M @ np.asarray(X).ravel()

    def adjoint(self, v):
        return (self.M.T @ v).reshape(self.m, self.n)

    def subset(self, idx):
        return DenseOperator(self.M[idx] * np.sqrt(self.N / len(idx)), self.m, self.n, self.name)

    def norm_sq_upper(self):
        if self._L is None:
            self._L = float(np.linalg.norm(self.M, 2) ** 2)
        return self._L


def gaussian(m, n, N, rng, dtype=np.float64):
    return DenseOperator((rng.standard_normal((N, m * n)) / np.sqrt(N)).astype(dtype), m, n, "gaussian")


def rademacher(m, n, N, rng, dtype=np.float64):
    return DenseOperator((rng.choice([-1.0, 1.0], size=(N, m * n)) / np.sqrt(N)).astype(dtype), m, n, "rademacher")


class EntrySampling(Operator):
    """Uniform sampling of N entries with replacement, scaled by sqrt(mn/N)."""

    def __init__(self, m, n, N, rng, idx=None):
        self.m, self.n, self.N, self.name = m, n, N, "entry"
        self.idx = rng.integers(0, m * n, size=N) if idx is None else idx
        self.scale = np.sqrt(m * n / N)

    def __call__(self, X):
        return self.scale * np.asarray(X).ravel()[self.idx]

    def adjoint(self, v):
        out = np.zeros(self.m * self.n)
        np.add.at(out, self.idx, self.scale * v)
        return out.reshape(self.m, self.n)

    def subset(self, idx):
        return EntrySampling(self.m, self.n, len(idx), None, self.idx[idx])

    def norm_sq_upper(self):
        counts = np.bincount(self.idx, minlength=self.m * self.n)
        return float(self.scale ** 2 * counts.max())


class RankOne(Operator):
    """y_i = a_i^T X b_i / sqrt(N) with Gaussian a_i, b_i."""

    def __init__(self, m, n, N, rng, a=None, b=None):
        self.m, self.n, self.N, self.name = m, n, N, "rank_one"
        self.a = rng.standard_normal((N, m)) if a is None else a
        self.b = rng.standard_normal((N, n)) if b is None else b
        self._L = None

    def __call__(self, X):
        return np.einsum("im,mn,in->i", self.a, X, self.b) / np.sqrt(self.N)

    def adjoint(self, v):
        return (self.a * v[:, None]).T @ self.b / np.sqrt(self.N)

    def subset(self, idx):
        op = RankOne(self.m, self.n, len(idx), None, self.a[idx], self.b[idx])
        return op

    def norm_sq_upper(self):
        if self._L is None:
            M = np.einsum("im,in->imn", self.a, self.b).reshape(self.N, -1) / np.sqrt(self.N)
            self._L = float(np.linalg.norm(M, 2) ** 2)
        return self._L


def make(kind: str, m: int, n: int, N: int, rng) -> Operator:
    return {"gaussian": gaussian, "rademacher": rademacher, "entry": EntrySampling, "rank_one": RankOne}[kind](m, n, N, rng)


def empirical_isometry(op: Operator, r: int, trials: int, rng) -> dict:
    """||A(X)||^2/||X||_F^2 over random rank-r X. Diagnostic only: this is NOT a RIP certificate."""
    vals = []
    for _ in range(trials):
        X = rng.standard_normal((op.m, r)) @ rng.standard_normal((r, op.n))
        X /= np.linalg.norm(X)
        vals.append(float(np.sum(op(X) ** 2)))
    vals = np.asarray(vals)
    return {"min": float(vals.min()), "max": float(vals.max()), "mean": float(vals.mean())}
