"""Five-minute CPU demo: when should a storage budget go to the frozen base and when to the adapter?

Draws a 64 x 64 pretrained matrix W0 and a rank-3 task update, observes W* with noise at three noise
levels, and compares every base/adapter split with the split chosen by the SURE rule.
Usage: python scripts/run_quick_demo.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from braca import compression, recovery  # noqa: E402


def main(seed: int = 0, K: int = 16):
    rng = np.random.default_rng(seed)
    m = n = 64
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    W0 = (U * (10 * 0.92 ** np.arange(m))) @ V.T
    Ud, _ = np.linalg.qr(rng.standard_normal((m, 3)))
    Vd, _ = np.linalg.qr(rng.standard_normal((n, 3)))
    Delta = 2.0 * (Ud * [1.0, 0.8, 0.6]) @ Vd.T
    Ws = W0 + Delta
    print(f"K = {K}: split (k base, r adapter); error = ||W_hat - W*||_F^2")
    for eta in (0.1, 1.0, 3.0):
        Y = Ws + eta * np.linalg.norm(Delta) / np.sqrt(m * n) * rng.standard_normal((m, n))
        err = [np.sum((compression.truncate(W0, K - r) + compression.truncate(Y - compression.truncate(W0, K - r), r) - Ws) ** 2)
               for r in range(K + 1)]
        s_hat = recovery.noise_sigma_median(Y - W0)
        sure = recovery.sure_split(Y, W0, K, s_hat ** 2)
        r_best, r_sure = int(np.argmin(err)), int(np.argmin(sure))
        print(f"noise {eta:>4}: best r = {r_best:2d} (error {err[r_best]:.3f}), SURE picks r = {r_sure:2d} "
              f"(error {err[r_sure]:.3f}); base-only error {err[0]:.3f}, adapter-only error {err[K]:.3f}")


if __name__ == "__main__":
    main()
