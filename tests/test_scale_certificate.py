"""Check the scale and observed-factor versions on rectangular matrices."""
import numpy as np


def test_scale_and_factor_certificates():
    rng = np.random.default_rng(20261206)
    for m, n in ((3, 6), (6, 3), (5, 5)):
        for k in (1, min(m, n)):
            weight = rng.normal(size=(m, n))
            a, sigma, v = np.linalg.svd(weight, full_matrices=False)
            u = a[:, :k] * sigma[:k]
            v = v[:k]
            tail = np.linalg.norm(sigma[k:])
            for q in (2, 3, 4, 8):
                levels = (1 << (q - 1)) - 1
                s = np.abs(u).max(axis=0) / levels
                t = np.abs(v).max(axis=1) / levels
                uq = np.round(u / s) * s
                vq = np.round(v / t[:, None]) * t[:, None]
                left, right = uq - u, vq - v
                err = np.linalg.norm(weight - uq @ vq)
                ab = (np.sqrt(m) * np.linalg.norm(s) + np.sqrt(n) * np.linalg.norm(sigma[:k] * t)) / 2
                c = np.sqrt(m * n) * (s @ t) / 4
                measured = np.hypot(tail, np.linalg.norm(left) + np.linalg.norm(sigma[:k, None] * right))
                measured += np.linalg.norm(left, axis=0) @ np.linalg.norm(right, axis=1)
                assert tail <= err + 1e-12 <= np.hypot(tail, ab) + c + 2e-12
                assert err <= measured + 1e-12
