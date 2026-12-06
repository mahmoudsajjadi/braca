"""Rank or precision: numerical check of the quantized-base bound on trained weights (no training, CPU).

For a rank-k base W_k = U V (singular values in U, orthonormal rows in V) whose factors are rounded to q bits as in
src/braca/qbraca.quantize_factors_ (symmetric round-to-nearest, one fp32 scale per column of U and per row of V),
    sqrt(T_k) <= ||W - W_hat||_F <= sqrt(T_k) + eps_q(k) sqrt(H_k),
    eps_q(k) = (sqrt(mu) + sqrt(nu)) / (2 qmax) + sqrt(k mu nu) / (4 qmax^2),   qmax = 2^(q-1) - 1,
with T_k, H_k the energy beyond and up to rank k, mu = m max_i ||a_i||_inf^2 and nu = n max_i ||b_i||_inf^2 the largest
coherences of the first k left and right singular vectors. The lower bound is Eckart-Young (W_hat has rank <= k).
At an equal byte allotment beta per layer, fp32 buys k_32 = floor(beta / (4(m+n))) units and q bits
k_q = floor(beta / (ceil(q(m+n)/8) + 8)); the q-bit base is guaranteed at least as accurate when
sqrt(T_{k_q}) + eps_q(k_q) sqrt(H_{k_q}) <= sqrt(T_{k_32}).
For every compressible layer of the ResNet-18, ViT-Tiny and keyword-spotting sources and allotments of 5-35% of the
layer's dense fp32 bytes, records the exact errors of the fp32 and q-bit bases, both bounds and the sufficient condition.
High-resolution prediction (rounding errors modelled as independent, zero-mean and uniform on half a step, the
classical model of fine quantization): with per-vector steps s_i = max|u_i| / qmax and t_i = max|v_i| / qmax,
    E ||W - W_hat||_F^2 ~= T_k + sum_{i<=k} ( m s_i^2 + sigma_i^2 n t_i^2 + m s_i^2 n t_i^2 / 12 ) / 12,
which is compared with the measured error and used to predict which precision wins at each allotment.
Results: results/theory_checks/precision_bound.csv.
Usage: python experiments/precision_bound.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
from braca import qbraca  # noqa: E402
from braca.adapters import quantize_rows  # noqa: E402
from braca.models import ViTTiny, resnet18_cifar  # noqa: E402
from cifar_adapt import conv_names, get  # noqa: E402
from cifar_common import CACHE  # noqa: E402

FRACS = (0.05, 0.08, 0.10, 0.20, 0.35)
BITS = (8, 4, 3, 2)


def sources():
    out = {}
    m = resnet18_cifar()
    m.load_state_dict(torch.load(CACHE / "checkpoints" / "resnet18_cifar10_seed0.pt", map_location="cpu", weights_only=True))
    out["resnet18"] = m
    f = CACHE / "checkpoints" / "vit_tiny_cifar10_seed0.pt"
    if f.exists():
        v = ViTTiny()
        v.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        out["vit_tiny"] = v
    try:
        from speech_common import SPEECH, SpeechCNN
        man = json.loads((SPEECH / "manifest.json").read_text())
        s = SpeechCNN(len(man["words"]))
        s.load_state_dict(torch.load(SPEECH / "speech_cnn_seed0.pt", map_location="cpu", weights_only=True))
        out["speech_cnn"] = s
    except Exception as e:  # speech data not present: skip that network
        print("speech source skipped:", e)
    return out


def quantized_error(Wd, A, s, B, k, q):
    """Exact ||W - W_hat||_F for the rank-k base with q-bit factors (float64)."""
    U = (A[:, :k] * s[:k])  # m x k, singular values absorbed
    V = B[:k]  # k x n, orthonormal rows
    Uq = quantize_rows(torch.from_numpy(U.T.copy()), q).numpy().T
    Vq = quantize_rows(torch.from_numpy(V.copy()), q).numpy()
    return float(np.linalg.norm(Wd - Uq @ Vq))


def predicted_sq_error(A, s, B, k, q, tail_k):
    """High-resolution model of the squared error of the rank-k base with q-bit factors."""
    qmax = 2 ** (q - 1) - 1
    m, n = A.shape[0], B.shape[1]
    su = np.abs(A[:, :k] * s[:k]).max(axis=0) / qmax  # step of each column of U
    tv = np.abs(B[:k]).max(axis=1) / qmax  # step of each row of V
    eu, ev = m * su ** 2 / 12, n * tv ** 2 / 12  # expected squared rounding error of each factor vector
    return tail_k + float(np.sum(eu + s[:k] ** 2 * ev + eu * ev))


def main():
    rows = []
    for net, model in sources().items():
        for name in conv_names(model):
            W = get(model, name).weight.detach().double().reshape(get(model, name).weight.shape[0], -1).numpy()
            m, n = W.shape
            A, s, B = np.linalg.svd(W, full_matrices=False)
            e2 = s ** 2
            tail = np.concatenate([np.cumsum(e2[::-1])[::-1], [0.0]])  # tail[k] = sum_{i >= k} sigma_i^2
            head = np.concatenate([[0.0], np.cumsum(e2)])  # head[k] = sum_{i < k}
            tot = float(e2.sum())
            mu_k = np.maximum.accumulate(m * np.max(A ** 2, axis=0))  # largest coherence among the first k
            nu_k = np.maximum.accumulate(n * np.max(B ** 2, axis=1))
            for frac in FRACS:
                beta = frac * 4 * m * n
                k32 = min(int(beta // (4 * (m + n))), len(s))
                for q in BITS:
                    kq = min(int(beta // qbraca.base_unit_bytes(m, n, q)), len(s))
                    if kq == 0:
                        continue
                    qmax = 2 ** (q - 1) - 1
                    mu, nu = mu_k[kq - 1], nu_k[kq - 1]
                    eps = (math.sqrt(mu) + math.sqrt(nu)) / (2 * qmax) + math.sqrt(kq * mu * nu) / (4 * qmax ** 2)
                    err_q = quantized_error(W, A, s, B, kq, q)
                    lo, hi = math.sqrt(tail[kq]), math.sqrt(tail[kq]) + eps * math.sqrt(head[kq])
                    err32 = math.sqrt(tail[k32])
                    pred = math.sqrt(predicted_sq_error(A, s, B, kq, q, tail[kq]))
                    rows.append(dict(rel_pred=pred / math.sqrt(tot), pred_q_better=bool(pred < err32), net=net, layer=name, m=m, n=n, frac=frac, bits=q, k32=k32, kq=kq,
                                     rel_err_fp32=err32 / math.sqrt(tot), rel_err_q=err_q / math.sqrt(tot),
                                     rel_lower=lo / math.sqrt(tot), rel_upper=hi / math.sqrt(tot), eps=eps, mu=mu, nu=nu,
                                     bound_holds=bool(lo - 1e-9 <= err_q <= hi + 1e-9), q_better=bool(err_q < err32),
                                     guaranteed_q_better=bool(hi <= err32)))
    out = ROOT / "results" / "theory_checks"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "precision_bound.csv", index=False)
    df["pred_ratio"] = df.rel_err_q / df.rel_pred
    df["pred_sign_ok"] = df.pred_q_better == df.q_better
    print(df.groupby(["net", "bits"])[["bound_holds", "q_better", "guaranteed_q_better", "pred_q_better", "pred_sign_ok"]].mean().round(3).to_string())
    print(df.groupby("bits").pred_ratio.describe(percentiles=[0.05, 0.5, 0.95]).round(3).to_string())
    print("bound holds in", int(df.bound_holds.sum()), "of", len(df))


if __name__ == "__main__":
    main()
