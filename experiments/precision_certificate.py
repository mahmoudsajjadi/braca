"""Audit a scale-specific deterministic upper bound on the recorded precision cases.

This uses the saved sources and original case grid. It performs no adaptation and
does not change the original precision CSV.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import torch

from precision_bound import ROOT, conv_names, get, sources, quantize_rows


def prefix(values):
    return np.concatenate(([0.0], np.cumsum(values)))


def certificate_rows(raw, models):
    groups = []
    for net, model in models.items():
        for layer in conv_names(model):
            rows = raw[raw.net.eq(net) & raw.layer.eq(layer)].copy()
            if rows.empty:
                continue
            weight = get(model, layer).weight.detach().double()
            matrix = weight.reshape(weight.shape[0], -1).numpy()
            m, n = matrix.shape
            assert rows.m.eq(m).all() and rows.n.eq(n).all()
            a, sigma, v = np.linalg.svd(matrix, full_matrices=False)
            u = a * sigma
            squares = sigma ** 2
            norm = np.sqrt(squares.sum())
            tail = np.sqrt(np.r_[np.cumsum(squares[::-1])[::-1], 0.0]) / norm
            np.testing.assert_allclose(tail[rows.kq], rows.rel_lower, atol=2e-8, rtol=1e-6)
            np.testing.assert_allclose(tail[rows.k32], rows.rel_err_fp32, atol=2e-8, rtol=1e-6)
            for bits, frame in rows.groupby("bits"):
                frame = frame.copy()
                ranks = frame.kq.to_numpy()
                qmax = (1 << (int(bits) - 1)) - 1
                su = np.maximum(np.max(np.abs(u), axis=0), 1e-12) / qmax
                sv = np.maximum(np.max(np.abs(v), axis=1), 1e-12) / qmax
                e_u = np.sqrt(m * prefix(su ** 2)[ranks]) / 2
                e_v = np.sqrt(n * prefix((sigma * sv) ** 2)[ranks]) / 2
                e_cross = np.sqrt(m * n) * prefix(su * sv)[ranks] / 4
                frame["scale_upper"] = np.hypot(tail[ranks], (e_u + e_v) / norm) + e_cross / norm

                uq = quantize_rows(torch.from_numpy(u.T.copy()), bits).numpy().T
                vq = quantize_rows(torch.from_numpy(v.copy()), bits).numpy()
                du = np.linalg.norm(uq-u, axis=0)
                dv = np.linalg.norm(vq-v, axis=1)
                linear = np.sqrt(prefix(du ** 2)[ranks]) + np.sqrt(prefix((sigma * dv) ** 2)[ranks])
                product = prefix(du * dv)[ranks]
                frame["post_rounding_upper"] = np.hypot(tail[ranks], linear / norm) + product / norm
                frame["scale_certificate"] = frame.scale_upper.le(frame.rel_err_fp32)
                frame["post_rounding_certificate"] = frame.post_rounding_upper.le(frame.rel_err_fp32)
                assert frame.rel_err_q.le(frame.scale_upper + 1e-9).all()
                assert frame.rel_err_q.le(frame.post_rounding_upper + 1e-9).all()
                groups.append(frame)
        print(f"{net}: completed {sum(len(f) for f in groups)} cumulative cases", flush=True)
    result = pd.concat(groups, ignore_index=True)
    keys = ["net", "layer", "frac", "bits"]
    assert len(result) == len(raw) and not result.duplicated(keys).any()
    return result.sort_values(keys)


def main():
    torch.set_num_threads(2)
    folder = ROOT / "results" / "theory_checks"
    source = folder / "precision_bound.csv"
    result = certificate_rows(pd.read_csv(source), sources())
    result.to_csv(folder / "precision_certificate.csv", index=False)
    summary = result.groupby("bits").agg(
        cases=("bits", "size"),
        coherence=("guaranteed_q_better", "sum"),
        scales=("scale_certificate", "sum"),
        observed_factor_errors=("post_rounding_certificate", "sum"),
        measured_wins=("q_better", "sum"),
    )
    summary.to_csv(ROOT / "results" / "tables" / "precision_certificate_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
