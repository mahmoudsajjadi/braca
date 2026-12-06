"""Empirical link between layerwise output distortion of the stored base and test accuracy (comment HE-01).

For every budgeted run whose base is frozen, recompute the stored base W_hat_l of each compressible layer
(truncated SVD, random-direction control, per-row quantization or magnitude pruning, as in the run) and its
output distortion on the local inputs,
    d_l = tr(E_l C_l E_l^T) / tr(W_l C_l W_l^T),   E_l = W_l - W_hat_l,
with C_l the input patch covariance of layer l on the first 256 local training inputs of the cell (the same
covariance the v1.3 rule uses). Primary score (fixed before computing any correlation): D = mean_l d_l.
Secondary: D_global = sum_l tr(E_l C_l E_l^T) / sum_l tr(W_l C_l W_l^T).
Statistic: Spearman rank correlation between D and test accuracy within each cell, over (method, budget) rows,
separately for models without adaptation and for adapted models; summarized by median and range over cells.
trainable_rankK is excluded (its base is trained). This is an empirical association, not a guarantee.
Usage: python experiments/distortion_link.py --bench cifar|speech
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
import cifar_adapt  # noqa: E402
from braca import memory  # noqa: E402
from braca.adapters import _random_factors, quantize_rows  # noqa: E402
from cifar_adapt import B, DEV, DOMAIN, conv_names, get, recalibrate_bn  # noqa: E402
from cifar_gain_dev import patch_covariances  # noqa: E402

NO_ADAPT = {"zero_shot_compressed", "zero_shot_compressed_wrel"}
ADAPTED = {"svd_then_lora_r4", "magnitude_then_lora_r4", "uniform_half", "validation_ratio", "braca_greedy", "braca_sure",
           "braca_wrel", "random_base_control", "quant_then_lora_r4", "adalora"}


def base_weight(W, k, dense, method, bits=None, nnz=None, seed=0):
    if method == "quant_then_lora_r4":
        return quantize_rows(W, int(bits))
    if dense:
        return W
    if method == "magnitude_then_lora_r4":
        flat = W.abs().flatten()
        mask = torch.zeros_like(flat, dtype=torch.bool)
        if nnz > 0:
            mask[torch.topk(flat, nnz).indices] = True
        return (W.flatten() * mask).view_as(W)
    if k == 0:
        return torch.zeros_like(W)
    if method == "random_base_control":
        U, V = _random_factors(W.cpu(), k, seed)
        return (U @ V).to(W.device)
    U, S, Vh = torch.linalg.svd(W.double(), full_matrices=False)
    return ((U[:, :k] * S[:k]) @ Vh[:k]).float()


def distortions(source, C, row):
    plan = json.loads(row["plan"])
    num, den, rel = 0.0, 0.0, []
    for n, (k, _, dense) in plan.items():
        w = get(source, n).weight.detach().float()
        W = w.view(w.shape[0], -1).to(DEV)
        nnz = None
        if row["method"] == "magnitude_then_lora_r4":
            nnz = memory.max_nnz_for_bytes(W.shape[0], W.shape[1], (W.shape[0] * W.shape[1] if dense else (W.shape[0] + W.shape[1]) * k) * B)
        Wh = base_weight(W, int(k), bool(dense), row["method"], row.get("bits"), nnz, int(row["seed"]))
        E = W - Wh
        e = float(((E @ C[n]) * E).sum())
        t = float(((W @ C[n]) * W).sum())
        num, den = num + e, den + t
        rel.append(e / t)
    return float(np.mean(rel)), num / den


def cells(bench):
    if bench == "cifar":
        from cifar_common import CACHE, load_cifar10c, resnet18_cifar
        source = resnet18_cifar()
        source.load_state_dict(torch.load(CACHE / "checkpoints" / "resnet18_cifar10_seed0.pt", map_location="cpu", weights_only=True))
        res = ROOT / "results" / "cifar"
        runs = pd.concat([pd.read_csv(res / f / "runs_sev5_n1000.csv") for f in ("main", "v13", "adalora")], ignore_index=True)

        def data(c, s):
            x, y = load_cifar10c(c, 5, DEV)
            pool = torch.randperm(5000, generator=torch.Generator().manual_seed(s))[:1000].to(DEV)
            return x[pool]
    else:
        from speech_common import SPEECH, SpeechCNN, accuracy, norm, shift, target_sets
        cifar_adapt.set_domain(norm, shift, accuracy)
        man = json.loads((SPEECH / "manifest.json").read_text())
        source = SpeechCNN(len(man["words"]))
        source.load_state_dict(torch.load(SPEECH / "speech_cnn_seed0.pt", map_location="cpu", weights_only=True))
        res = ROOT / "results" / "speech"
        runs = pd.read_csv(res / "main" / "runs_snr0_n1000.csv")

        def data(c, s):
            t = target_sets(c, DEV)
            pool = torch.randperm(len(t["xpool"]), generator=torch.Generator().manual_seed(s))[:1000].to(DEV)
            return t["xpool"][pool]
    return source.eval(), runs, data, res


def summarize(df, res):
    """Spearman rho per cell (across budgets) and per (cell, budget) (within a budget, so the budget itself cannot
    drive the association); median, range and number of negative correlations."""
    summary = {}
    for label, sub in (("no_adaptation", df[~df.adapted]), ("adapted", df[df.adapted]),
                       ("adapted_excl_random_base", df[df.adapted & (df.method != "random_base_control")])):
        for col in ("D", "D_global"):
            for scope, keys in (("", ["corruption", "seed"]), ("_within_budget", ["corruption", "seed", "budget_frac"])):
                rho = [stats.spearmanr(g[col], g.test_acc).statistic for _, g in sub.groupby(keys)
                       if len(g) > 2 and g[col].nunique() > 1]
                if not rho:
                    continue
                rho = np.array(rho)
                summary[f"{label}_{col}{scope}"] = dict(groups=len(rho), rows_per_group=float(len(sub) / len(rho)),
                                                        median_rho=float(np.median(rho)), min_rho=float(rho.min()),
                                                        max_rho=float(rho.max()), groups_negative=int((rho < 0).sum()),
                                                        cells=len(rho), cells_negative=int((rho < 0).sum()))
    (res / "distortion_link_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="cifar", choices=["cifar", "speech"])
    ap.add_argument("--summary-only", action="store_true", help="recompute the summary from distortion_link.csv")
    a = ap.parse_args()
    if a.summary_only:
        res = ROOT / "results" / a.bench
        summarize(pd.read_csv(res / "distortion_link.csv"), res)
        return
    source, runs, data, res = cells(a.bench)
    runs = runs[runs.method.isin(NO_ADAPT | ADAPTED)].copy()
    names = conv_names(source)
    out = []
    for (c, s), grp in runs.groupby(["corruption", "seed"]):
        xtr = data(c, int(s))
        ref = copy.deepcopy(source).to(DEV)
        recalibrate_bn(ref, xtr)
        C = {n: torch.tensor(v, dtype=torch.float32, device=DEV) for n, v in
             patch_covariances(ref, names, xtr[:256], prep=DOMAIN["norm"]).items()}
        for _, r in grp.iterrows():
            d_mean, d_glob = distortions(source, C, r)
            out.append(dict(corruption=c, seed=int(s), method=r["method"], budget_frac=r["budget_frac"],
                            adapted=r["method"] in ADAPTED, D=d_mean, D_global=d_glob, test_acc=r["test_acc"]))
        print(c, s, len(grp), flush=True)
    df = pd.DataFrame(out)
    df.to_csv(res / "distortion_link.csv", index=False)
    summarize(df, res)


if __name__ == "__main__":
    main()
