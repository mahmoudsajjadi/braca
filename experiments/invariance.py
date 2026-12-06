"""Function-preserving invariance test (Addendum III section 55).

For the trained tabular MLP (relu(fc2(relu(fc1(x))))), positive per-channel rescaling of the hidden units
(fc1 rows and bias times d, fc2 columns divided by d) leaves the network function unchanged. We compare the
base-only allocations and compressed accuracies produced by two gain definitions before and after rescaling:
  energy: s_l * sigma_i(W_l)^2           (protocol 1.2)
  wrel:   sigma_i(W_l S_l)^2/||W_l S_l||^2 (protocol 1.3, S_l = input covariance^(1/2))
Usage: python experiments/invariance.py
"""
from __future__ import annotations

import copy
import json
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
from braca import allocation  # noqa: E402
from tabular import B, auc_of, build, fixed_values, make_partition, plan_from, train_source  # noqa: E402
from tabular_v13 import sqrtm_psd  # noqa: E402


def gains(model, X):
    with torch.no_grad():
        inp = {"fc1": X.double().numpy(), "fc2": torch.relu(model.fc1(X)).double().numpy()}
    out = {}
    for kind in ("energy", "wrel"):
        specs = []
        for n in ("fc1", "fc2"):
            W = getattr(model, n).weight.detach().double().numpy()
            if kind == "energy":
                g = float(np.mean(inp[n] ** 2)) * np.linalg.svd(W, compute_uv=False) ** 2
            else:
                WS = W @ sqrtm_psd(inp[n].T @ inp[n] / len(inp[n]))
                g = np.linalg.svd(WS, compute_uv=False) ** 2 / np.sum(WS ** 2)
            specs.append(allocation.LayerSpec(n, W.shape[0], W.shape[1], g, np.zeros(0), min_base_rank=1))
        out[kind] = specs
    return out


def main():
    rows = []
    for dataset in ("pima", "wdbc"):
        for seed in range(5):
            d = make_partition(dataset, seed)
            src = train_source(d, seed)
            X = d["pool"][0][:50]
            rng = np.random.default_rng(seed)
            for trial in range(3):
                scale = torch.tensor(np.exp(rng.normal(0, 1.0, 128)), dtype=torch.float32)
                resc = copy.deepcopy(src)
                with torch.no_grad():
                    resc.fc1.weight.mul_(scale[:, None]); resc.fc1.bias.mul_(scale); resc.fc2.weight.div_(scale[None, :])
                    same = float((resc(d["test"][0]) - src(d["test"][0])).abs().max())
                dense_vals = sum(p.numel() for p in src.parameters())
                for frac in (0.15, 0.3):
                    alloc = int(frac * dense_vals * B) - fixed_values(src) * B
                    for kind in ("energy", "wrel"):
                        res = {}
                        for tag, m in (("orig", src), ("rescaled", resc)):
                            plan = plan_from(allocation.base_only_greedy(gains(m, X)[kind], alloc))
                            res[tag] = (plan, auc_of(build(m, plan, seed), *d["test"]))
                        rows.append(dict(dataset=dataset, seed=seed, trial=trial, budget_frac=frac, gain=kind, max_output_change=same,
                                         plan_changed=res["orig"][0] != res["rescaled"][0],
                                         k_orig=[res["orig"][0][n][0] for n in ("fc1", "fc2")],
                                         k_resc=[res["rescaled"][0][n][0] for n in ("fc1", "fc2")],
                                         auc_orig=res["orig"][1], auc_rescaled=res["rescaled"][1]))
    out = HERE.parent / "results" / "invariance"
    out.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    summ = df.groupby("gain").agg(plan_changed_frac=("plan_changed", "mean"),
                                  mean_abs_auc_change=("auc_orig", lambda s: float(np.mean(np.abs(s.values - df.loc[s.index, "auc_rescaled"].values)))),
                                  max_output_change=("max_output_change", "max"))
    print(summ)
    (out / "summary.json").write_text(summ.to_json(indent=1))


if __name__ == "__main__":
    main()
