"""Summary tables (CSV + Markdown) computed from per-run result files.

Usage: python scripts/generate_tables.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from braca.metrics import paired, summarize  # noqa: E402

RES = ROOT / "results"
TAB = RES / "tables"
TAB.mkdir(parents=True, exist_ok=True)
BUDGETED = ["braca_sure", "braca_sure_fallback", "braca_greedy", "validation_ratio", "svd_then_lora_r4", "magnitude_then_lora_r4", "quant_then_lora_r4",
            "uniform_half", "trainable_rankK", "random_base_control", "zero_shot_compressed"]
REFS = ["zero_shot_dense", "bn_recal_dense", "full_ft_dense", "lora_dense", "lora_dense_r8"]


def fallback_rows(r, adapted, fallback, val, test):
    """Validation-only fallback rule (fixed before looking at test results): keep the adapted model only
    if its validation metric is strictly higher than that of the unadapted compressed model."""
    keys = [c for c in ("dataset", "n_loc", "noise", "corruption", "severity", "budget_frac", "seed") if c in r.columns]
    a = r[r.method == adapted].set_index(keys)
    b = r[r.method == fallback].set_index(keys)
    j = a.index.intersection(b.index)
    use_a = a.loc[j, val] > b.loc[j, val]
    out = b.loc[j].copy()
    out.loc[use_a, test] = a.loc[j][use_a][test]
    out.loc[use_a, "bytes"] = a.loc[j][use_a]["bytes"]
    out["method"] = f"{adapted}_fallback"
    out["adapted_kept"] = use_a.values
    return out.reset_index()


def method_summary(r, keys, metric):
    rows = []
    for k, g in r.groupby(keys + ["method"], dropna=False):
        s = summarize(g[metric].values)
        rows.append(dict(zip(keys + ["method"], k), metric=metric, **s, bytes_mean=g.bytes.mean()))
    return pd.DataFrame(rows)


def paired_vs(r, keys, metric, ref="braca_sure", unit=("seed",)):
    rows = []
    for k, g in r.groupby(keys, dropna=False):
        a = g[g.method == ref].set_index(list(unit))[metric]
        for mth in BUDGETED:
            if mth == ref:
                continue
            b = g[g.method == mth].set_index(list(unit))[metric]
            j = a.index.intersection(b.index)
            if len(j) == 0:
                continue
            p = paired(a.loc[j].values, b.loc[j].values)
            rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), comparison=f"{ref} - {mth}", **p))
    return pd.DataFrame(rows)


def tabular():
    f = RES / "tabular" / "main" / "runs.csv"
    if not f.exists():
        return
    r = pd.read_csv(f)
    r = pd.concat([r, fallback_rows(r, "braca_sure", "zero_shot_compressed", "val_auc", "test_auc")], ignore_index=True)
    keys = ["dataset", "n_loc", "noise", "budget_frac"]
    s = method_summary(r[r.method.isin(BUDGETED)], keys, "test_auc")
    refs = method_summary(r[r.method.isin(REFS)].assign(budget_frac=-1), keys, "test_auc")
    pd.concat([s, refs]).to_csv(TAB / "tabular_summary.csv", index=False)
    pv = paired_vs(r[r.method.isin(BUDGETED)], keys, "test_auc")
    pv.to_csv(TAB / "tabular_paired_vs_braca.csv", index=False)
    # pooled over all conditions and budgets: per (condition, budget, seed) unit
    rb = r[r.method.isin(BUDGETED)]
    pooled = paired_vs(rb.assign(all="all"), ["all"], "test_auc", unit=("dataset", "n_loc", "noise", "budget_frac", "seed"))
    pooled.to_csv(TAB / "tabular_paired_pooled.csv", index=False)
    with open(TAB / "tabular_summary.md", "w") as fh:
        fh.write("# Tabular benchmark: test AUC, mean [95% t-CI] over seeds\n\n")
        for (ds, n, z), g in s.groupby(["dataset", "n_loc", "noise"]):
            fh.write(f"\n## {ds}, n_loc={n}, label noise={z}\n\n| method | " +
                     " | ".join(f"budget {b:g}" for b in sorted(g.budget_frac.unique())) + " |\n|---|" + "---|" * g.budget_frac.nunique() + "\n")
            for mth in BUDGETED:
                cells = []
                for b in sorted(g.budget_frac.unique()):
                    x = g[(g.method == mth) & (g.budget_frac == b)]
                    cells.append(f"{x['mean'].iloc[0]:.3f} [{x.ci_low.iloc[0]:.3f}, {x.ci_high.iloc[0]:.3f}]" if len(x) else "-")
                fh.write(f"| {mth} | " + " | ".join(cells) + " |\n")
            rr = refs[(refs.dataset == ds) & (refs.n_loc == n) & (refs.noise == z)]
            for _, x in rr.iterrows():
                fh.write(f"| {x.method} (unbudgeted) | {x['mean']:.3f} [{x.ci_low:.3f}, {x.ci_high:.3f}] | | |\n")
        fh.write("\n# Pooled paired differences (BRaCA minus method), unit = (condition, budget, seed)\n\n")
        fh.write(pooled[["comparison", "n", "mean", "ci_low", "ci_high", "cohen_dz", "wilcoxon_p", "wins", "ties", "losses"]].round(4).to_markdown(index=False))
    print((TAB / "tabular_summary.md").read_text())


def cifar():
    files = sorted((RES / "cifar" / "main").glob("runs_sev*_n*.csv"))
    if not files:
        return
    r = pd.concat([pd.read_csv(f) for f in files])
    keys = ["severity", "n_loc", "budget_frac"]
    # average over corruptions within a seed first (corruptions are conditions, seeds are replicates)
    m = r.groupby(["severity", "n_loc", "budget_frac", "method", "seed"], dropna=False).agg(test_acc=("test_acc", "mean"), bytes=("bytes", "mean")).reset_index()
    s = method_summary(m, keys, "test_acc")
    s.to_csv(TAB / "cifar_summary.csv", index=False)
    pc = paired_vs(r[r.method.isin(BUDGETED)], ["severity", "n_loc", "budget_frac"], "test_acc", unit=("corruption", "seed"))
    pc.to_csv(TAB / "cifar_paired_vs_braca.csv", index=False)
    by_corr = method_summary(r, ["severity", "n_loc", "budget_frac", "corruption"], "test_acc")
    by_corr.to_csv(TAB / "cifar_by_corruption.csv", index=False)
    print(s.round(4).to_string())


def synthetic():
    for suite in ("ofat", "phase"):
        f = RES / "synthetic" / suite / "selections.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f)
        out = s.groupby(["cfg_id", "K", "method"]).agg(r_mean=("r", "mean"), rel_error=("rel_error", "mean"),
                                                         regret_mean=("regret", "mean"), regret_median=("regret", "median"),
                                                         zero_regret_frac=("regret", lambda x: float(np.mean(np.asarray(x) <= 1e-12)))).reset_index()
        out.to_csv(TAB / f"synthetic_{suite}_selection.csv", index=False)
        runs = pd.read_csv(RES / "synthetic" / suite / "runs.csv")
        prem = runs.groupby("cfg_id").premise_holds.mean().rename("premise_holds_frac")
        prem.to_csv(TAB / f"synthetic_{suite}_premise.csv")
        agg = s.groupby("method").regret.agg(["mean", "median", lambda x: float(np.mean(np.asarray(x) <= 1e-12))])
        print(suite, "\n", agg, "\npremise holds (min over configs):", prem.min())


if __name__ == "__main__":
    tabular()
    cifar()
    synthetic()
