"""Summaries for amendment 2.6: paired seed differences with t intervals, win/tie/loss counts, and the per-layer
allocation diagnostic. Reads results/upgrade/task_shift_regimes/<model>/runs.csv; writes summary_pairs.csv,
summary_layers.csv and summary.md next to them."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1] / "results/upgrade/task_shift_regimes"
DENSE = ("dense_q4_lora", "dense_q3_lora", "nf4_lora", "loftq4_q4", "loftq4_q3")
TIE = 0.001  # 0.1 percentage points, as registered
CONTRASTS = (("braca_share", "validation", "primary"), ("braca", "validation", "secondary"),
             ("braca", "base_only", "secondary"), ("braca_share", "best_dense", "secondary"),
             ("braca", "best_dense", "secondary"), ("validation", "best_dense", "reference"))


def paired(a, b):
    d = (a - b).dropna()
    n = len(d)
    if n == 0:
        return dict(n=0)
    mean = float(d.mean())
    if n > 1 and d.std(ddof=1) > 0:
        half = float(stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n))
    else:
        half = 0.0
    return dict(n=n, mean_pp=100 * mean, lo_pp=100 * (mean - half), hi_pp=100 * (mean + half),
                wins=int((d > TIE).sum()), ties=int((d.abs() <= TIE).sum()), losses=int((d < -TIE).sum()))


def layer_kind(name):
    if re.search(r"(q_lin|k_lin|v_lin|out_lin|q_proj|k_proj|v_proj|o_proj)", name):
        return "attention"
    return "mlp"


def layer_depth(name):
    found = re.search(r"layers?\.(\d+)\.", name)
    return int(found.group(1)) if found else -1


def main():
    pair_rows, layer_rows, md = [], [], ["# Amendment 2.6 summary", ""]
    for model_dir in sorted(p for p in ROOT.iterdir() if (p / "runs.csv").exists()):
        runs = pd.read_csv(model_dir / "runs.csv")
        ok = runs[runs.status == "ok"]
        acc = ok.pivot_table(index=["size", "cap", "seed"], columns="method", values="test_acc")
        dense_cols = [c for c in DENSE if c in acc]
        acc["best_dense"] = acc[dense_cols].max(axis=1) if dense_cols else np.nan
        md += [f"## {model_dir.name}", "", "| size | cap | contrast | n | mean (pp) | 95% t interval | W/T/L |",
               "|---|---|---|---|---|---|---|"]
        for (size, cap), g in acc.groupby(level=["size", "cap"]):
            for a, b, role in CONTRASTS:
                if a not in g or b not in g:
                    continue
                s = paired(g[a], g[b])
                if not s["n"]:
                    continue
                pair_rows.append(dict(model=model_dir.name, size=size, cap=cap, contrast=f"{a} - {b}", role=role, **s))
                md.append(f"| {size} | {cap:g} | {a} - {b} | {s['n']} | {s['mean_pp']:+.2f} | "
                          f"[{s['lo_pp']:+.2f}, {s['hi_pp']:+.2f}] | {s['wins']}/{s['ties']}/{s['losses']} |")
        feasible = runs.groupby(["cap", "method"]).status.apply(lambda s: (s == "ok").mean()).unstack()
        md += ["", "Feasible fraction of cells by cap:", "", feasible.to_markdown(), ""]
        for _, row in ok[ok.method.isin(["braca", "braca_share", "validation"])].iterrows():
            plan = json.loads(row.plan)
            for name, (k, r, dense) in plan.items():
                layer_rows.append(dict(model=model_dir.name, method=row.method, size=row["size"], cap=row.cap,
                                       seed=row.seed, layer=name, kind=layer_kind(name), depth=layer_depth(name),
                                       k=k, r=r, dense=bool(dense)))
    pairs = pd.DataFrame(pair_rows)
    layers = pd.DataFrame(layer_rows)
    if len(pairs):
        pairs.to_csv(ROOT / "summary_pairs.csv", index=False)
    if len(layers):
        layers.to_csv(ROOT / "summary_layers.csv", index=False)
        view = layers.groupby(["model", "method", "cap", "kind"]).r.mean().unstack("kind").round(1)
        md += ["## Mean selected adapter rank by layer type", "", view.to_markdown(), ""]
        depth = layers[layers.method == "braca_share"].groupby(["model", "cap", "depth"]).r.mean().unstack("depth").round(1)
        md += ["## Share-matched BRaCA: mean adapter rank by block depth", "", depth.to_markdown(), ""]
    (ROOT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
