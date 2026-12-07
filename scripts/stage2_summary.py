"""Paired summaries of amendments 2.4 and 2.6-2.9 and the pilots, for the morning report.

Every contrast is a paired difference over matched cells (same seed, size or corruption, cap): mean in percentage
points, 95% t interval, and win/tie/loss counts with ties at |difference| <= 0.1 points. Suites that have not run are
skipped. Writes private/handoff_2026-12-07/STAGE2_TABLES.md and diagnostic figures to private/handoff_2026-12-07/figures/.
Usage: python scripts/stage2_summary.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
UP = RES / "upgrade"
OUT = ROOT.parents[1] / "private/handoff_2026-12-07"
FIG = OUT / "figures"
TIE = .1


def paired(a, b):
    d = (a - b).dropna() * 100
    n = len(d)
    if not n:
        return None
    half = float(stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)) if n > 1 and d.std(ddof=1) > 0 else 0.
    return dict(n=n, mean=d.mean(), lo=d.mean() - half, hi=d.mean() + half,
                w=int((d > TIE).sum()), t=int((d.abs() <= TIE).sum()), l=int((d < -TIE).sum()))


def row(label, s):
    if s is None:
        return None
    return (f"| {label} | {s['n']} | {s['mean']:+.2f} | [{s['lo']:+.2f}, {s['hi']:+.2f}] | "
            f"{s['w']}/{s['t']}/{s['l']} |")


HEAD = ["| comparison | n | mean (pp) | 95% t interval | W/T/L |", "|---|---|---|---|---|"]


def section(title, lines, note=None):
    body = [l for l in lines if l]
    if not body:
        return [f"## {title}", "", "Not run or no matched rows.", ""]
    return [f"## {title}", ""] + ([note, ""] if note else []) + HEAD + body + [""]


def wide(df, index, col="method", val="test_acc"):
    return df.pivot_table(index=index, columns=col, values=val)


def load(path):
    return pd.read_csv(path) if Path(path).exists() else None


def s24():
    r = load(UP / "source_robustness/runs.csv")
    if r is None:
        return []
    w = wide(r, ["budget_frac", "source_seed", "seed", "corruption"])
    lines = []
    for cap, g in w.groupby(level="budget_frac"):
        for other in ("validation_ratio_q4", "magnitude_q4_lora_r4"):
            if other in g and "braca_quant" in g:
                lines.append(row(f"BRaCA - {other}, cap {cap:g}, all sources", paired(g["braca_quant"], g[other])))
        for src, h in g.groupby(level="source_seed"):
            if "validation_ratio_q4" in h:
                lines.append(row(f"BRaCA - validation, cap {cap:g}, source {src}", paired(h["braca_quant"], h["validation_ratio_q4"])))
    out = section("2.4 Independent ResNet-18 sources (4-bit, CIFAR-10-C)", lines,
                  f"Cells: {len(w)} of 135 cell and cap runs.")
    exact = []
    for f in sorted((UP / "source_robustness").glob("exact_*.json")):
        for e in json.loads(f.read_text()):
            exact.append(dict(file=f.stem, **e))
    if exact:
        e = pd.DataFrame(exact)
        okd = e[e.status == "ok"]
        rel = okd.gap / okd.exact.where(okd.exact > 0)
        out += ["### 2.4 Greedy versus exact frontier (allocation objective, not accuracy)", "",
                f"- Instances: {len(e)}; solved exactly: {len(okd)}; frontier limit exceeded: {int((e.status != 'ok').sum())}.",
                f"- Greedy optimal (gap <= 1e-9): {int((okd.gap <= 1e-9).sum())} of {len(okd)}.",
                f"- Relative gap: median {rel.median():.2e}, max {rel.max():.2e}.", ""]
    return out


def regimes_section(model):
    r = load(UP / f"task_shift_regimes/{model}/runs.csv")
    if r is None:
        return []
    r = r[r.status == "ok"]
    w = wide(r, ["size", "cap", "seed"])
    dense = [c for c in ("dense_q4_lora", "dense_q3_lora", "nf4_lora", "loftq4_q4", "loftq4_q3") if c in w]
    w["best_dense"] = w[dense].max(axis=1) if dense else np.nan
    lines = []
    for (size, cap), g in w.groupby(level=["size", "cap"]):
        for a, b in (("braca_share", "validation"), ("braca", "validation"), ("braca_share", "best_dense")):
            if a in g and b in g:
                lines.append(row(f"{a} - {b}, N={size}, cap {cap:g}", paired(g[a], g[b])))
    return section(f"2.6 Task shift, {model} (AG News)", lines)


def suite_vs_regimes(name, path, arm, model="distilbert", against=("validation", "braca_share", "braca")):
    s = load(path)
    base = load(UP / f"task_shift_regimes/{model}/runs.csv")
    if s is None or base is None:
        return []
    s = s[s.get("status", pd.Series("ok", index=s.index)).fillna("ok") == "ok"]
    allr = pd.concat([base[base.status == "ok"][["seed", "size", "cap", "method", "test_acc"]],
                      s[["seed", "size", "cap", "method", "test_acc"]]])
    w = wide(allr, ["size", "cap", "seed"])
    dense = [c for c in ("dense_q3_lora", "loftq4_q3") if c in w]
    w["best_dense"] = w[dense].max(axis=1) if dense else np.nan
    lines = []
    for (size, cap), g in w.groupby(level=["size", "cap"]):
        if arm not in g or g[arm].isna().all():
            continue
        for b in against:
            if b in g:
                lines.append(row(f"{arm} - {b}, N={size}, cap {cap:g}", paired(g[arm], g[b])))
    return section(name, lines)


def conv_suite(name, path, comparators):
    s = load(path)
    if s is None:
        return []
    lines = []
    for comp_path, method, label in comparators:
        c = load(comp_path)
        if c is None:
            continue
        c = c[c.method == method]
        for cap, g in s.groupby("cap"):
            cc = c[c.budget_frac.round(3) == round(cap, 3)].set_index(["corruption", "seed"]).test_acc
            gg = g.set_index(["corruption", "seed"]).test_acc
            lines.append(row(f"SNR BRaCA - {label}, cap {cap:g}", paired(gg, cc.reindex(gg.index))))
    share = s.adapter_share.describe()
    return section(name, lines, f"Adapter share of the cap: mean {share['mean']:.3f}, max {share['max']:.3f}.")


def within(name, path, contrasts):
    s = load(path)
    if s is None:
        return []
    s = s[s.status.fillna("ok") == "ok"] if "status" in s else s
    w = wide(s, ["size", "cap", "seed"])
    lines = []
    for (size, cap), g in w.groupby(level=["size", "cap"]):
        for a, b in contrasts:
            if a in g and b in g:
                lines.append(row(f"{a} - {b}, N={size}, cap {cap:g}", paired(g[a], g[b])))
    extra = None
    if {"mean_r_attention", "mean_r_mlp"} <= set(s.columns):
        t = s.groupby("method")[["mean_r_attention", "mean_r_mlp"]].mean().round(1)
        extra = "Mean adapter rank (attention / MLP): " + "; ".join(
            f"{m} {a:g}/{b:g}" for m, (a, b) in t.iterrows())
    return section(name, lines, extra)


def adalora_section():
    a = load(UP / "stage2/a29_adalora/runs.csv")
    if a is None:
        return []
    base = load(UP / "task_shift_regimes/distilbert/runs.csv")
    att = [load(RES / "pilots/p2/runs.csv"), load(UP / "stage2/a29_attention/runs.csv")]
    frames = [base[base.status == "ok"][["seed", "size", "cap", "method", "test_acc"]], a[["seed", "size", "cap", "method", "test_acc"]]]
    frames += [x[x.method == "attention_only"][["seed", "size", "cap", "method", "test_acc"]] for x in att if x is not None]
    w = wide(pd.concat(frames), ["size", "cap", "seed"])
    w = w[w.index.get_level_values("seed").isin([7001, 7002, 7003])]
    lines = []
    for (size, cap), g in w.groupby(level=["size", "cap"]):
        if "adalora" not in g or g["adalora"].isna().all():
            continue
        for b in ("adalora", "attention_only", "validation"):
            if b in g:
                lines.append(row(f"braca_share - {b}, N={size}, cap {cap:g}", paired(g["braca_share"], g[b])))
    lrs = a.ratio.astype(str).str.split("@").str[-1].value_counts().to_dict()
    return section("2.9 Tuned AdaLoRA and attention-only controls (AG News, seeds 7001-7003)", lines,
                   f"Selected AdaLoRA learning rates: {lrs}.")


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    r = load(UP / "task_shift_regimes/distilbert/runs.csv")
    if r is not None:
        w = wide(r[r.status == "ok"], ["size", "cap", "seed"])
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
        colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]
        for color, (cap, g) in zip(colors, w.groupby(level="cap")):
            sizes, means, half = [], [], []
            for size, h in g.groupby(level="size"):
                s = paired(h["braca_share"], h["validation"])
                if s:
                    sizes.append(size); means.append(s["mean"]); half.append(s["hi"] - s["mean"])
            ax.errorbar(sizes, means, yerr=half, marker="o", ms=4, lw=1.5, capsize=2, color=color, label=f"{cap:g} cap")
        ax.axhline(0, color="0.6", lw=.8)
        ax.set_xscale("log"); ax.set_xticks([200, 500, 2000]); ax.set_xticklabels(["200", "500", "2000"])
        ax.set_xlabel("adaptation examples"); ax.set_ylabel("layerwise - uniform (pp)")
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout(); fig.savefig(FIG / "a26_layerwise_minus_uniform.png", dpi=200); plt.close(fig)
    layers = load(UP / "task_shift_regimes/summary_layers.csv")
    if layers is not None:
        t = layers[layers.model == "distilbert"].groupby(["method", "kind"]).r.mean().unstack()
        fig, ax = plt.subplots(figsize=(4.2, 2.6))
        x = np.arange(len(t))
        ax.bar(x - .18, t["attention"], .34, color="#4C72B0", label="attention")
        ax.bar(x + .18, t["mlp"], .34, color="#DD8452", label="MLP")
        ax.set_xticks(x); ax.set_xticklabels(t.index, fontsize=8); ax.set_ylabel("mean adapter rank")
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout(); fig.savefig(FIG / "a26_adapter_rank_by_kind.png", dpi=200); plt.close(fig)
    s = load(UP / "source_robustness/runs.csv")
    if s is not None:
        w = wide(s, ["budget_frac", "source_seed", "seed", "corruption"])
        fig, ax = plt.subplots(figsize=(4.2, 2.6))
        for i, (src, g) in enumerate(w.groupby(level="source_seed")):
            caps, means, half = [], [], []
            for cap, h in g.groupby(level="budget_frac"):
                p = paired(h["braca_quant"], h["validation_ratio_q4"])
                if p:
                    caps.append(cap * 100 + (i - 1) * .4); means.append(p["mean"]); half.append(p["hi"] - p["mean"])
            ax.errorbar(caps, means, yerr=half, marker="o", ms=4, lw=0, elinewidth=1.2, capsize=2, label=f"source {src}")
        ax.axhline(0, color="0.6", lw=.8)
        ax.set_xlabel("cap (% of dense bytes)"); ax.set_ylabel("BRaCA - validation split (pp)")
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout(); fig.savefig(FIG / "a24_sources.png", dpi=200); plt.close(fig)


def main():
    subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts/analyze_task_shift_regimes.py")],
                   capture_output=True, text=True)
    md = ["# Stage 2 tables", "", "Paired differences in percentage points, 95% t intervals over matched cells, "
          "W/T/L with ties at |d| <= 0.1. Three seeds give wide, descriptive intervals.", ""]
    md += s24()
    md += regimes_section("distilbert") + regimes_section("decoder")
    pilot = RES / "pilots/report.md"
    if pilot.exists():
        md += ["## Pilots (exploratory, two seeds; per-seed differences)", "", pilot.read_text(encoding="utf-8"), ""]
    gates = UP / "stage2/gates.json"
    if gates.exists():
        md += ["## 2.7 gates", "", "```", gates.read_text(encoding="utf-8"), "```", ""]
    md += suite_vs_regimes("2.7 SNR one-pass BRaCA, DistilBERT AG News", UP / "stage2/a27_snr/runs.csv", "braca_snr")
    md += suite_vs_regimes("2.7 SNR one-pass BRaCA, Qwen2.5-0.5B AG News", UP / "stage2/a27_snr_decoder/runs.csv",
                           "braca_snr", model="decoder")
    md += conv_suite("2.7 SNR one-pass BRaCA, Speech Commands", UP / "stage2/a27_snr_speech/runs.csv",
                     [(RES / "speech/qbase/runs_snr0_n1000.csv", "validation_ratio_q4", "validation split")])
    md += conv_suite("2.7 SNR one-pass BRaCA, CIFAR-10-C", UP / "stage2/a27_snr_cifar/runs.csv",
                     [(RES / "cifar/qbase/runs_sev5_n1000.csv", "validation_ratio_q4", "validation split"),
                      (RES / "cifar/qbraca/runs_sev5_n1000.csv", "braca_quant", "4-bit BRaCA")])
    md += suite_vs_regimes("2.7 Mixed 3/4-bit BRaCA, DistilBERT AG News", UP / "stage2/a27_mixed/runs.csv", "braca_mixed",
                           against=("braca_share", "best_dense", "validation"))
    md += suite_vs_regimes("2.7 Mixed 3/4-bit BRaCA, Qwen2.5-0.5B", UP / "stage2/a27_mixed_decoder/runs.csv", "braca_mixed",
                           model="decoder", against=("braca_share", "best_dense", "validation"))
    md += within("2.8 SST-2, pretrained DistilBERT (5 epochs)", UP / "stage2/a28_sst2/runs.csv",
                 [("braca_share", "validation"), ("braca_share", "attention_only"), ("braca_snr", "validation"),
                  ("braca_frozen", "validation"), ("braca_share", "base_only")])
    md += within("2.8 SST-2 boundary at 10 percent", UP / "stage2/a28_sst2_boundary/runs.csv",
                 [("braca_share", "dense_q3_lora"), ("validation", "dense_q3_lora"), ("braca_share", "validation")])
    md += adalora_section()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STAGE2_TABLES.md").write_text("\n".join(md), encoding="utf-8")
    try:
        figures()
    except Exception as error:
        print("figures failed:", error)
    print("\n".join(md))


if __name__ == "__main__":
    main()
