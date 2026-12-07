"""Export every number quoted in the manuscript as a LaTeX macro computed from result files.

Writes paper/common/results_macros.tex (relative to the project root) and results/tables/macros.json.
Missing results produce the macro value "\\textbf{??}" so that an unfinished number cannot pass unnoticed.
Usage: python scripts/export_macros.py
"""
from __future__ import annotations

import html
import json
import re
import os
import pathlib
import sys

import numpy as np
import pandas as pd

from precision_diagnostics import compact_summary, diagnose

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from braca.metrics import paired  # noqa: E402

RES = ROOT / "results"
# Manuscript sources sit next to the repository in the author's project; in a standalone checkout the macros and
# LaTeX tables go to results/tables/latex/. BRACA_PAPER_DIR overrides both.
_PAPER_DIR = pathlib.Path(os.environ["BRACA_PAPER_DIR"]) if "BRACA_PAPER_DIR" in os.environ else ROOT.parents[1] / "paper"
PAPER = (_PAPER_DIR / "common" if (_PAPER_DIR / "common").is_dir() else ROOT / "results" / "tables" / "latex") / "results_macros.tex"
M: dict[str, str] = {}


def put(name, value, fmt="{:.1f}"):
    M[name] = value if isinstance(value, str) else fmt.format(value)


def denoising():
    f = RES / "denoising" / "selections.csv"
    if not f.exists():
        return
    s = pd.read_csv(f)
    sp = pd.read_csv(RES / "denoising" / "splits.csv")
    meta = json.loads((RES / "denoising" / "run_meta.json").read_text())
    put("dnSeeds", meta["seeds"], "{:d}")
    put("dnInstances", int((s.method == "sure_est_sigma").sum()), "{:,d}")
    put("dnCells", len(meta["gammas"]) * len(meta["etas"]) * len(meta["spectra"]) * len(meta["Ks"]), "{:d}")
    for m, tag in (("sure_est_sigma", "SureEst"), ("sure_true_sigma", "SureTrue"), ("merged_mp_edge", "Merged"),
                   ("task_rank", "TaskRank"), ("base_only", "BaseOnly"), ("adapter_only", "AdapterOnly")):
        x = s[s.method == m]
        put(f"dn{tag}ExactPct", 100 * np.mean(x.regret <= 1e-12))
        put(f"dn{tag}MeanRegretPct", 100 * x.regret.mean(), "{:.2f}")
        put(f"dn{tag}MaxCellRegretPct", 100 * x.groupby(["spectrum", "gamma", "eta", "K"]).regret.mean().max())
    # Fixed-split SURE unbiasedness is checked with independent noise draws (scripts/check_sure_unbiased.py);
    # the denoising study reuses one noise draw per seed across settings, so it is not used for that check.
    f = RES / "theory_checks" / "sure_unbiased.json"
    if f.exists():  # independent-draw, known-sigma check (Hansen 2018, Cor. 1)
        u = json.loads(f.read_text())["summary"]
        put("dnSureMcReps", u["reps"], "{:,d}"); put("dnSureMcComparisons", u["comparisons"], "{:d}")
        put("dnSureMcMaxRelPct", u["max_abs_rel_diff_pct"], "{:.1f}"); put("dnSureMcMaxZ", u["max_abs_z"], "{:.1f}")
        put("dnSureMcTieMaxRelPct", u["max_abs_rel_diff_pct_tie"], "{:.2f}")
    ob = s[(s.method == "oracle_best") & (s.K == 16)]
    put("dnBestRLowNoise", ob[ob.eta <= 0.3].r.mean(), "{:.0f}")
    put("dnBestRMidNoise", ob[ob.eta == 1.0].r.mean(), "{:.1f}")
    put("dnBestRHighNoise", ob[ob.eta == 3.0].r.mean(), "{:.1f}")


    audit = RES / "tables" / "allocation_audit.json"
    if audit.is_file():
        stats = json.loads(audit.read_text(encoding="utf-8"))
        put("dnAuditCloseCases", stats["within_one_percent_instances"], "{:,d}")
        put("dnAuditCloseExactPct", 100 * stats["within_one_percent_exact_selection"])
        put("dnAuditMedRegretPct", stats["median_regret_pct"], "{:.3f}")
        put("dnAuditPninetyFiveRegretPct", stats["p95_regret_pct"], "{:.3f}")
        put("dnAuditWorstRegretPct", stats["worst_regret_pct"])


    independent = RES / "denoising_independent" / "meta.json"
    if independent.is_file():
        setup = json.loads(independent.read_text(encoding="utf-8"))
        table = pd.read_csv(independent.parent / "summary.csv")
        low = table[table.eta.le(.3)]
        high = table[table.eta.eq(3)]
        medium = table[table.eta.eq(1)]
        put("dnIndCal", setup["calibration_draws"], "{:d}")
        put("dnIndEval", setup["evaluation_draws"], "{:d}")
        put("dnIndLow", len(low), "{:d}")
        put("dnIndLowWin", int(low.estimated_mean_gain_vs_base.gt(1e-12).sum()), "{:d}")
        put("dnIndHigh", len(high), "{:d}")
        put("dnIndHighZero", int(high.r_fixed.eq(0).sum()), "{:d}")
        put("dnIndMedium", len(medium), "{:d}")
        put("dnIndMediumWin", int(medium.estimated_mean_gain_vs_base.gt(1e-12).sum()), "{:d}")


def tabular():
    f = RES / "tabular" / "main" / "runs.csv"
    if not f.exists():
        return
    r = pd.read_csv(f)
    v13 = RES / "tabular" / "v13" / "runs.csv"
    if v13.exists():
        r = pd.concat([r, pd.read_csv(v13)], ignore_index=True)
    ref = "braca_wrel" if (r.method == "braca_wrel").any() else "braca_sure"
    unit = ["dataset", "n_loc", "noise", "budget_frac", "seed"]
    a = r[r.method == ref].set_index(unit).test_auc
    put("tabUnits", len(a), "{:d}")
    rows = []
    for m, tag in (("braca_sure", "Sure"), ("validation_ratio", "Val"), ("uniform_half", "Unif"),
                   ("magnitude_then_lora_r4", "Mag"), ("svd_then_lora_r4", "Svd"), ("quant_then_lora_r4", "Quant"),
                   ("trainable_rankK", "RankK"), ("random_base_control", "Rand"), ("zero_shot_compressed", "ZeroC"),
                   ("braca_greedy", "Greedy")):
        if m == ref:
            continue
        b = r[r.method == m].set_index(unit).test_auc
        j = a.index.intersection(b.index)
        p = paired(a.loc[j].values, b.loc[j].values)
        # The budgets of one (dataset, n_loc, noise, seed) share data and initialisation, so the interval is a
        # t-interval over seed clusters (budget-averaged differences); W/T/L still counts units.
        dc = (a.loc[j] - b.loc[j]).groupby(level=["dataset", "n_loc", "noise", "seed"]).mean()
        c = paired(dc.values, np.zeros(len(dc)))
        put(f"tab{tag}Diff", p["mean"], "{:+.3f}"); put(f"tab{tag}DiffU", abs(p["mean"]), "{:.3f}")
        put(f"tab{tag}Lo", c["ci_low"], "{:+.3f}")
        put(f"tab{tag}Hi", c["ci_high"], "{:+.3f}")
        put(f"tab{tag}UnitLo", p["ci_low"], "{:+.3f}")
        put(f"tab{tag}UnitHi", p["ci_high"], "{:+.3f}")
        put(f"tab{tag}N", len(j), "{:d}")
        put(f"tab{tag}Clusters", len(dc), "{:d}")
        if m != "braca_greedy":  # internal v1.2 variant: macros kept, not shown in the table
            rows.append((m, dict(p, ci_low=c["ci_low"], ci_high=c["ci_high"], n=len(j))))
    put("tabClusters", int(a.groupby(level=["dataset", "n_loc", "noise", "seed"]).ngroups), "{:d}")
    tk = r[r.method == "trainable_rankK"].trainable.mean() / r[r.method == ref].trainable.mean()
    put("tabRankKTrainRatio", tk, "{:.1f}")
    TABULAR_ROWS[:] = rows


TABULAR_ROWS: list = []
CF_EX_SHIFT: list = []


def memory():
    f = RES / "memory" / "measured.csv"
    if not f.exists():
        return
    m = pd.read_csv(f).set_index("representation")
    MiB = 2 ** 20
    dense = m.loc["dense (full fine-tuning)"]
    lr = m[m.index.str.startswith("low-rank base + adapter")]
    put("memDenseSerMiB", dense.serialized_bytes / MiB)
    put("memLowSerMiBTen", m.loc["low-rank base + adapter, budget 0.1"].serialized_bytes / MiB, "{:.2f}")
    put("memTrainDenseMiB", dense.gpu_peak_train_step_b128 / MiB, "{:.0f}")
    put("memTrainLowMinMiB", lr.gpu_peak_train_step_b128.min() / MiB, "{:.0f}")
    put("memTrainLowMaxMiB", lr.gpu_peak_train_step_b128.max() / MiB, "{:.0f}")
    put("memInferDenseBsixtyfourMiB", dense.gpu_peak_infer_b64 / MiB, "{:.0f}")
    put("memInferLowBsixtyfourMiB", lr.gpu_peak_infer_b64.max() / MiB, "{:.0f}")
    put("memLatDenseGpuOne", dense.gpu_lat_b1_median_ms)
    put("memLatLowGpuOneMin", lr.gpu_lat_b1_median_ms.min())
    put("memLatLowGpuOneMax", lr.gpu_lat_b1_median_ms.max())
    put("memLatDenseCpuOne", dense.cpu1_lat_b1_median_ms)
    put("memLatLowCpuOneMin", lr.cpu1_lat_b1_median_ms.min())
    put("memLatLowCpuOneMax", lr.cpu1_lat_b1_median_ms.max())
    put("memTrainableRatio", dense.trainable_params / m.loc["low-rank base + adapter, budget 0.1"].trainable_params, "{:.0f}")
    a = pd.read_csv(RES / "memory" / "analytical.csv")
    x = a[(a.representation == "magnitude base + LoRA r=4") & (a.budget_frac == 0.1)].iloc[0]
    put("memMagIdxPct", 100 * x.base_indices_and_metadata / (x.base_values + x.base_indices_and_metadata), "{:.0f}")


def synthetic():
    for suite, tag in (("phase", "Ph"), ("ofat", "Of")):
        f = RES / "synthetic" / suite / "selections.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f)
        runs = pd.read_csv(RES / "synthetic" / suite / "runs.csv")
        put(f"sy{tag}PremisePct", 100 * runs.premise_holds.mean())
        ok = runs.premise_holds.astype(bool)
        put(f"sy{tag}Solves", len(runs), "{:,d}")
        put(f"sy{tag}PremiseFail", int((~ok).sum()), "{:d}")
        bad = sorted(runs.loc[~ok, "cfg_id"].unique()) if "cfg_id" in runs else []
        put(f"sy{tag}PremiseFailCfg", ", ".join(b.replace("_", " ") for b in bad) if bad else "none")
        for m, mt in (("braca", "Braca"), ("validation", "Val"), ("base_only", "Base"), ("adapter_only", "Adapt"), ("half_half", "Half")):
            x = s[s.method == m]
            put(f"sy{tag}{mt}MeanRegretPct", 100 * x.regret.mean())
            put(f"sy{tag}{mt}ExactPct", 100 * np.mean(x.regret <= 1e-12))


def cifar_runs():
    files = [f for d in ("main", "v13", "adalora") for f in sorted((RES / "cifar" / d).glob("runs_sev*_n*.csv"))]
    return pd.concat([pd.read_csv(f) for f in files]) if files else None


CF_METHODS = (("braca_wrel", "Wrel"), ("braca_sure", "Braca"), ("quant_then_lora_r4", "Quant"), ("validation_ratio", "Val"),
              ("svd_then_lora_r4", "Svd"), ("trainable_rankK", "RankK"), ("magnitude_then_lora_r4", "Mag"),
              ("zero_shot_compressed", "ZeroC"), ("random_base_control", "Rand"), ("uniform_half", "Unif"), ("adalora", "Ada"))


def cifar():
    r = cifar_runs()
    if r is None:
        return
    put("cfCells", r[r.method == "braca_sure"].groupby(["corruption", "seed"]).ngroups, "{:d}")
    put("cfCellsWrel", r[r.method == "braca_wrel"].groupby(["corruption", "seed"]).ngroups, "{:d}")
    for frac, ft in ((0.1, "Ten"), (0.2, "Twenty"), (0.35, "Thirtyfive")):
        x = r[r.budget_frac == frac]
        for m, mt in CF_METHODS:
            v = x[x.method == m].test_acc
            if len(v):
                put(f"cf{mt}{ft}", 100 * v.mean())
    for m, mt in (("bn_recal_dense", "BnRecal"), ("full_ft_dense", "FullFt"), ("lora_dense_r8", "Lora"), ("zero_shot_dense", "ZeroDense")):
        put(f"cf{mt}", 100 * r[r.method == m].test_acc.mean())
    unit = ["corruption", "seed", "budget_frac"]
    a = r[r.method == "braca_wrel"].set_index(unit).test_acc
    for m, mt in CF_METHODS[1:]:
        b = r[r.method == m].set_index(unit).test_acc
        j = a.index.intersection(b.index)
        if len(j) < 2:
            continue
        p = paired(100 * a.loc[j].values, 100 * b.loc[j].values)
        put(f"cfD{mt}", p["mean"], "{:+.1f}"); put(f"cfD{mt}Lo", p["ci_low"], "{:+.1f}"); put(f"cfD{mt}Hi", p["ci_high"], "{:+.1f}")
        put(f"cfD{mt}W", f"{p['wins']}/{p['ties']}/{p['losses']}")
        jj = [i for i in j if not (i[0] == "gaussian_noise" and i[1] == 0)]  # exclude the cell that informed v1.3
        if len(jj) >= 2:
            q = paired(100 * a.loc[jj].values, 100 * b.loc[jj].values)
            put(f"cfD{mt}Ex", q["mean"], "{:+.1f}")
        # per-budget paired comparison (the effect depends on the budget)
        for frac, ft in ((0.1, "Ten"), (0.2, "Twenty"), (0.35, "Thirtyfive")):
            jb = [i for i in j if i[2] == frac]
            if len(jb) < 2:
                continue
            q = paired(100 * a.loc[jb].values, 100 * b.loc[jb].values)
            put(f"cfD{mt}{ft}", q["mean"], "{:+.1f}"); put(f"cfD{mt}{ft}U", abs(q["mean"]), "{:.1f}"); put(f"cfD{mt}{ft}Lo", q["ci_low"], "{:+.1f}")
            put(f"cfD{mt}{ft}Hi", q["ci_high"], "{:+.1f}")
            put(f"cfD{mt}{ft}W", f"{q['wins']}/{q['ties']}/{q['losses']}")
            jx = [i for i in jb if not (i[0] == "gaussian_noise" and i[1] == 0)]
            if len(jx) >= 2:
                ex = paired(100 * a.loc[jx].values, 100 * b.loc[jx].values)["mean"]
                put(f"cfD{mt}{ft}Ex", ex, "{:+.1f}")
                CF_EX_SHIFT.append(abs(ex - q["mean"]))
    put("cfPairs", len(a), "{:d}")
    if CF_EX_SHIFT:
        put("cfMaxExShift", float(np.ceil(10 * max(CF_EX_SHIFT)) / 10), "{:.1f}")  # rounded up: "no more than"
    put("cfPairsPerBudget", int((a.index.get_level_values(2) == 0.1).sum()), "{:d}")
    # how often BRaCA (activation-aware) is the best compressed method per cell and budget
    comp = [m for m, _ in CF_METHODS if m not in ("random_base_control",)] + ["braca_greedy"]
    x = r[r.method.isin(comp)].pivot_table(index=unit, columns="method", values="test_acc")
    for frac, ft in ((0.1, "Ten"), (0.2, "Twenty"), (0.35, "Thirtyfive")):
        xb = x[x.index.get_level_values(2) == frac]
        put(f"cfWrelBest{ft}", int((xb.idxmax(axis=1) == "braca_wrel").sum()), "{:d}")
        q = r[(r.method == "quant_then_lora_r4") & (r.budget_frac == frac)]
        w = r[(r.method == "braca_wrel") & (r.budget_frac == frac)]
        if len(q) and len(w):
            put(f"cfQuantBits{ft}", int(q.bits.iloc[0]), "{:d}")
            put(f"cfQuantByteShare{ft}", 100 * q.bytes.mean() / w.bytes.mean(), "{:.0f}")
    w = r[r.method == "braca_wrel"]
    if "selection_seconds" in w and len(w):
        put("cfWrelSelMin", w.groupby(["corruption", "seed"]).selection_seconds.first().median() / 60, "{:.0f}")


# Added CIFAR-10-C budgets, kept apart so the pooled 10/20/35% macros are unchanged:
# protocol 1.6 (5%, results/cifar/b05) and 1.7 (8%, 12.5%; results/cifar/b08, b125).
EXTRA = (("b05", 0.05, "Five"), ("b08", 0.08, "Eight"), ("b125", 0.125, "TwelveHalf"))


def extra_runs(tag):
    files = sorted((RES / "cifar" / tag).glob("runs_sev*_n*.csv"))
    return pd.concat([pd.read_csv(f) for f in files]) if files else None


def extra_meta(tag):
    f = sorted((RES / "cifar" / tag).glob("meta_sev*_n*.json"))
    return json.loads(f[0].read_text()) if f else None


def cifar5_runs():
    return extra_runs("b05")


CF5_METHODS = (("braca_wrel", "Wrel"), ("validation_ratio", "Val"), ("magnitude_then_lora_r4", "Mag"), ("adalora", "Ada"),
               ("svd_then_lora_r4", "Svd"), ("uniform_half", "Unif"), ("zero_shot_compressed", "ZeroC"),
               ("quant_then_lora_r4", "Quant"))


def quant_feasible(tag):
    m = extra_meta(tag)
    return bool(m["quant_feasible_bits"]) if m else True


def cifar5_quant_feasible():
    return quant_feasible("b05")


def cell5(r5, m, feasible):
    """Added-budget column entry: mean accuracy, 'n/f' for a quantized base that cannot fit the cap, '--' if not run."""
    v = 100 * r5[r5.method == m].test_acc
    if len(v):
        return f"{v.mean():.1f}"
    return "n/f" if (m == "quant_then_lora_r4" and not feasible) else "--"


def extra_cells(m):
    """Entries of the added-budget columns (5, 8, 12.5%) that have results, in budget order."""
    out = {}
    for tag, frac, _ in EXTRA:
        r = extra_runs(tag)
        if r is not None:
            out[frac] = cell5(r, m, quant_feasible(tag))
    return out


def cifar_extra():
    for tag, frac, ft in EXTRA:
        r = extra_runs(tag)
        if r is None:
            continue
        unit = ["corruption", "seed"]
        put(f"cf{ft}Cells", r[r.method == "braca_wrel"].groupby(unit).ngroups, "{:d}")
        meta = extra_meta(tag)
        if meta:
            put(f"cf{ft}CapMiB", meta["budget_bytes"] / 2 ** 20, "{:.2f}")
            need = {int(k): v for k, v in meta["quant_lora_r4_bytes_by_bits"].items()}
            put(f"cf{ft}QuantTwoBitMiB", need[2] / 2 ** 20, "{:.2f}")
            put(f"cf{ft}QuantFeasible", "yes" if meta["quant_feasible_bits"] else "no", "{}")
            if ft == "Five":
                put("cfQuantFourBitMiB", need[4] / 2 ** 20, "{:.2f}")
                put("cfQuantThreeBitMiB", need[3] / 2 ** 20, "{:.2f}")
        q = r[r.method == "quant_then_lora_r4"]
        if len(q):
            put(f"cfQuantBits{ft}", int(q.bits.iloc[0]), "{:d}")
        put(f"cf{ft}WrelMiB", r[r.method == "braca_wrel"].bytes.mean() / 2 ** 20, "{:.1f}")
        for m, mt in CF5_METHODS:
            v = r[r.method == m].test_acc
            if len(v):
                put(f"cf{mt}{ft}", 100 * v.mean())
        a = r[r.method == "braca_wrel"].set_index(unit).test_acc
        for m, mt in CF5_METHODS[1:]:
            b = r[r.method == m].set_index(unit).test_acc
            j = a.index.intersection(b.index)
            if len(j) < 2:
                continue
            q = paired(100 * a.loc[j].values, 100 * b.loc[j].values)
            put(f"cfD{mt}{ft}", q["mean"], "{:+.1f}"); put(f"cfD{mt}{ft}U", abs(q["mean"]), "{:.1f}")
            put(f"cfD{mt}{ft}Lo", q["ci_low"], "{:+.1f}"); put(f"cfD{mt}{ft}Hi", q["ci_high"], "{:+.1f}")
            put(f"cfD{mt}{ft}W", f"{q['wins']}/{q['ties']}/{q['losses']}")
        comp = [m for m, _ in CF5_METHODS]
        x = r[r.method.isin(comp)].pivot_table(index=unit, columns="method", values="test_acc")
        put(f"cfWrelBest{ft}", int((x.idxmax(axis=1) == "braca_wrel").sum()), "{:d}")
        put(f"cf{ft}Compared", len([m for m in comp if m in x.columns]), "{:d}")
        best = x.drop(columns="braca_wrel").mean().idxmax()
        short = {"validation_ratio": "the validation selected split", "magnitude_then_lora_r4": "magnitude pruning with LoRA",
                 "quant_then_lora_r4": "quantization with LoRA", "svd_then_lora_r4": "SVD with LoRA", "adalora": "SVD with AdaLoRA",
                 "uniform_half": "the uniform split", "zero_shot_compressed": "no adaptation"}
        put(f"cfBestOther{ft}Name", short[best], "{}")


# Protocol 1.9: BRaCA with a quantized base (results/cifar/qbraca), compared cell by cell with the methods of the
# same budget; kept apart from the pooled statistics.
QB_FRACS = ((0.05, "Five"), (0.08, "Eight"), (0.10, "Ten"), (0.125, "TwelveHalf"), (0.20, "Twenty"))


def qbraca_runs():
    return extra_runs("qbraca")


def budget_runs(frac):
    """All fp32-protocol runs of one CIFAR-10-C budget (added-budget file or the main/v13/adalora files)."""
    for tag, fr, _ in EXTRA:
        if abs(fr - frac) < 1e-9:
            return extra_runs(tag)
    r = cifar_runs()
    return r[(r.budget_frac - frac).abs() < 1e-9]


def qb_cell(frac):
    q = qbraca_runs()
    if q is None:
        return None
    v = 100 * q[(q.budget_frac - frac).abs() < 1e-9].test_acc
    return f"{v.mean():.1f}" if len(v) else "--"


QB_VS = (("braca_wrel", "Wrel"), ("quant_then_lora_r4", "Quant"), ("magnitude_then_lora_r4", "Mag"), ("validation_ratio", "Val"))
QB_COMPARED = ("braca_wrel", "validation_ratio", "magnitude_then_lora_r4", "quant_then_lora_r4", "svd_then_lora_r4", "adalora",
               "uniform_half")


def cifar_qbraca():
    q = qbraca_runs()
    if q is None:
        return
    unit = ["corruption", "seed"]
    put("cfQbBits", int(q.bits.iloc[0]), "{:d}")
    put("cfQbCells", q[(q.budget_frac - 0.1).abs() < 1e-9].groupby(unit).ngroups, "{:d}")
    put("cfQbRuns", len(q), "{:d}")
    put("cfQbReused", int((q.reused_from_diag.astype(str) == "True").sum()), "{:d}")
    shp = RES / "cifar" / "qbraca" / "conv_shapes.json"
    if shp.exists():
        put("cfQbLayers", len(json.loads(shp.read_text())["layers"]), "{:d}")
    for frac, ft in QB_FRACS:
        caps = q[(q.budget_frac - frac).abs() < 1e-9].budget_bytes
        if len(caps):
            put(f"cfQb{ft}CapMiB", caps.iloc[0] / 2 ** 20, "{:.2f}")
    lead = []
    for frac, ft in QB_FRACS:
        qf = q[(q.budget_frac - frac).abs() < 1e-9]
        if qf.empty:
            continue
        r = budget_runs(frac)
        r = r[r.n_loc == 1000] if "n_loc" in r else r
        put(f"cfQb{ft}", (100 * qf.test_acc).mean())  # same arithmetic as the table cell
        put(f"cfQb{ft}MiB", qf.bytes.mean() / 2 ** 20, "{:.2f}")
        put(f"cfQb{ft}Dense", qf.n_dense.mean(), "{:.1f}")
        a = qf.set_index(unit).test_acc
        for m, mt in QB_VS:
            b = r[r.method == m].set_index(unit).test_acc
            j = a.index.intersection(b.index)
            if len(j) < 2:
                continue
            s = paired(100 * a.loc[j].values, 100 * b.loc[j].values)
            put(f"cfDQb{mt}{ft}", s["mean"], "{:+.1f}"); put(f"cfDQb{mt}{ft}U", abs(s["mean"]), "{:.1f}")
            put(f"cfDQb{mt}{ft}Lo", s["ci_low"], "{:+.1f}"); put(f"cfDQb{mt}{ft}Hi", s["ci_high"], "{:+.1f}")
            put(f"cfDQb{mt}{ft}W", f"{s['wins']}/{s['ties']}/{s['losses']}")
        x = r[r.method.isin(QB_COMPARED)].pivot_table(index=unit, columns="method", values="test_acc")
        x = x.join(a.rename("braca_quant"), how="inner")
        best = int((x.idxmax(axis=1) == "braca_quant").sum())
        put(f"cfQbBest{ft}", best, "{:d}")
        if best == len(x):
            lead.append(frac)
    words = {0.05: "5", 0.08: "8", 0.10: "10", 0.125: "12.5", 0.20: "20"}
    put("cfQbLeadBudgets", ", ".join(words[f] for f in lead[:-1]) + (" and " if len(lead) > 1 else "") + (words[lead[-1]] if lead else "none"),
        "{}")
    put("cfQbLeadCount", len(lead), "{:d}")


# Protocol 1.8: scarce local data (n_loc = 250) at 8% and 10%, against the n_loc = 1000 runs of the same cells.
SCARCE = (("n250_b08", 0.08, "Eight"), ("n250_b10", 0.10, "Ten"))
NS_METHODS = (("braca_wrel", "Wrel"), ("validation_ratio", "Val"), ("quant_then_lora_r4", "Quant"),
              ("magnitude_then_lora_r4", "Mag"), ("svd_then_lora_r4", "Svd"), ("adalora", "Ada"))


def scarce_pair(frac):
    """(n = 250 runs, n = 1000 runs) of one budget, or None if the n = 250 run is missing."""
    tag = dict((f, t) for t, f, _ in SCARCE)[frac]
    files = sorted((RES / "cifar" / tag).glob("runs_sev*_n250.csv"))
    if not files:
        return None
    small = pd.read_csv(files[0])
    big = extra_runs("b08") if frac == 0.08 else cifar_runs()
    return small, big[big.budget_frac == frac]


def cifar_scarce():
    unit = ["corruption", "seed"]
    rows = []
    for tag, frac, ft in SCARCE:
        pr = scarce_pair(frac)
        if pr is None:
            continue
        small, big = pr
        put(f"cf{ft}NsCells", small[small.method == "braca_wrel"].groupby(unit).ngroups, "{:d}")
        for m, mt in NS_METHODS:
            v = small[small.method == m].test_acc
            if len(v):
                put(f"cf{mt}{ft}Ns", 100 * v.mean())
        a = small[small.method == "braca_wrel"].set_index(unit).test_acc
        a1 = big[big.method == "braca_wrel"].set_index(unit).test_acc
        for m, mt in NS_METHODS[1:]:
            b = small[small.method == m].set_index(unit).test_acc
            j = a.index.intersection(b.index)
            if len(j) < 2:
                continue
            q = paired(100 * a.loc[j].values, 100 * b.loc[j].values)
            put(f"cfD{mt}{ft}Ns", q["mean"], "{:+.1f}"); put(f"cfD{mt}{ft}NsU", abs(q["mean"]), "{:.1f}")
            put(f"cfD{mt}{ft}NsLo", q["ci_low"], "{:+.1f}"); put(f"cfD{mt}{ft}NsHi", q["ci_high"], "{:+.1f}")
            put(f"cfD{mt}{ft}NsW", f"{q['wins']}/{q['ties']}/{q['losses']}")
            # change of BRaCA's margin from n = 1000 to n = 250 in the same cells (positive: the margin widened)
            b1 = big[big.method == m].set_index(unit).test_acc
            jj = j.intersection(a1.index).intersection(b1.index)
            if len(jj) >= 2:
                c = paired(100 * (a.loc[jj] - b.loc[jj]).values, 100 * (a1.loc[jj] - b1.loc[jj]).values)
                put(f"cfD{mt}{ft}NsChg", c["mean"], "{:+.1f}"); put(f"cfD{mt}{ft}NsChgU", abs(c["mean"]), "{:.1f}")
                put(f"cfD{mt}{ft}NsChgLo", c["ci_low"], "{:+.1f}"); put(f"cfD{mt}{ft}NsChgHi", c["ci_high"], "{:+.1f}")
                put(f"cfD{mt}{ft}NsChgW", f"{c['wins']}/{c['ties']}/{c['losses']}")
        x = small[small.method.isin([m for m, _ in NS_METHODS])].pivot_table(index=unit, columns="method", values="test_acc")
        put(f"cfWrelBest{ft}Ns", int((x.idxmax(axis=1) == "braca_wrel").sum()), "{:d}")
        q = small[small.method == "quant_then_lora_r4"]
        if len(q):
            put(f"cfQuantBits{ft}Ns", int(q.bits.iloc[0]), "{:d}")
        rows.append((frac, small, big))
    if not rows:
        return
    qb1, qbs = qbraca_runs(), qbraca_n250_runs()
    if qbs is not None:
        if (qbs.budget_frac - 0.05).abs().lt(1e-9).any():
            rows.insert(0, (0.05, qbs.iloc[0:0], extra_runs("b05")))
        rows = [(f, pd.concat([sm, qbs[(qbs.budget_frac - f).abs() < 1e-9]]),
                 pd.concat([bg, qb1[(qb1.budget_frac - f).abs() < 1e-9]]) if qb1 is not None else bg) for f, sm, bg in rows]
    matched_small = cifar_extension("qbase_n250", 250)
    matched_big = qbase_runs()
    if matched_small is not None and matched_big is not None:
        rows = [(f, pd.concat([sm, matched_small[matched_small.budget_frac.eq(f)]]),
                 pd.concat([bg, matched_big[matched_big.budget_frac.eq(f)]])) for f, sm, bg in rows]
    nice = {"braca_wrel": "BRaCA", **({"braca_quant": f"BRaCA, {int(qbs.bits.iloc[0])}-bit base"} if qbs is not None else {}),
            "validation_ratio": "Validation split" if qbs is not None else "Validation selected split",
            "quant_then_lora_r4": "Quantized + LoRA", "magnitude_then_lora_r4": "Magnitude + LoRA",
            "svd_then_lora_r4": "SVD + LoRA", "adalora": "SVD + AdaLoRA"}
    if matched_small is not None and matched_big is not None:
        nice["validation_ratio_q4"] = "Validation split, 4-bit base"
        nice["magnitude_q4_lora_r4"] = "Magnitude + LoRA, 4-bit base"
    body = []
    for m, lab in nice.items():
        cells = []
        for frac, small, big in rows:
            for x in (big, small):
                v = 100 * x[x.method == m].test_acc
                nf = m == "quant_then_lora_r4" and frac < 0.06 and x is big
                cells.append(f"{v.mean():.1f}" if len(v) else ("n/f" if nf else "--"))
        body.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    nb = len(rows)
    head = ("\\begin{tabular}{@{}l" + "cc" * nb + "@{}}\\toprule\n & "
            + " & ".join(f"\\multicolumn{{2}}{{c}}{{{100 * f:g}\\% budget}}" for f, _, _ in rows) + " \\\\\n"
            + "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(nb)) + "\n"
            + "Local images & " + " & ".join(["1000 & 250"] * nb) + " \\\\\\midrule\n")
    (PAPER.parent / "tab_scarce.tex").write_text(head + "\n".join(body) + "\n\\bottomrule\\end{tabular}\n", encoding="utf-8")


def qbraca_n250_runs():
    return extra_runs("qbraca_n250")


def cifar_qbraca_scarce():
    """Protocol 1.11: 4-bit BRaCA with 250 local images, against the n = 250 runs (8, 10%) and its own n = 1000 runs."""
    qs, q1 = qbraca_n250_runs(), qbraca_runs()
    if qs is None or q1 is None:
        return
    unit = ["corruption", "seed"]
    for frac, ft in ((0.05, "Five"), (0.08, "Eight"), (0.10, "Ten")):
        a = qs[(qs.budget_frac - frac).abs() < 1e-9].set_index(unit).test_acc
        if a.empty:
            continue
        a1 = q1[(q1.budget_frac - frac).abs() < 1e-9].set_index(unit).test_acc
        put(f"cfQb{ft}Ns", 100 * a.mean())
        j = a.index.intersection(a1.index)
        put(f"cfQbDrop{ft}Ns", 100 * (a1.loc[j] - a.loc[j]).mean())
        pr = scarce_pair(frac) if frac in dict((f, t) for t, f, _ in SCARCE) else None
        if pr is None:
            continue
        small, big = pr
        w, w1 = small[small.method == "braca_wrel"].set_index(unit).test_acc, big[big.method == "braca_wrel"].set_index(unit).test_acc
        jj = j.intersection(w.index).intersection(w1.index)
        put(f"cfWrelDrop{ft}Ns", 100 * (w1.loc[jj] - w.loc[jj]).mean())
        for m, mt in (("braca_wrel", "Wrel"), ("validation_ratio", "Val"), ("quant_then_lora_r4", "Quant"),
                      ("magnitude_then_lora_r4", "Mag")):
            b = small[small.method == m].set_index(unit).test_acc
            k = a.index.intersection(b.index)
            if len(k) < 2:
                continue
            t = paired(100 * a.loc[k].values, 100 * b.loc[k].values)
            put(f"cfDQb{mt}{ft}Ns", t["mean"], "{:+.1f}"); put(f"cfDQb{mt}{ft}NsU", abs(t["mean"]), "{:.1f}")
            put(f"cfDQb{mt}{ft}NsLo", t["ci_low"], "{:+.1f}"); put(f"cfDQb{mt}{ft}NsHi", t["ci_high"], "{:+.1f}")
            put(f"cfDQb{mt}{ft}NsW", f"{t['wins']}/{t['ties']}/{t['losses']}")
        x = small[small.method.isin([m for m, _ in NS_METHODS])].pivot_table(index=unit, columns="method", values="test_acc")
        x = x.join(a.rename("braca_quant"), how="inner")
        put(f"cfQbBest{ft}Ns", int((x.idxmax(axis=1) == "braca_quant").sum()), "{:d}")


def speech_qbraca():
    """Protocol 1.10: 4-bit BRaCA on Speech Commands against the protocol 1.5 runs of the same cells."""
    f = RES / "speech" / "qbraca" / "runs_snr0_n1000.csv"
    rs = speech_runs()
    if not f.exists() or rs is None:
        return
    q = pd.read_csv(f)
    unit = ["corruption", "seed"]
    put("spQbCells", q[(q.budget_frac - 0.1).abs() < 1e-9].groupby(unit).ngroups, "{:d}")
    comp = ("braca_wrel", "validation_ratio", "magnitude_then_lora_r4", "quant_then_lora_r4", "svd_then_lora_r4", "adalora",
            "uniform_half")
    for frac, ft in ((0.10, "Ten"), (0.20, "Twenty"), (0.35, "Thirtyfive")):
        a = q[(q.budget_frac - frac).abs() < 1e-9].set_index(unit).test_acc
        if a.empty:
            continue
        r = rs[(rs.budget_frac - frac).abs() < 1e-9]
        put(f"spQb{ft}", 100 * a.mean())
        for m, mt in (("braca_wrel", "Wrel"), ("quant_then_lora_r4", "Quant"), ("magnitude_then_lora_r4", "Mag"),
                      ("validation_ratio", "Val")):
            b = r[r.method == m].set_index(unit).test_acc
            k = a.index.intersection(b.index)
            if len(k) < 2:
                continue
            t = paired(100 * a.loc[k].values, 100 * b.loc[k].values)
            put(f"spDQb{mt}{ft}", t["mean"], "{:+.1f}"); put(f"spDQb{mt}{ft}U", abs(t["mean"]), "{:.1f}")
            put(f"spDQb{mt}{ft}Lo", t["ci_low"], "{:+.1f}"); put(f"spDQb{mt}{ft}Hi", t["ci_high"], "{:+.1f}")
            put(f"spDQb{mt}{ft}W", f"{t['wins']}/{t['ties']}/{t['losses']}")
        x = r[r.method.isin(comp)].pivot_table(index=unit, columns="method", values="test_acc").join(a.rename("braca_quant"), how="inner")
        put(f"spQbBest{ft}", int((x.idxmax(axis=1) == "braca_quant").sum()), "{:d}")
        bo = x.drop(columns="braca_quant").mean().idxmax()
        short = {"validation_ratio": "the validation selected split", "magnitude_then_lora_r4": "magnitude pruning with LoRA",
                 "quant_then_lora_r4": "a quantized base with LoRA", "svd_then_lora_r4": "SVD with LoRA",
                 "adalora": "SVD with AdaLoRA", "uniform_half": "the uniform split", "braca_wrel": "fp32 BRaCA"}
        put(f"spQbBestOther{ft}Name", short[bo], "{}")
        b = r[r.method == bo].set_index(unit).test_acc
        k = a.index.intersection(b.index)
        t = paired(100 * a.loc[k].values, 100 * b.loc[k].values)
        put(f"spDQbBest{ft}", t["mean"], "{:+.1f}"); put(f"spDQbBest{ft}U", abs(t["mean"]), "{:.1f}")
        put(f"spDQbBest{ft}Lo", t["ci_low"], "{:+.1f}"); put(f"spDQbBest{ft}Hi", t["ci_high"], "{:+.1f}")
        put(f"spDQbBest{ft}W", f"{t['wins']}/{t['ties']}/{t['losses']}")



def speech_qbase_runs():
    source = RES / "speech" / "qbase" / "runs_snr0_n1000.csv"
    if not source.is_file():
        return None
    if not source.with_name("meta_snr0_n1000.json").is_file():
        raise RuntimeError("Speech matched precision baselines must finish before exporting their results")
    return pd.read_csv(source)


def speech_matched_precision():
    baselines = speech_qbase_runs()
    source = RES / "speech" / "qbraca" / "runs_snr0_n1000.csv"
    if baselines is None or not source.is_file():
        return
    braca = pd.read_csv(source)
    unit = ["corruption", "seed"]
    for fraction, tag in ((0.10, "Ten"), (0.20, "Twenty"), (0.35, "Thirtyfive")):
        current = baselines[baselines.budget_frac.eq(fraction)]
        a = braca[braca.budget_frac.eq(fraction)].set_index(unit).test_acc
        for method, label in (("validation_ratio_q4", "Val"), ("magnitude_q4_lora_r4", "Mag")):
            b = current[current.method.eq(method)].set_index(unit).test_acc
            put(f"spPm{label}{tag}", 100 * b.mean())
            _paired_put(f"spPmD{label}{tag}", a, b)
        selected = current[current.method.eq("validation_ratio_q4")]
        put(f"spPmZero{tag}", int(selected.selected_ratio.eq(0).sum()), "{:d}")

def speech_runs():
    f = RES / "speech" / "main" / "runs_snr0_n1000.csv"
    return pd.read_csv(f) if f.exists() else None


def speech():
    """Speech Commands under 0 dB background noise: same statistics as the CIFAR block, prefix 'sp'."""
    f = RES / "speech" / "source_training.json"
    if f.exists():
        s = json.loads(f.read_text())
        put("spSourceClean", 100 * s["clean_test_acc"])
        put("spSourceZeroNoisy", 100 * np.mean([v["test"] for v in s["zero_shot_noisy"].values()]))
        put("spParamsK", s["params"] / 1e3, "{:.0f}")
        put("spTestClips", s["manifest"]["counts"]["test"]["clips"], "{:,d}")
        put("spTestSpeakers", s["manifest"]["counts"]["test"]["speakers"], "{:d}")
        n = next(iter(s["zero_shot_noisy"].values()))
        put("spPoolClips", n["n_pool"], "{:,d}"); put("spValClips", n["n_val"], "{:,d}")
    r = speech_runs()
    if r is None:
        return
    put("spCells", r[r.method == "braca_wrel"].groupby(["corruption", "seed"]).ngroups, "{:d}")
    for frac, ft in ((0.1, "Ten"), (0.2, "Twenty"), (0.35, "Thirtyfive")):
        x = r[r.budget_frac == frac]
        for m, mt in CF_METHODS + (("braca_greedy", "Greedy"),):
            v = x[x.method == m].test_acc
            if len(v):
                put(f"sp{mt}{ft}", 100 * v.mean())
    for m, mt in (("bn_recal_dense", "BnRecal"), ("full_ft_dense", "FullFt"), ("lora_dense_r8", "Lora"), ("zero_shot_dense", "ZeroDense")):
        put(f"sp{mt}", 100 * r[r.method == m].test_acc.mean())
    unit = ["corruption", "seed", "budget_frac"]
    a = r[r.method == "braca_wrel"].set_index(unit).test_acc
    for m, mt in CF_METHODS[1:]:
        b = r[r.method == m].set_index(unit).test_acc
        j = a.index.intersection(b.index)
        for frac, ft in ((0.1, "Ten"), (0.2, "Twenty"), (0.35, "Thirtyfive")):
            jb = [i for i in j if i[2] == frac]
            if len(jb) < 2:
                continue
            q = paired(100 * a.loc[jb].values, 100 * b.loc[jb].values)
            put(f"spD{mt}{ft}", q["mean"], "{:+.1f}"); put(f"spD{mt}{ft}U", abs(q["mean"]), "{:.1f}")
            put(f"spD{mt}{ft}Lo", q["ci_low"], "{:+.1f}"); put(f"spD{mt}{ft}Hi", q["ci_high"], "{:+.1f}")
            put(f"spD{mt}{ft}W", f"{q['wins']}/{q['ties']}/{q['losses']}")
    put("spPairsPerBudget", int((a.index.get_level_values(2) == 0.1).sum()), "{:d}")
    comp = [m for m, _ in CF_METHODS if m not in ("random_base_control",)] + ["braca_greedy"]
    x = r[r.method.isin(comp)].pivot_table(index=unit, columns="method", values="test_acc")
    for frac, ft in ((0.1, "Ten"), (0.2, "Twenty"), (0.35, "Thirtyfive")):
        xb = x[x.index.get_level_values(2) == frac]
        put(f"spWrelBest{ft}", int((xb.idxmax(axis=1) == "braca_wrel").sum()), "{:d}")
        q = r[(r.method == "quant_then_lora_r4") & (r.budget_frac == frac)]
        w = r[(r.method == "braca_wrel") & (r.budget_frac == frac)]
        if len(q) and len(w):
            put(f"spQuantBits{ft}", int(q.bits.iloc[0]), "{:d}")
            put(f"spQuantByteShare{ft}", 100 * q.bytes.mean() / w.bytes.mean(), "{:.0f}")
    put("spCellMin", r.groupby(["corruption", "seed"]).cell_seconds.max().median() / 60, "{:.0f}")
    # best other compressed method per budget (by mean accuracy) and BRaCA's paired difference to it
    short = {"validation_ratio": "validation selected ratio", "quant_then_lora_r4": "quantized base + LoRA",
             "magnitude_then_lora_r4": "magnitude + LoRA", "svd_then_lora_r4": "SVD + LoRA", "adalora": "SVD + AdaLoRA",
             "trainable_rankK": "trainable rank-$K$", "uniform_half": "uniform rank", "braca_sure": "BRaCA v1.2",
             "braca_greedy": "BRaCA v1.2 (op-norm floor)", "zero_shot_compressed": "no adaptation",
             "zero_shot_compressed_wrel": "no adaptation (v1.3 base)"}
    for frac, ft in ((0.1, "Ten"), (0.2, "Twenty"), (0.35, "Thirtyfive")):
        x = r[(r.budget_frac == frac) & r.method.isin(short)]
        if x.empty:
            continue
        means = x.groupby("method").test_acc.mean()
        best = means.idxmax()
        put(f"spBestOther{ft}Name", short[best]); put(f"spBestOther{ft}", 100 * means[best])
        b = x[x.method == best].set_index(unit).test_acc
        j = [i for i in a.index.intersection(b.index) if i[2] == frac]
        if len(j) >= 2:
            q = paired(100 * a.loc[j].values, 100 * b.loc[j].values)
            put(f"spDBest{ft}", q["mean"], "{:+.1f}"); put(f"spDBest{ft}U", abs(q["mean"]), "{:.1f}")
            put(f"spDBest{ft}Lo", q["ci_low"], "{:+.1f}")
            put(f"spDBest{ft}Hi", q["ci_high"], "{:+.1f}"); put(f"spDBest{ft}W", f"{q['wins']}/{q['ties']}/{q['losses']}")


def distortion():
    """HE-01: within-cell Spearman correlation of base output distortion with test accuracy."""
    for bench, pre in (("cifar", "dlCf"), ("speech", "dlSp")):
        f = RES / bench / "distortion_link_summary.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        for key, tag in (("no_adaptation_D", "Zero"), ("adapted_D", "Adapt"), ("adapted_excl_random_base_D", "AdaptNoRand"),
                         ("adapted_D_global", "AdaptGlob"), ("no_adaptation_D_global", "ZeroGlob"),
                         ("adapted_D_within_budget", "AdaptWb"), ("adapted_excl_random_base_D_within_budget", "AdaptNoRandWb"),
                         ("adapted_excl_random_base_D_global_within_budget", "AdaptNoRandGlobWb")):
            if key not in s:
                continue
            x = s[key]
            put(f"{pre}{tag}Med", x["median_rho"], "{:.2f}"); put(f"{pre}{tag}Min", x["min_rho"], "{:.2f}")
            put(f"{pre}{tag}Max", x["max_rho"], "{:.2f}"); put(f"{pre}{tag}Neg", x["cells_negative"], "{:d}")
            put(f"{pre}{tag}Cells", x["cells"], "{:d}")
            put(f"{pre}{tag}Rows", x.get("rows_per_group", x.get("rows_per_cell", 0)), "{:.0f}")


def cifar_extension(tag, nloc):
    path = RES / "cifar" / tag / f"runs_sev5_n{nloc}.csv"
    if not path.with_name(f"meta_sev5_n{nloc}.json").is_file():
        return None
    return pd.read_csv(path)


def qbase_cell(m, frac, bench="cifar"):
    if bench == "cifar":
        original = qbase_runs()
        extended = cifar_extension("qbase_higher", 1000)
        parts = [d for d in (original, extended) if d is not None]
        x = pd.concat(parts, ignore_index=True) if parts else None
    else:
        x = speech_qbase_runs()
    if x is None:
        return "--"
    v = 100 * x[(x.method == m) & ((x.budget_frac - frac).abs() < 1e-9)].test_acc
    return f"{v.mean():.1f}" if len(v) else "--"


def comparison_runs():
    """Return the exact recorded comparison grids for the tables and figures."""
    cf = pd.concat([budget_runs(f) for f in (.05, .08, .10, .125, .20, .35)])
    cf = pd.concat([cf, qbraca_runs(), qbase_runs(), cifar_extension("qbase_higher", 1000)], ignore_index=True)
    speech_q = pd.read_csv(RES / "speech/qbraca/runs_snr0_n1000.csv")
    speech = pd.concat([speech_runs(), speech_q, speech_qbase_runs()], ignore_index=True)
    return {"Cifar": cf, "Speech": speech, "Vit": vit_runs()}


def bench_table():
    """Mean test accuracy at equal budget, with dense quantizer bit widths."""
    groups = comparison_runs()
    budgets = {"Cifar": ((.05,"Five"),(.08,"Eight"),(.10,"Ten"),(.125,"TwelveHalf"),(.20,"Twenty"),(.35,"ThirtyFive")),
               "Speech": ((.10,"Ten"),(.20,"Twenty"),(.35,"ThirtyFive")),
               "Vit": ((.05,"Five"),(.08,"Eight"),(.10,"Ten"),(.20,"Twenty"))}
    methods = (("braca_quant","BracaQ","BRaCA"), ("validation_ratio_q4","ValidationQ","Validation split"),
               ("magnitude_q4_lora_r4","MagnitudeQ","Magnitude + LoRA"), ("quant_then_lora_r4","DenseQ","Quantized + LoRA"),
               ("braca_wrel","Braca","BRaCA"), ("validation_ratio","Validation","Validation split"),
               ("magnitude_then_lora_r4","Magnitude","Magnitude + LoRA"), ("adalora","Ada","SVD + AdaLoRA"),
               ("svd_then_lora_r4","Svd","SVD + LoRA"), ("zero_shot_compressed","Zero","No adaptation"))
    rows = [
        r"\begin{tabular}{@{}l" + "c" * 13 + r"@{}}\toprule",
        r" & \multicolumn{6}{c}{CIFAR-10-C} & \multicolumn{3}{c}{Speech Commands} & \multicolumn{4}{c}{ViT-Tiny} \\",
        r"\cmidrule(lr){2-7}\cmidrule(lr){8-10}\cmidrule(lr){11-14}",
        r"Cap (\%) & 5 & 8 & 10 & 12.5 & 20 & 35 & 10 & 20 & 35 & 5 & 8 & 10 & 20 \\\midrule",
        r"\multicolumn{14}{@{}l}{\itshape Matched 4-bit bases} \\",
    ]
    validation_gaps = []
    for method, tag, label in methods:
        if method == "quant_then_lora_r4":
            rows.append(r"\midrule\multicolumn{14}{@{}l}{\itshape Additional comparisons} \\")
        cells = []
        for domain, points in budgets.items():
            data = groups[domain]
            for frac, name in points:
                at_cap = data[data.budget_frac.sub(frac).abs().lt(1e-9)]
                cell = at_cap[at_cap.method.eq(method)]
                if cell.empty:
                    infeasible = method == "quant_then_lora_r4" and frac < .1
                    cells.append("n/f" if infeasible else "--")
                    continue
                token = "edBench" + domain + tag + name
                put(token, 100 * cell.test_acc.mean())
                display = "\\" + token
                if method == "quant_then_lora_r4":
                    bit_values = cell.bits.dropna().unique()
                    assert len(bit_values) == 1, (domain, frac, bit_values)
                    put(token + "Bits", int(bit_values[0]), "{:d}")
                    display += r"\textsuperscript{\\".replace("\\\\", "\\") + token + "Bits}"
                if method == "validation_ratio_q4":
                    keys = ["corruption","seed"]
                    base = at_cap[at_cap.method.eq("braca_quant")].set_index(keys).test_acc
                    comp = cell.set_index(keys).test_acc
                    assert set(base.index) == set(comp.index)
                    validation_gaps.append(abs(100 * (base - comp).mean()))
                cells.append(display)
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    put("edValidationMax", max(validation_gaps))
    (PAPER.parent / "tab_bench.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


def speech_table():
    r = speech_runs()
    if r is None:
        return
    fq = RES / "speech" / "qbraca" / "runs_snr0_n1000.csv"
    qb = {}
    if fq.exists():
        q = pd.read_csv(fq)
        r = pd.concat([r, q])
        qb = {"braca_quant": f"BRaCA, {int(q.bits.iloc[0])}-bit base"}
    nice = {"braca_wrel": "BRaCA (activation-aware)", **qb, "braca_sure": "BRaCA, weight energy (v1.2)",
            "quant_then_lora_r4": "Quantized base, LoRA $r{=}4$", "validation_ratio": "Validation selected ratio",
            "magnitude_then_lora_r4": "Magnitude base, LoRA $r{=}4$", "svd_then_lora_r4": "SVD base, LoRA $r{=}4$",
            "adalora": "SVD base, AdaLoRA", "uniform_half": "Uniform rank, 1:1", "trainable_rankK": "Trainable rank-$K$",
            "zero_shot_compressed": "Compressed, no adaptation", "random_base_control": "Random direction base"}
    matched = speech_qbase_runs()
    if matched is not None:
        r = pd.concat([r, matched], ignore_index=True)
        nice["validation_ratio_q4"] = "Validation selected split, 4-bit base"
        nice["magnitude_q4_lora_r4"] = "Magnitude + LoRA, 4-bit base"
    rows = []
    for m, lab in nice.items():
        cells = []
        for frac in (0.1, 0.2, 0.35):
            v = 100 * r[(r.method == m) & ((r.budget_frac - frac).abs() < 1e-9)].test_acc
            cells.append(f"{v.mean():.1f}" if len(v) else "--")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    head = "\\begin{tabular}{@{}lccc@{}}\\toprule\nMethod & 10\\% & 20\\% & 35\\% \\\\\\midrule\n"
    (PAPER.parent / "tab_speech.tex").write_text(head + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n", encoding="utf-8")


LABEL = {"braca_sure": "Weight-energy gains (v1.2)", "braca_greedy": "v1.2, op-norm floor",
         "validation_ratio": "Validation selected ratio", "svd_then_lora_r4": "SVD + LoRA ($r{=}4$)",
         "magnitude_then_lora_r4": "Magnitude + LoRA ($r{=}4$)", "quant_then_lora_r4": "Quantized + LoRA ($r{=}4$)",
         "uniform_half": "Uniform rank, 1:1", "trainable_rankK": "Trainable rank-$K$",
         "random_base_control": "Random direction base", "zero_shot_compressed": "No adaptation"}


def sd(v):
    """Signed AUC difference without the leading zero, e.g. +.016 / -.003."""
    s = f"{v:+.3f}"
    return s[0] + s[2:] if s[1] == "0" else s


def latex_tables():
    out = PAPER.parent
    if TABULAR_ROWS:
        rows = []
        full = max(x["n"] for _, x in TABULAR_ROWS)
        for m, x in TABULAR_ROWS:
            lab = LABEL.get(m, m) + (r"$^\dagger$" if x["n"] < full else "")
            rows.append(f"{lab} & ${sd(x['mean'])}$ & $[{sd(x['ci_low'])}, {sd(x['ci_high'])}]$ & "
                        f"{int(x['wins'])}/{int(x['ties'])}/{int(x['losses'])} \\\\")
        (out / "tab_tabular.tex").write_text(
            "\\begin{tabular}{@{}lccc@{}}\\toprule\nCompared with & $\\Delta$AUC & 95\\% CI & W/T/L \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n", encoding="utf-8")
    f = RES / "memory" / "measured.csv"
    if f.exists():
        m = pd.read_csv(f)
        keep = ["dense (full fine-tuning)", "dense + LoRA r=8", "low-rank base + adapter, budget 0.1",
                "merged dense, budget 0.1", "low-rank base + adapter, budget 0.2", "low-rank base + adapter, budget 0.35"]
        nice = {"dense (full fine-tuning)": "Dense (full fine-tuning)", "dense + LoRA r=8": "Dense + LoRA $r{=}8$",
                "low-rank base + adapter, budget 0.1": "Factored, 10\\% budget",
                "merged dense, budget 0.1": "Merged dense, 10\\% budget",
                "low-rank base + adapter, budget 0.2": r"Factored, 20\% budget",
                "low-rank base + adapter, budget 0.35": "Factored, 35\\% budget"}
        MiB = 2 ** 20
        rows = []
        for k, tag in zip(keep, ("Dense","LoRA","Ten","Merged","Twenty","ThirtyFive"), strict=True):
            x = m[m.representation == k].iloc[0]
            columns = (("File", x.serialized_bytes / MiB, "{:.1f}"),
                       ("Trainable", x.trainable_params / 1e6, "{:.2f}"),
                       ("Infer", x.gpu_peak_infer_b64 / MiB, "{:.0f}"),
                       ("Train", x.gpu_peak_train_step_b128 / MiB, "{:.0f}"),
                       ("Gpu", x.gpu_lat_b1_median_ms, "{:.1f}"),
                       ("Cpu", x.cpu1_lat_b1_median_ms, "{:.1f}"))
            cells = []
            for name, x_value, format_spec in columns:
                key = "memTable" + tag + name
                put(key, x_value, format_spec)
                cells.append("\\" + key)
            rows.append(f"{nice[k]} & " + " & ".join(cells) + r" \\")
        (out / "tab_memory.tex").write_text(
            "\\begin{tabular}{@{}lrrrrrr@{}}\\toprule\n & File & Train. & Inf. & Train & GPU & CPU \\\\\n"
            " & MiB & M & MiB & MiB & ms & ms \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n",
            encoding="utf-8")


def invariance():
    f = RES / "invariance" / "runs.csv"
    if not f.exists():
        return
    r = pd.read_csv(f)
    for g, tag in (("energy", "Energy"), ("wrel", "Wrel")):
        x = r[r.gain == g]
        put(f"inv{tag}ChangedPct", 100 * x.plan_changed.mean(), "{:.0f}")
        put(f"inv{tag}AucChange", float(np.mean(np.abs(x.auc_orig - x.auc_rescaled))), "{:.3f}")


def robustness():
    f = RES / "denoising_robustness" / "selections.csv"
    if not f.exists():
        return
    s = pd.read_csv(f)
    x = s[s.method == "sure_est_sigma"]
    put("robExactPct", 100 * np.mean(x.regret <= 1e-12))
    put("robMeanRegretPct", 100 * x.regret.mean(), "{:.2f}")
    put("robMaxKindRegretPct", 100 * x.groupby(["noise_kind", "spectrum"]).regret.mean().max(), "{:.1f}")


def rpca():
    f = RES / "rpca" / "main" / "runs.csv"
    if not f.exists():
        return
    r = pd.read_csv(f)
    put("rpTrials", int(r.trial.nunique()), "{:d}")
    base = r[(r.support == "random") & (r.coherence == "random") & (r.noise == 0)]
    put("rpSuccessRandomPct", 100 * base.success.mean(), "{:.0f}")
    put("rpSuccessBlockPct", 100 * r[r.support == "column_block"].success.mean(), "{:.0f}")
    put("rpSuccessCoherentPct", 100 * r[r.coherence == "coherent"].success.mean(), "{:.0f}")
    ok = base.groupby(["rank_frac", "sparsity_frac"]).success.mean()
    put("rpMaxRankFracHalf", ok[ok >= 0.5].index.get_level_values(0).max(), "{:.2f}")
    put("rpMaxSparsityFracHalf", ok[ok >= 0.5].index.get_level_values(1).max(), "{:.2f}")


def cifar_table():
    r = cifar_runs()
    if r is None:
        return
    nice = {"braca_wrel": "BRaCA (activation-aware)", "braca_quant": "BRaCA, QB-bit base", "braca_sure": "BRaCA, weight energy (v1.2)",
            "quant_then_lora_r4": "Quantized base, LoRA $r{=}4$", "validation_ratio": "Validation selected ratio",
            "validation_ratio_q4": "\\quad 4-bit base",
            "magnitude_then_lora_r4": "Magnitude base, LoRA $r{=}4$", "magnitude_q4_lora_r4": "\\quad 4-bit base",
            "svd_then_lora_r4": "SVD base, LoRA $r{=}4$",
            "adalora": "SVD base, AdaLoRA", "uniform_half": "Uniform rank, 1:1", "trainable_rankK": "Trainable rank-$K$",
            "zero_shot_compressed": "Compressed, no adaptation", "random_base_control": "Random direction base"}
    rows = []
    fr = sorted(set(extra_cells("braca_wrel")) | {0.1, 0.2, 0.35})
    for m, lab in nice.items():
        if m == "braca_quant":
            if qbraca_runs() is None:
                continue
            lab = lab.replace("QB", str(int(qbraca_runs().bits.iloc[0])))
            rows.append(f"{lab} & " + " & ".join(qb_cell(f) for f in fr) + " \\\\")
            continue
        if m in ("validation_ratio_q4", "magnitude_q4_lora_r4"):
            if qbase_runs() is None:
                continue
            rows.append(f"{lab} & " + " & ".join(qbase_cell(m, f) for f in fr) + " \\\\")
            continue
        ex, cells = extra_cells(m), []
        for frac in fr:
            if frac in ex:
                cells.append(ex[frac]); continue
            v = 100 * r[(r.method == m) & (r.budget_frac == frac)].test_acc
            cells.append(f"{v.mean():.1f}" if len(v) else "--")
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    pct = " & ".join(f"{100 * f:g}\\%" for f in fr)
    head = f"\\begin{{tabular}}{{@{{}}l{'c' * len(fr)}@{{}}}}\\toprule\nMethod & {pct} \\\\\\midrule\n"
    tail = "\n\\bottomrule\\end{tabular}\n"
    (PAPER.parent / "tab_cifar.tex").write_text(head + "\n".join(rows) + tail, encoding="utf-8")



# Protocol 1.12: validation selected split and magnitude pruning with LoRA, each with a 4-bit base (CIFAR-10-C).
QBASE_FRACS = ((0.05, "Five"), (0.08, "Eight"), (0.10, "Ten"))
QBASE_M = (("validation_ratio_q4", "Vq"), ("magnitude_q4_lora_r4", "Mq"))
BUDGET_WORDS = {0.05: "5", 0.08: "8", 0.10: "10", 0.125: "12.5", 0.20: "20", 0.35: "35"}


def qbase_runs():
    return extra_runs("qbase")


def words_list(fracs):
    w = [BUDGET_WORDS[f] for f in fracs]
    return "none" if not w else (w[0] if len(w) == 1 else ", ".join(w[:-1]) + " and " + w[-1])


def _paired_put(prefix, a, b, digits=1):
    j = a.index.intersection(b.index)
    if len(j) < 2:
        return
    s = paired(100 * a.loc[j].values, 100 * b.loc[j].values)
    signed = "{:+." + str(digits) + "f}"
    put(prefix, s["mean"], signed)
    put(prefix + "U", abs(s["mean"]), "{:." + str(digits) + "f}")
    put(prefix + "Lo", s["ci_low"], signed)
    put(prefix + "Hi", s["ci_high"], signed)
    put(prefix + "W", f"{s['wins']}/{s['ties']}/{s['losses']}")


def cifar_qbase():
    x, q = qbase_runs(), qbraca_runs()
    if x is None or q is None:
        return
    unit = ["corruption", "seed"]
    put("cfVqCells", x[x.method == "magnitude_q4_lora_r4"].groupby(unit).ngroups, "{:d}")
    lead = []
    for frac, ft in QBASE_FRACS:
        xf = x[(x.budget_frac - frac).abs() < 1e-9]
        qf = q[(q.budget_frac - frac).abs() < 1e-9].set_index(unit).test_acc
        if xf.empty:
            continue
        r = budget_runs(frac)
        r = r[r.n_loc == 1000] if "n_loc" in r else r
        for m, mt in QBASE_M:
            v = xf[xf.method == m]
            put(f"cf{mt}{ft}", (100 * v.test_acc).mean())
            _paired_put(f"cfDQb{mt}{ft}", qf, v.set_index(unit).test_acc)
        fp = {"Vq": "validation_ratio", "Mq": "magnitude_then_lora_r4"}
        for m, mt in QBASE_M:  # gain of each baseline from storing its base at 4 bits
            _paired_put(f"cfD{mt}Fp{ft}", xf[xf.method == m].set_index(unit).test_acc, r[r.method == fp[mt]].set_index(unit).test_acc)
        mag = xf[xf.method == "magnitude_q4_lora_r4"]
        if "kept_fraction" in mag:
            put(f"cfMq{ft}Kept", 100 * mag.kept_fraction.mean(), "{:.0f}")
        vsel = xf[xf.method == "validation_ratio_q4"].selected_ratio
        put(f"cfVq{ft}Rho", vsel.mode().iloc[0] if len(vsel) else 0, "{:g}")
        allm = pd.concat([r[r.method.isin(QB_COMPARED)], xf]).pivot_table(index=unit, columns="method", values="test_acc")
        allm = allm.join(qf.rename("braca_quant"), how="inner")
        best = int((allm.idxmax(axis=1) == "braca_quant").sum())
        put(f"cfQbBestAll{ft}", best, "{:d}")
        if best == len(allm):
            lead.append(frac)
    put("cfQbLeadAllBudgets", words_list(lead), "{}")
    put("cfQbLeadAllCount", len(lead), "{:d}")
    # how the 4-bit budget was split: adapter share of stored bytes, and how often the validation split chose no adapter
    sh = json.loads((RES / "cifar" / "qbraca" / "conv_shapes.json").read_text())["layers"]

    def ad_share(row):
        p = json.loads(row["plan"])
        return sum((sh[n][0] + sh[n][1]) * r * 4 for n, (k, r, d) in p.items()) / row["bytes"]

    vq = x[x.method == "validation_ratio_q4"]
    put("cfVqRhoZero", int((vq.selected_ratio == 0).sum()), "{:d}")
    put("cfVqRuns", len(vq), "{:d}")
    for frac, ft in QBASE_FRACS:
        qf = q[(q.budget_frac - frac).abs() < 1e-9]
        if len(qf):
            put(f"cfQbAdShare{ft}", 100 * qf.apply(ad_share, axis=1).mean(), "{:.0f}")


def cifar_matched_extensions():
    unit = ["corruption", "seed"]
    cohorts = (
        ("qbase_n250", 250, "Short", qbraca_n250_runs(), ((.08, "Eight"), (.10, "Ten"))),
        ("qbase_higher", 1000, "High", qbraca_runs(), ((.125, "TwelveHalf"), (.20, "Twenty"))),
    )
    for folder, nloc, prefix, reference, budgets in cohorts:
        data = cifar_extension(folder, nloc)
        put(f"cfExt{prefix}Ready", int(data is not None), "{:d}")
        if data is None or reference is None:
            continue
        for frac, tag in budgets:
            current = data[data.budget_frac.eq(frac)]
            ref = reference[reference.budget_frac.eq(frac)].set_index(unit).test_acc
            for method, label in QBASE_M:
                rows = current[current.method.eq(method)]
                _paired_put(f"cfExt{prefix}{label}{tag}", ref, rows.set_index(unit).test_acc, digits=2)
            selected = current[current.method.eq("validation_ratio_q4")]
            put(f"cfExt{prefix}Zero{tag}", int(selected.selected_ratio.eq(0).sum()), "{:d}")


# Protocol 1.13: ViT-Tiny on CIFAR-10-C.
VT_FRACS = ((0.05, "Five"), (0.08, "Eight"), (0.10, "Ten"), (0.20, "Twenty"))
VT_M = (("braca_quant", "Qb"), ("braca_wrel", "Wrel"), ("quant_then_lora_r4", "Quant"), ("magnitude_then_lora_r4", "Mag"),
        ("validation_ratio", "Val"), ("magnitude_q4_lora_r4", "Mq"), ("validation_ratio_q4", "Vq"))
VT_NAMES = {"braca_wrel": "fp32 BRaCA", "quant_then_lora_r4": "a quantized base with LoRA",
            "magnitude_then_lora_r4": "magnitude pruning with LoRA", "validation_ratio": "the validation selected split",
            "magnitude_q4_lora_r4": "4-bit magnitude pruning with LoRA", "validation_ratio_q4": "the 4-bit validation selected split"}


def vit_runs():
    fs = [RES / "vit" / g / "runs_sev5_n1000.csv" for g in ("main", "qbase")]
    if not any(f.exists() for f in fs):
        return None
    if not all(f.is_file() and f.with_name("meta_sev5_n1000.json").is_file() for f in fs):
        raise RuntimeError("Both ViT-Tiny run groups must finish before exporting their results")
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def vit(r):
    if r is None:
        return
    unit = ["corruption", "seed"]
    src = RES / "vit" / "source_training.json"
    if src.exists():
        s = json.loads(src.read_text())
        put("vtSourceVal", 100 * s["best_val_acc"]); put("vtSourceClean", 100 * s["clean_test_acc"])
        put("vtParamsM", s["params"] / 1e6, "{:.1f}"); put("vtEpochs", s["epochs"], "{:d}")
    shp = RES / "vit" / "layer_shapes.json"
    if shp.exists():
        sh = json.loads(shp.read_text())
        put("vtLayers", len(sh["layers"]), "{:d}")
        put("vtDenseMiB", (sh["dense_values"] + sh["fixed_values"]) * 4 / 2 ** 20, "{:.1f}")
    put("vtCells", r[r.method == "braca_quant"].groupby(unit).ngroups, "{:d}")
    for ref, nm in (("zero_shot_dense", "ZeroDense"), ("full_ft_dense", "FullFt")):
        v = r[r.method == ref]
        if len(v):
            put(f"vt{nm}", (100 * v.test_acc).mean())
    lead, lead_wrel = [], []
    for frac, ft in VT_FRACS:
        rf = r[(r.budget_frac - frac).abs() < 1e-9]
        if rf.empty:
            continue
        for m, mt in VT_M:
            v = rf[rf.method == m]
            if len(v):
                put(f"vt{mt}{ft}", (100 * v.test_acc).mean())
        qv = rf[rf.method == "quant_then_lora_r4"]
        put(f"vtQuantBits{ft}", int(qv.bits.iloc[0]) if len(qv) else 0, "{:d}")
        a = rf[rf.method == "braca_quant"].set_index(unit).test_acc
        w = rf[rf.method == "braca_wrel"].set_index(unit).test_acc
        for m, mt in VT_M[1:]:
            b = rf[rf.method == m].set_index(unit).test_acc
            _paired_put(f"vtDQb{mt}{ft}", a, b)
            if m != "braca_wrel":
                _paired_put(f"vtDWrel{mt}{ft}", w, b)
        x = rf[rf.method.isin([m for m, _ in VT_M])].pivot_table(index=unit, columns="method", values="test_acc")
        without_q = x.drop(columns="braca_quant")
        q_wins = x.braca_quant.gt(without_q.max(axis=1))
        fp32_wins = x.braca_wrel.gt(x.drop(columns="braca_wrel").max(axis=1))
        put(f"vtQbBest{ft}", int(q_wins.sum()), "{:d}")
        put(f"vtWrelBest{ft}", int(fp32_wins.sum()), "{:d}")
        if q_wins.all():
            lead.append(frac)
        others = without_q.mean()
        bo = others.idxmax()
        put(f"vtBestOther{ft}Name", VT_NAMES.get(bo, bo), "{}")
        _paired_put(f"vtDQbBest{ft}", a, rf[rf.method == bo].set_index(unit).test_acc)
        if without_q.braca_wrel.gt(without_q.drop(columns="braca_wrel").max(axis=1)).all():
            lead_wrel.append(frac)
    put("vtQbLeadBudgets", words_list(lead), "{}")
    put("vtQbLeadCount", len(lead), "{:d}")
    put("vtWrelLeadBudgets", words_list(lead_wrel), "{}")
    vit_table(r)


def vit_table(r):
    nice = {"braca_quant": "BRaCA, 4-bit base", "braca_wrel": "BRaCA, fp32 base", "quant_then_lora_r4": "Quantized + LoRA",
            "magnitude_then_lora_r4": "Magnitude + LoRA", "magnitude_q4_lora_r4": "\\quad 4-bit base",
            "validation_ratio": "Validation split", "validation_ratio_q4": "\\quad 4-bit base"}
    fr = [f for f, _ in VT_FRACS if (r.budget_frac - f).abs().lt(1e-9).any()]
    rows = []
    for m, lab in nice.items():
        if not (r.method == m).any():
            continue
        cells = []
        for f in fr:
            v = 100 * r[(r.method == m) & ((r.budget_frac - f).abs() < 1e-9)].test_acc
            cells.append(f"{v.mean():.1f}" if len(v) else ("n/f" if m == "quant_then_lora_r4" else "--"))
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    head = ("\\begin{tabular}{@{}l" + "c" * len(fr) + "@{}}\\toprule\nBudget (\\%) & "
            + " & ".join(f"{100 * f:g}" for f in fr) + " \\\\\\midrule\n")
    (PAPER.parent / "tab_vit.tex").write_text(head + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n", encoding="utf-8")


# README and project page: results table and abstract generated from the same files.
def public_pages(rv):
    rs, q, qb = speech_runs(), qbraca_runs(), qbase_runs()
    q_high = cifar_extension("qbase_higher", 1000)
    fq_sp = RES / "speech" / "qbraca" / "runs_snr0_n1000.csv"
    qs = pd.read_csv(fq_sp) if fq_sp.exists() else None
    qsp = speech_qbase_runs()
    cols = [("braca_quant", "BRaCA 4-bit"), ("braca_wrel", "BRaCA fp32"), ("quant_then_lora_r4", "Quantized + LoRA"),
            ("magnitude_q4_lora_r4", "Magnitude + LoRA 4-bit"), ("magnitude_then_lora_r4", "Magnitude + LoRA fp32"),
            ("validation_ratio_q4", "Validation split 4-bit"), ("validation_ratio", "Validation split fp32")]

    def frame(bench, frac):
        if bench == "cifar":
            parts = [budget_runs(frac)] + [d[(d.budget_frac - frac).abs() < 1e-9] for d in (q, qb, q_high) if d is not None]
        elif bench == "speech":
            parts = [rs[(rs.budget_frac - frac).abs() < 1e-9]] if rs is not None else []
            parts += [d[(d.budget_frac - frac).abs() < 1e-9] for d in (qs, qsp) if d is not None]
        else:
            parts = [rv[(rv.budget_frac - frac).abs() < 1e-9]] if rv is not None else []
        d = pd.concat(parts) if parts else pd.DataFrame(columns=["method", "test_acc"])
        return d[d.n_loc.fillna(1000) == 1000] if "n_loc" in d else d

    benches = [
        ("CIFAR-10-C, ResNet-18", "cifar", (0.05, 0.08, 0.10, 0.125, 0.20, 0.35)),
        ("Speech Commands, CNN", "speech", (0.10, 0.20, 0.35)),
        ("CIFAR-10-C, ViT-Tiny", "vit", [f for f, _ in VT_FRACS]),
    ]
    body = []
    for name, bench, fracs in benches:
        for f in fracs:
            d = frame(bench, f)
            if d.empty or not d.method.isin([m for m, _ in cols]).any():
                continue
            vals = {m: (100 * d[d.method == m].test_acc).mean() for m, _ in cols if (d.method == m).any()}
            best = max(vals.values())
            body.append((name, f"{100 * f:g}%", [(f"{vals[m]:.1f}" if m in vals else "n/f" if m == "quant_then_lora_r4" else "not run",
                                                    m in vals and abs(vals[m] - best) < 1e-9) for m, _ in cols]))
    if not body:
        return
    md = ["| Benchmark | Budget | " + " | ".join(c for _, c in cols) + " |", "|---|---|" + "---:|" * len(cols)]
    md += [f"| {b} | {f} | " + " | ".join(f"**{v}**" if bold else v for v, bold in cells) + " |" for b, f, cells in body]
    md.append("")
    md.append("Bold: highest mean in the row. n/f: a dense quantized base with a rank-4 adapter does not fit the budget at "
              "2 bits or more. not run: the method was not run at that budget.")
    table_html = ["<table>", "<thead><tr><th>Benchmark</th><th>Budget</th>" + "".join(f"<th>{c}</th>" for _, c in cols) + "</tr></thead>", "<tbody>"]
    table_html += [f"<tr><td>{b}</td><td>{f}</td>" + "".join(f"<td class=\"best\">{v}</td>" if bold else f"<td>{v}</td>" for v, bold in cells)
             + "</tr>" for b, f, cells in body]
    table_html += ["</tbody>", "</table>", "<p class=\"note\">Bold: highest mean in the row. n/f: a dense quantized base with a "
             "rank-4 adapter does not fit the budget at 2 bits or more. not run: the method was not run at that budget.</p>"]
    vit_figure = RES / "figures" / "fig_vit_storage.png"
    if rv is not None and vit_figure.is_file():
        md += ["", "[ViT-Tiny accuracy and paired differences on CIFAR-10-C](results/figures/fig_vit_storage.pdf)."]
        table_html += [
            '<figure><img class="figure" src="fig_vit_storage.png" '
            'alt="Mean ViT-Tiny test accuracy by stored size and paired accuracy differences on CIFAR-10-C">'
            '<figcaption>ViT-Tiny test accuracy and paired differences by storage budget.</figcaption></figure>'
        ]
    abstract = ""
    fa = _PAPER_DIR / "common" / "abstract.tex"
    if fa.exists():
        t = fa.read_text(encoding="utf-8")
        t = re.sub(r"\\(\w+)\{\}", lambda mm: M.get(mm.group(1), mm.group(0)), t)
        t = re.sub(r"\\(\w+)", lambda mm: M.get(mm.group(1), mm.group(0)), t)
        abstract = " ".join(t.replace("\\%", "%").replace("{,}", ",").replace("~", " ").replace("$", "").split())

    def splice(path, tag, content):
        if not path.exists():
            return
        s = path.read_text(encoding="utf-8")
        a, b = f"<!-- {tag}:START -->", f"<!-- {tag}:END -->"
        if a in s and b in s:
            s = s[:s.index(a) + len(a)] + "\n" + content + "\n" + s[s.index(b):]
            path.write_text(s, encoding="utf-8")

    splice(ROOT / "README.md", "RESULTS", "\n".join(md))
    splice(ROOT / "docs" / "index.html", "RESULTS", "\n".join(table_html))
    if abstract:
        splice(ROOT / "docs" / "index.html", "ABSTRACT", f"<p>{html.escape(abstract)}</p>")
    for name in ("fig_cifar_storage.png", "fig_vit_storage.png"):
        fig = RES / "figures" / name
        if fig.is_file():
            (ROOT / "docs" / name).write_bytes(fig.read_bytes())


# Rank or precision: bounds and high-resolution prediction on the trained weights (experiments/precision_bound.py).
def precision():
    f = RES / "theory_checks" / "precision_bound.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    _, audit = diagnose(d)
    compact_summary(audit, PAPER.parent / "tab_precision_sign.tex")
    scores = audit[audit.scope.eq("3/4/8-bit")].set_index("method")
    put("prBitRulePct", 100 * scores.loc["held_out_bit", "accuracy"])
    put("prBitRuleBalancedPct", 100 * scores.loc["held_out_bit", "balanced_accuracy"])
    put("prHighResBalancedPct", 100 * scores.loc["high_resolution", "balanced_accuracy"])
    put("prCases", len(d), "{:,d}")
    put("prNets", d.net.nunique(), "{:d}")
    put("prLayers", d.groupby("net").layer.nunique().sum(), "{:d}")
    put("prBoundHoldsPct", 100 * d.bound_holds.mean(), "{:.0f}")
    d["sign_ok"] = d.pred_q_better == d.q_better
    d["ratio"] = d.rel_err_q / d.rel_pred
    words = {2: "Two", 3: "Three", 4: "Four", 8: "Eight"}
    for q, w in words.items():
        x = d[d.bits == q]
        put(f"pr{w}BetterPct", 100 * x.q_better.mean(), "{:.0f}")
        put(f"pr{w}GuarPct", 100 * x.guaranteed_q_better.mean(), "{:.0f}")
        put(f"pr{w}SignPct", 100 * x.sign_ok.mean(), "{:.0f}")
        put(f"pr{w}RatioMed", x.ratio.median(), "{:.3f}")
        put(f"pr{w}RatioLo", x.ratio.quantile(0.05), "{:.2f}")
        put(f"pr{w}RatioHi", x.ratio.quantile(0.95), "{:.2f}")
    hi = d[d.bits >= 3]
    put("prSignPct", 100 * hi.sign_ok.mean(), "{:.1f}")
    put("prSignCases", len(hi), "{:,d}")
    put("prSignWrong", int((~hi.sign_ok).sum()), "{:d}")
    put("prSignWrongThree", int((~hi.sign_ok & (hi.bits == 3)).sum()), "{:d}")
    put("prRankGainFour", (d[d.bits == 4].kq / d[d.bits == 4].k32.clip(lower=1)).median(), "{:.1f}")


    certificate = RES / "tables" / "precision_certificate_summary.csv"
    if certificate.is_file():
        cert = pd.read_csv(certificate).set_index("bits")
        put("prCertVerifiedCases", int(cert.cases.sum()), "{:,d}")
        for bits, name in words.items():
            for field, tag in (
                ("cases", "Case"), ("coherence", "Coherence"),
                ("scales", "Scale"), ("observed_factor_errors", "Actual")
            ):
                put(f"prCert{tag}{name}", int(cert.at[bits, field]), "{:,d}")



def review_results():
    holdout = RES / "theory_checks" / "heldout_precision.json"
    if holdout.exists():
        summary = json.loads(holdout.read_text(encoding="utf-8"))
        for key, name in (("layers", "Layers"), ("sign_hits", "SignHits"), ("sign_total", "SignTotal")):
            put("ho" + name, summary[key], "{:d}")
        for frac, word in ((5, "Five"), (10, "Ten"), (20, "Twenty"), (35, "ThirtyFive")):
            data = summary["by_cap_pct"][str(frac)]
            for key, label in (("sq_error_32", "Fp"), ("sq_error_8", "Eight"), ("sq_error_4", "Four"),
                               ("selected_sq_error", "Policy"), ("oracle_sq_error", "Oracle")):
                put(f"ho{word}{label}", data["relative_errors"][key], "{:.3f}")
            put(f"ho{word}Residual", data["paired_relative_errors"].get("residual_sq_error", "n/f"), "{:.3f}")
        store = summary["serialization"]
        for key, name in (("file_bytes", "BundleMiB"), ("conv_payload_bytes", "PackedMiB"),
                          ("fixed_tensor_bytes", "FixedMiB"), ("overhead_bytes", "OverheadMiB"),
                          ("conv_cap_bytes", "CapMiB")):
            put("ho" + name, store[key] / 2**20, "{:.3f}")
    performance = RES / "theory_checks" / "precision_compute.json"
    if performance.exists():
        compute = json.loads(performance.read_text(encoding="utf-8"))
        for key, label in (("prediction_ms", "Predict"), ("gram_ms", "Gram"), ("dense_ms", "Dense")):
            put("pcTen" + label, compute["by_cap_pct"]["10"]["milliseconds_median"][key], "{:.2f}")
        for frac, word in ((5, "Five"), (10, "Ten"), (20, "Twenty"), (35, "ThirtyFive")):
            for key, label in (("fp16_sq", "Fp"), ("bf16_sq", "Bf")):
                put(f"pc{word}{label}", compute["by_cap_pct"][str(frac)]["relative_errors"][key], "{:.3f}")
    for directory, scope in (("cifar100_timed_loftq", "Loft"), ("cifar100_timed_original_cap", "Original")):
        path = RES / directory
        if not (path / "metadata.json").exists():
            continue
        rows = pd.read_csv(path / "runs.csv")
        put("ct" + scope + "OnTime", int(rows.eligible.sum()), "{:d}")
        put("ct" + scope + "Total", len(rows), "{:d}")
        for (size, policy), group in rows.groupby(["n_loc", "policy"]):
            n = {500: "Few", 2000: "More"}[size]
            method = {"uniform": "Uniform", "braca": "Braca", "loftq4": "LoftFour", "loftq1": "LoftOne"}[policy]
            put(f"ct{scope}{n}{method}Acc", group.test_acc.mean() * 100, "{:.2f}")
            put(f"ct{scope}{n}{method}Time", group.elapsed_s.median(), "{:.1f}")
    heldout_runs = RES / "theory_checks" / "heldout_precision.csv"
    if heldout_runs.exists():
        at_twenty = pd.read_csv(heldout_runs).query("budget_pct == 20")
        put("hoFourFullTwenty", int(at_twenty.rank_4.eq(at_twenty[["m", "n"]].min(axis=1)).sum()), "{:d}")
    packed_path = RES / "theory_checks" / "packed_inference.json"
    if packed_path.exists():
        packed = json.loads(packed_path.read_text(encoding="utf-8"))
        for key, prefix in (("bf16_decoded_convolutions", "Decoded"), ("cuda_packed_int4", "Native")):
            for batch, name in (("1", "One"), ("8", "Eight")):
                row = packed["results"][key][batch]
                put(f"pi{prefix}{name}Ms", row["wall_ms_median"])
                put(f"pi{prefix}{name}Peak", row["peak_allocated_bytes"] / 2**20)
        put("piLaunches", packed["packed_cuda_launches"], "{:d}")
        put("piRepeats", packed["repeats"], "{:d}")
    transfer = RES / "cifar100_transfer" / "summary.json"
    if transfer.exists():
        new_task = json.loads(transfer.read_text(encoding="utf-8"))
        put("trLayers", new_task["layers"], "{:d}")
        put("trCap", new_task["model_cap_mib"], "{:.2f}")
        put("trEligibleCap", new_task["eligible_cap_mib"], "{:.2f}")
        put("trDenseBits", new_task["residual_baseline_bits"][0], "{:d}")
        for size, label in (("500", "Few"), ("2000", "More")):
            cell = new_task["cohorts"][size]
            put("trSeeds", cell["evaluation_seeds"], "{:d}")
            put("tr" + label + "Delta", cell["braca_minus_reduced_pp"], "{:.2f}")
            put("tr" + label + "NoAdapter", cell["reduced_zero_count"], "{:d}")
            put("tr" + label + "HighestAdapterKiB", cell["policies"]["braca"]["adapter_bytes_max"] / 1024, "{:.0f}")
            for key, method in (("braca", "Braca"), ("reduced", "Reduced"), ("full", "Full"),
                                ("zero", "Base"), ("residual_svd", "Residual"), ("zero_update", "Zero")):
                policy = cell["policies"][key]
                put(f"tr{label}{method}Acc", policy["accuracy"], "{:.2f}")
                put(f"tr{label}{method}Time", policy["time_median"], "{:.1f}")
    audit = RES / "tables" / "review_audit.json"
    if audit.exists():
        review = json.loads(audit.read_text(encoding="utf-8"))
        for suite, word in (("phase", "Phase"), ("ofat", "Ofat")):
            for key, name in (("solves", "Solves"), ("ruled_out", "Ineligible"),
                              ("eligible_uncertified", "Uncertified")):
                put("au" + word + name, review["sensing"][suite][key], "{:,d}")
        for key, name in (("ratios", "Ratios"), ("learning_rates", "Rates"), ("validation_fit_calls_per_cell", "Fits")):
            put("cfVqSearch" + name, review["tuning"][key], "{:d}")
        put("cfVqSelectedFitMedian", review["tuning"]["validation_selected_fit_median_minutes"])
        put("cfVqSearchPilotMedian", review["tuning"]["braca_plan_median_minutes"])
        for cohort, word in (("all", "All"), ("interior", "Interior")):
            for method, label in (("sure_true_sigma", "Known"), ("sure_est_sigma", "Estimated"),
                                  ("merged_mp_edge", "Edge"), ("base_only", "Base"),
                                  ("adapter_only", "Adapter"), ("task_rank", "Task")):
                row = review["sure"][cohort][method]
                put(f"auSure{word}Cases", row["cases"], "{:,d}")
                for key, name in (("rank_agreement", "Agreement"), ("mean_regret", "Mean"),
                                  ("p95_regret", "Tail"), ("worst_regret", "Worst")):
                    put(f"auSure{word}{label}{name}", 100 * row[key], "{:.2f}")



def historical_checks():
    no_minimum = RES / "tabular/main_v1_0_no_min_rank/runs.csv"
    if no_minimum.is_file():
        data = pd.read_csv(no_minimum)
        trial = data[(data.dataset == "wdbc") & (data.n_loc == 25) & (data.noise == 0)
                     & (data.method == "braca_greedy") & (data.budget_frac == .15)]
        if not trial.empty:
            removed = (trial.fc1_k.eq(0) & trial.fc1_r.eq(0)) | (trial.fc2_k.eq(0) & trial.fc2_r.eq(0))
            put("tabNoMinRemoved", int(removed.sum()), "{:d}")
            put("tabNoMinSeeds", trial.seed.nunique(), "{:d}")

    log = ROOT.parents[1] / "private/original_reproduction/rerun_log.txt"
    if log.is_file():
        pattern = r"rank\(L\)~(\d+), nnz\(S\)=(\d+), energy_L=([\d.]+), energy_S=([\d.]+)"
        result = re.search(pattern, log.read_text(encoding="utf-8"))
        if result:
            rank, nonzero = map(int, result.groups()[:2])
            size = 128  # Width of the original hidden layer.
            put("rpLegacyRank", rank, "{:d}")
            put("rpLegacyNonzeros", nonzero, "{:,d}")
            put("rpLegacyEntries", size**2, "{:,d}")
            put("rpLegacyLowEnergy", 100 * float(result[3]))
            put("rpLegacySparseEnergy", 100 * float(result[4]))
            put("rpLegacyRankShare", rank / size, "{:.2f}")
            put("rpLegacyNonzeroPct", 100 * nonzero / size**2, "{:.0f}")


def bind_table_results():
    """Keep display precision and bind each generated data cell to the registry."""
    for table in ("Cifar", "Scarce", "Speech", "Tabular", "Vit", "PrecisionSign"):
        filename = "precision_sign" if table == "PrecisionSign" else table.lower()
        path = PAPER.parent / f"tab_{filename}.tex"
        if not path.is_file():
            continue
        rows = path.read_text(encoding="utf-8").splitlines()
        after_header = False
        for row_index, row in enumerate(rows):
            if not after_header:
                after_header = r"\midrule" in row
                continue
            if r"\bottomrule" in row or "&" not in row:
                continue
            cells = row.split("&")
            for col_index, cell in enumerate(cells[1:], 1):
                value, _, ending = cell.strip().partition(r"\\")
                value = value.rstrip()
                if not re.fullmatch(r"[-+0-9.,/\[\] $]+", value) or not re.search(r"\d", value):
                    continue
                key = f"gt{table}Row{letters(row_index)}Col{letters(col_index)}"
                put(key, value)
                replacement = rf" \{key}{{}} " + (r"\\" + ending if r"\\" in cell else "")
                cells[col_index] = replacement
            rows[row_index] = "&".join(cells)
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def letters(index):
    return "".join(chr(ord("A") + int(digit)) for digit in str(index))


def upgrade_results():
    directory = RES / "upgrade"
    task = directory / "task_shift/runs.csv"
    if task.is_file():
        rows = pd.read_csv(task)
        if len(rows) == 72 and not rows.duplicated(["seed","size","cap","method"]).any():
            usable = rows[rows.status.eq("ok")]
            labels = {"base_only":"Base only","braca":"Pilot rule","validation":"Validation split",
                      "dense_lora":"Dense 4-bit + LoRA"}
            lines = [r"\begin{tabular}{@{}lrrrrrr@{}}\toprule",
                     r"& \multicolumn{3}{c}{256 documents} & \multicolumn{3}{c}{1,024 documents} \\",
                     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
                     r"Eligible cap & 5\% & 10\% & 20\% & 5\% & 10\% & 20\% \\\midrule"]
            for method,label in labels.items():
                entries = []
                for size,size_name in ((256,"Small"),(1024,"Large")):
                    for cap,cap_name in ((.05,"Tight"),(.1,"Mid"),(.2,"High")):
                        data = usable[(usable.method==method) & (usable["size"]==size) & (usable.cap==cap)]
                        key = "upTask" + method.title().replace("_","") + size_name + cap_name
                        if data.empty:
                            entries.append("n/f")
                        else:
                            put(key,100*data.test_acc.mean())
                            entries.append("\\"+key)
                lines.append(" & ".join([label,*entries])+r" \\")
            (PAPER.parent / "tab_task_shift.tex").write_text("\n".join(lines+[r"\bottomrule\end{tabular}"])+"\n",encoding="utf-8")
            put("upTaskCells",rows[["seed","size","cap"]].drop_duplicates().shape[0],"{:d}")
            put("upTaskSeeds",rows.seed.nunique(),"{:d}")
            for bound, cap, size, method, comparison in (
                ("upTaskPrimary",.1,256,"validation","base_only"),
                ("upTaskWide",.2,256,"braca","base_only"),
                ("upTaskWideValidation",.2,256,"braca","validation"),
            ):
                subset=usable[(usable["size"]==size)&(usable.cap==cap)]
                pair=subset.pivot(index="seed",columns="method",values="test_acc")
                delta=100*(pair[method]-pair[comparison])
                put(bound,float(delta.mean()))
                put(bound+"Min",float(delta.min()))
                put(bound+"Max",float(delta.max()))
    formats = directory / "task_shift_formats/runs.csv"
    if formats.is_file():
        rows = pd.read_csv(formats)
        if len(rows) == 126 and not rows.duplicated(["seed","size","cap","method"]).any():
            usable = rows[rows.status.eq("ok")]
            names = {"nf4":"NF4 + LoRA","loftq1":"LoftQ, one step","loftq4":"LoftQ, four steps",
                     "pissa_nf4":"PiSSA init. + NF4","fp16_factors":"fp16 factors","bf16_factors":"bfloat16 factors"}
            lines = [r"\begin{tabular}{@{}lrrrrrr@{}}\toprule",
                     r"& \multicolumn{3}{c}{256 documents} & \multicolumn{3}{c}{1,024 documents} \\",
                     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
                     r"Eligible cap & 5\% & 10\% & 20\% & 5\% & 10\% & 20\% \\\midrule"]
            keys = dict(zip(names, ("Normal","LoftOne","LoftFour","Pissa","Fp","Bf"),strict=True))
            for method,label in names.items():
                entries=[]
                for size,size_name in ((256,"Small"),(1024,"Large")):
                    for cap,cap_name in ((.05,"Tight"),(.10,"Mid"),(.20,"High")):
                        data=usable[(usable.method==method)&(usable["size"]==size)&(usable.cap==cap)]
                        key="upFmt"+keys[method]+size_name+cap_name
                        if data.empty:
                            entries.append("n/f")
                        else:
                            put(key,100*data.test_acc.mean())
                            entries.append("\\"+key)
                lines.append(" & ".join([label,*entries])+r" \\")
            (PAPER.parent / "tab_task_formats.tex").write_text("\n".join(lines+[r"\bottomrule\end{tabular}"])+"\n",encoding="utf-8")
            put("upFmtCells",rows[["seed","size","cap"]].drop_duplicates().shape[0],"{:d}")
            put("upFmtPass",len(usable),"{:d}")
            put("upFmtUnavailable",int(rows.status.eq("unavailable").sum()),"{:d}")
    cifar_formats = directory / "cifar100_formats/runs.csv"
    if cifar_formats.is_file():
        rows = pd.read_csv(cifar_formats)
        if len(rows)==84 and not rows.duplicated(["seed","size","pct","method"]).any():
            usable=rows[rows.status.eq("ok")]
            lines = [r"\begin{tabular}{@{}lrrrr@{}}\toprule",
                     r"& \multicolumn{2}{c}{V2, 10\%} & \multicolumn{2}{c}{V1, 15\%} \\",
                     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                     r"Local images & 500 & 2,000 & 500 & 2,000 \\\midrule"]
            names={"nf4":("Normal","NF4 + LoRA"),"loftq1":("LoftOne","LoftQ, one step"),
                   "loftq4":("LoftFour","LoftQ, four steps"),"pissa_nf4":("Pissa","PiSSA init. + NF4"),
                   "fp16_factors":("Fp","fp16 factors"),"bf16_factors":("Bf","bfloat16 factors")}
            for method,(short,label) in names.items():
                entries=[]
                for pct,cap_name in ((10,"Tight"),(15,"Wide")):
                    for size,size_name in ((500,"Small"),(2000,"Large")):
                        data=usable[(usable.method==method)&(usable["size"]==size)&(usable.pct==pct)]
                        key="upCff"+short+cap_name+size_name
                        if data.empty:
                            entries.append("n/f")
                        else:
                            put(key,100*data.test_acc.mean())
                            entries.append("\\"+key)
                lines.append(" & ".join([label,*entries])+r" \\")
            (PAPER.parent/"tab_cifar100_formats.tex").write_text("\n".join(lines+[r"\bottomrule\end{tabular}"])+"\n",encoding="utf-8")
            put("upCffPass",len(usable),"{:d}")
    source_runs=directory/"source_robustness/runs.csv"
    if source_runs.is_file():
        rows=pd.read_csv(source_runs)
        keys=["source_seed","seed","corruption","budget_frac","method"]
        if len(rows)==405 and not rows.duplicated(keys).any():
            mid=rows[rows.budget_frac.eq(.10)].pivot(index=keys[:3],columns="method",values="test_acc")
            effects=100*(mid.braca_quant-mid.validation_ratio_q4)
            by_source=effects.groupby(level=0).mean()
            put("upSourceCells",rows[keys[:-1]].drop_duplicates().shape[0],"{:d}")
            put("upSourceMean",by_source.mean())
            put("upSourceMin",by_source.min())
            put("upSourceMax",by_source.max())
            rng=np.random.default_rng(20261206)
            sample=np.stack([group.to_numpy() for _,group in effects.groupby(level=0)])
            reps=[]
            for _ in range(10000):
                local=sample[rng.integers(0,len(sample),len(sample))]
                cols=rng.integers(0,local.shape[1],local.shape)
                reps.append(np.take_along_axis(local,cols,axis=1).mean())
            put("upSourceLow",float(np.quantile(reps,.025)))
            put("upSourceHigh",float(np.quantile(reps,.975)))
    exact_rows=[record for path in (directory/"source_robustness").glob("exact_[0-9]*.json")
                for record in json.loads(path.read_text(encoding="utf-8"))]
    if exact_rows:
        exact=[r for r in exact_rows if r["status"]=="ok"]
        put("upExactAttempts",len(exact_rows),"{:d}")
        put("upExactComplete",len(exact),"{:d}")
        put("upExactCapped",len(exact_rows)-len(exact),"{:d}")
        if exact:
            gaps=[100*max(0.,r["gap"])/r["exact"] for r in exact if r["exact"]>0]
            if gaps:
                put("upExactMedian",float(np.median(gaps)),"{:.2f}")
                put("upExactMax",float(max(gaps)),"{:.2f}")
    frozen=[record for path in (directory/"source_robustness").glob("exact_base_*.json")
            for record in json.loads(path.read_text(encoding="utf-8"))]
    if frozen:
        complete=[r for r in frozen if r["status"]=="ok"]
        put("upFrozenAttempts",len(frozen),"{:d}")
        put("upFrozenComplete",len(complete),"{:d}")
        if complete:
            gaps=[100*max(0.,r["gap"])/r["exact"] for r in complete if r["exact"]>0]
            if gaps:
                put("upFrozenMedian",float(np.median(gaps)),"{:.2f}")
                put("upFrozenMax",float(max(gaps)),"{:.2f}")
    cpu = directory / "cpu_packed/measurements.json"
    if cpu.is_file():
        data=json.loads(cpu.read_text(encoding="utf-8"))
        packed=data["variants"].get("native_int4",{})
        if "native_calls" in packed:
            put("upCpuCalls",packed["native_calls"],"{:d}")
            for method,tag in (("native_int4","Packed"),("decoded_fp32","Decoded")):
                result=data["variants"][method]
                put("upCpu"+tag+"Convert",result["conversion_ms"])
                for n,label in (("1","One"),("8","Eight")):
                    row=result["measurements"][n]
                    put("upCpu"+tag+label,row["median_ms"])
                    if method=="native_int4":
                        put("upCpuLtwo"+label,100*row["relative_logit_l2"],"{:.3f}")
    held = directory / "heldout/runs.csv"
    if held.is_file():
        rows=pd.read_csv(held)
        put("upHeldCases",len(rows),"{:,d}")
        rows=rows.assign(correct=rows.measured_win.eq(rows.predicted_win),
                         bitcorrect=rows.measured_win.eq(rows.bit_win))
        for scope,data in [("All",rows),("Three",rows[rows.bits.eq(3)])]:
            for name,field in (("Model","correct"),("Bit","bitcorrect")):
                put("upHeld"+scope+name,100*data.groupby("family")[field].mean().mean())
        for family,label in (("vit_b","Vit"),("distilbert","Text"),("decoder","Decoder")):
            subset=rows[rows.family.eq(family)]
            put("upHeld"+label+"Cases",len(subset),"{:,d}")
            three=subset[subset.bits.eq(3)]
            put("upHeld"+label+"Sign",100*three.correct.mean())
            put("upHeld"+label+"Bit",100*three.bitcorrect.mean())
        four=rows[rows.bits.eq(4)]
        put("upHeldFourCases",len(four),"{:,d}")
        put("upHeldFourPre",int(four.scale_cert.sum()),"{:,d}")
        put("upHeldFourPost",int(four.observed_cert.sum()),"{:,d}")


CAP_WORD = {.05: "Five", .08: "Eight", .1: "Ten", .125: "TwelveHalf", .2: "Twenty"}
SIZE_WORD = {200: "Small", 500: "Mid", 2000: "Large"}


def _signed(x):
    text = f"{x:+.1f}"
    return "0.0" if text in ("+0.0", "-0.0") else text


def _tpair(prefix, a, b, tie=.1):
    """Paired a - b in points over matched index entries: mean, 95% t interval and W/T/L (ties at |d| <= tie)."""
    from scipy import stats
    d = (100 * (a - b)).dropna()
    if len(d) < 2:
        return None
    half = float(stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    mean = float(d.mean())
    put(prefix, _signed(mean))
    put(prefix + "U", abs(mean))
    put(prefix + "Lo", _signed(mean - half))
    put(prefix + "Hi", _signed(mean + half))
    put(prefix + "Pm", half)
    put(prefix + "W", f"{int((d > tie).sum())}/{int((d.abs() <= tie).sum())}/{int((d < -tie).sum())}")
    return dict(mean=mean, lo=mean - half, hi=mean + half)


def _span(prefix, values, signed=True):
    values = [float(v) for v in values]
    if values:
        put(prefix + "Min", _signed(min(values)) if signed else min(values))
        put(prefix + "Max", _signed(max(values)) if signed else max(values))
        put(prefix + "MinU", abs(min(values)))
        put(prefix + "MaxU", abs(max(values)))


def regime_results():
    """Amendments 2.4 and 2.6-2.9 and the exploratory pilots: macros and the two regime tables."""
    up, pilots = RES / "upgrade", RES / "pilots"
    keys = ["seed", "size", "cap", "method", "test_acc"]

    def wide(frame, index):
        return frame.pivot_table(index=index, columns="method", values="test_acc")

    # 2.4: three independently trained ResNet-18 sources, 4-bit bases, CIFAR-10-C.
    path = up / "source_robustness/runs.csv"
    if path.is_file():
        w = wide(pd.read_csv(path), ["budget_frac", "source_seed", "seed", "corruption"])
        for cap, g in w.groupby(level="budget_frac"):
            word = CAP_WORD[round(cap, 3)]
            _tpair("srsVal" + word, g["braca_quant"], g["validation_ratio_q4"])
            _tpair("srsMag" + word, g["braca_quant"], g["magnitude_q4_lora_r4"])
        put("srsCells", int(len(w) / w.index.get_level_values(0).nunique()), "{:d}")
    exact = [r for p in (up / "source_robustness").glob("exact_*.json") for r in json.loads(p.read_text(encoding="utf-8"))]
    if exact:
        solved = [r for r in exact if r["status"] == "ok"]
        put("exaAttempts", len(exact), "{:d}")
        put("exaSolved", len(solved), "{:d}")
        put("exaOptimal", sum(r["gap"] <= 1e-9 for r in solved), "{:d}")
        gaps = [100 * max(0., r["gap"]) / r["exact"] for r in solved if r["exact"] > 0]
        if gaps:
            put("exaMaxGap", max(gaps))

    # 2.6: task shift regime map (AG News), DistilBERT (rgD) and Qwen2.5-0.5B (rgQ), from the analysis script.
    pairs_path = up / "task_shift_regimes/summary_pairs.csv"
    layers_path = up / "task_shift_regimes/summary_layers.csv"
    pairs = pd.read_csv(pairs_path) if pairs_path.is_file() else None
    names = {"braca_share - validation": "ShareVal", "braca - validation": "FrozenVal",
             "braca_share - best_dense": "ShareDense", "braca - base_only": "FrozenBase"}
    regime_runs = {}
    for model, tag in (("distilbert", "rgD"), ("decoder", "rgQ")):
        path = up / f"task_shift_regimes/{model}/runs.csv"
        if not path.is_file() or pairs is None:
            continue
        runs = pd.read_csv(path)
        runs = runs[runs.status.eq("ok")]
        regime_runs[model] = runs
        put(tag + "Seeds", runs.seed.nunique(), "{:d}")
        put(tag + "Cells", runs[["seed", "size", "cap"]].drop_duplicates().shape[0], "{:d}")
        sub = pairs[pairs.model.eq(model)]
        for _, r in sub.iterrows():
            if r.contrast not in names:
                continue
            key = tag + names[r.contrast] + SIZE_WORD[int(r["size"])] + CAP_WORD[round(r.cap, 3)]
            put(key, _signed(r.mean_pp))
            put(key + "U", abs(r.mean_pp))
            put(key + "Lo", _signed(r.lo_pp))
            put(key + "Hi", _signed(r.hi_pp))
            put(key + "Pm", (r.hi_pp - r.lo_pp) / 2)
            put(key + "W", f"{int(r.wins)}/{int(r.ties)}/{int(r.losses)}")
        frozen = sub[sub.contrast.eq("braca - validation")].mean_pp
        _span(tag + "FrozenVal", frozen)
        put(tag + "FrozenValNeg", int((frozen < 0).sum()), "{:d}")
        put(tag + "Groups", len(frozen), "{:d}")
        share = sub[sub.contrast.eq("braca_share - validation")]
        put(tag + "ShareValPos", int((share.lo_pp > 0).sum()), "{:d}")
        put(tag + "ShareValNegSig", int((share.hi_pp < 0).sum()), "{:d}")
        tight = share[share.cap.le(.08) & share["size"].le(500)]
        _span(tag + "ShareValTight", tight.mean_pp)
        put(tag + "ShareValTightPos", int((tight.lo_pp > 0).sum()), "{:d}")
        _span(tag + "ShareValLarge", share[share["size"].eq(2000)].mean_pp)
        _span(tag + "ShareDense", sub[sub.contrast.eq("braca_share - best_dense")].mean_pp)
        frozen_rows = runs[runs.method.eq("braca")]
        put(tag + "FrozenZero", int(frozen_rows.adapter_bytes.eq(0).sum()), "{:d}")
        put(tag + "FrozenRuns", len(frozen_rows), "{:d}")
        means = runs.groupby(["method", "size", "cap"]).test_acc.mean() * 100
        for method, word in (("base_only", "Base"), ("dense_q3_lora", "DenseThree"), ("loftq4_q3", "LoftThree")):
            if method in means.index.get_level_values(0):
                _span(tag + word + "Acc", means[method].values, signed=False)
        for cap in (.1, .125):
            if "base_only" in means.index.get_level_values(0):
                _span(tag + "BaseAcc" + CAP_WORD[cap], means["base_only"].xs(cap, level="cap").values, signed=False)
        feasible = {m: sorted(runs[runs.method.eq(m)].cap.unique()) for m in DENSE_LIKE}
        put(tag + "DenseFourFeasible", "no" if not any(feasible[m] for m in ("dense_q4_lora", "nf4_lora", "loftq4_q4")) else "yes")
        if layers_path.is_file():
            layers = pd.read_csv(layers_path)
            layers = layers[layers.model.eq(model) & layers.method.eq("braca_share")]
            totals = layers.groupby(["seed", "size", "cap"]).r.transform("sum")
            used = layers[totals > 0]
            put(tag + "ShareAdapterPlans", used[["seed", "size", "cap"]].drop_duplicates().shape[0], "{:d}")
            rank = used.groupby("kind").r.mean()
            put(tag + "RankAtt", rank["attention"])
            put(tag + "RankMlp", rank["mlp"])
        if model == "decoder":
            zero = runs[runs.method.eq("braca_share") & runs.cap.eq(.125) & runs["size"].le(500)]
            put("rgQShareZero", int(zero.adapter_bytes.eq(0).sum()), "{:d}")
            put("rgQShareZeroOf", len(zero), "{:d}")

    # 2.8: SST-2 with pretrained DistilBERT; 10 percent boundary with three seeds.
    path = up / "stage2/a28_sst2/runs.csv"
    if path.is_file():
        s = pd.read_csv(path)
        s = s[s.status.eq("ok")]
        put("sstSeeds", s.seed.nunique(), "{:d}")
        w = wide(s, ["size", "cap", "seed"])
        frozen = []
        for (size, cap), g in w.groupby(level=["size", "cap"]):
            tail = SIZE_WORD[size] + CAP_WORD[round(cap, 3)]
            _tpair("sstShareVal" + tail, g["braca_share"], g["validation"])
            _tpair("sstShareAtt" + tail, g["braca_share"], g["attention_only"])
            _tpair("sstShareBase" + tail, g["braca_share"], g["base_only"])
            result = _tpair("sstFrozenVal" + tail, g["braca_frozen"], g["validation"])
            frozen.append(result["mean"])
        _span("sstFrozenVal", frozen)
        tight = [(float(M["sstShareVal" + SIZE_WORD[n] + CAP_WORD[c]]), float(M["sstShareVal" + SIZE_WORD[n] + CAP_WORD[c] + "Lo"]))
                 for n in (200, 500) for c in (.05, .08)]
        _span("sstShareValTight", [m for m, _ in tight])
        put("sstShareValTightPos", sum(lo > 0 for _, lo in tight), "{:d}")
        _span("sstShareAtt", [float(M["sstShareAtt" + SIZE_WORD[n] + CAP_WORD[c]]) for n in (200, 500) for c in (.05, .08)])
        frozen_rows = s[s.method.eq("braca_frozen")]
        put("sstFrozenZero", int(frozen_rows.adapter_bytes.eq(0).sum()), "{:d}")
        put("sstFrozenRuns", len(frozen_rows), "{:d}")
        share = s[s.method.eq("braca_share")]
        put("sstRankAtt", share.mean_r_attention.mean())
        put("sstRankMlp", share.mean_r_mlp.mean())
    path = up / "stage2/a28_sst2_boundary/runs.csv"
    if path.is_file():
        s = pd.read_csv(path)
        w = wide(s[s.status.eq("ok")], ["size", "cap", "seed"])
        put("sstBSeeds", s.seed.nunique(), "{:d}")
        for (size, cap), g in w.groupby(level=["size", "cap"]):
            tail = SIZE_WORD[size]
            _tpair("sstBShareDense" + tail, g["braca_share"], g["dense_q3_lora"])
            _tpair("sstBShareVal" + tail, g["braca_share"], g["validation"])

    # 2.9: learning-rate tuned AdaLoRA and attention-only LoRA on AG News, seeds 7001-7003.
    path = up / "stage2/a29_adalora/runs.csv"
    if path.is_file() and "distilbert" in regime_runs:
        ada = pd.read_csv(path)
        frames = [regime_runs["distilbert"][keys], ada[keys]]
        for extra in (pilots / "p2/runs.csv", up / "stage2/a29_attention/runs.csv"):
            if extra.is_file():
                x = pd.read_csv(extra)
                frames.append(x[x.method.eq("attention_only")][keys])
        w = wide(pd.concat(frames), ["size", "cap", "seed"])
        w = w[w.index.get_level_values("seed").isin([7001, 7002, 7003])]
        ada_means, att_means = [], []
        for (size, cap), g in w.groupby(level=["size", "cap"]):
            if "adalora" not in g or g["adalora"].isna().all():
                continue
            tail = SIZE_WORD[size] + CAP_WORD[round(cap, 3)]
            ada_means.append(_tpair("tadShareAda" + tail, g["braca_share"], g["adalora"])["mean"])
            att_means.append(_tpair("tadShareAtt" + tail, g["braca_share"], g["attention_only"])["mean"])
        _span("tadShareAda", ada_means)
        _span("tadShareAtt", att_means)
        put("tadCandidates", 9, "{:d}")

    # Exploratory pilots (two seeds): calibrated one-pass pricing and the 2.7 gates.
    path = pilots / "report.csv"
    if path.is_file():
        rep = pd.read_csv(path)
        agn = rep[rep.dataset.eq("agnews")]
        _span("pilFisherVal", agn[agn.contrast.eq("braca_fisher - validation")]["mean"])
        _span("pilSnrVal", agn[agn.contrast.eq("braca_snr - validation")]["mean"])
        _span("pilSnrShare", agn[agn.contrast.eq("braca_snr - braca_share")]["mean"])
    path = pilots / "p1_cifar/runs.csv"
    comparator = RES / "cifar/qbase/runs_sev5_n1000.csv"
    if path.is_file() and comparator.is_file():
        p = pd.read_csv(path)
        c = pd.read_csv(comparator)
        c = c[c.method.eq("validation_ratio_q4") & c.budget_frac.round(3).eq(.1)].set_index(["corruption", "seed"]).test_acc
        for method, word in (("braca_fisher", "Fisher"), ("braca_snr", "Snr")):
            m = p[p.method.eq(method)]
            if not m.empty:
                gg = m.set_index(["corruption", "seed"]).test_acc
                put(f"pil{word}Cifar", _signed(100 * float((gg - c.reindex(gg.index)).mean())))
                put(f"pil{word}CifarShare", 100 * m.adapter_share.mean(), "{:.0f}")
    path = up / "stage2/gates.json"
    if path.is_file():
        g = json.loads(path.read_text(encoding="utf-8"))
        put("gateSnrText", _signed(g["snr_text_gain_vs_frozen_pp"]))
        put("gateSnrCifar", _signed(g["snr_cifar_gap_vs_braca4_pp"]))
        mixed = g["mixed_minus_share_pp_by_cap"]
        put("gateMixedEight", _signed(mixed["0.08"]))
        put("gateMixedTen", _signed(mixed["0.1"]))

    _regime_tables()


DENSE_LIKE = ("dense_q4_lora", "dense_q3_lora", "nf4_lora", "loftq4_q4", "loftq4_q3")


def _cell(key):
    if key not in M:
        return "--"
    return f"${M[key]}$ [${M[key + 'Lo']}$, ${M[key + 'Hi']}$] {M[key + 'W']}"


def _regime_tables():
    """tab_regimes.tex: layerwise minus uniform split at matched adapter bytes for the three text settings."""
    lines = [r"\begin{tabular}{@{}rrlll@{}}\toprule",
             r"$N$ & Cap & DistilBERT, AG News & DistilBERT, SST-2 & Qwen2.5-0.5B, AG News \\\midrule"]
    any_row = False
    for size in (200, 500, 2000):
        for cap in (.05, .08, .1, .125):
            tail = SIZE_WORD[size] + CAP_WORD[cap]
            sst = "sstShareVal" + tail if cap <= .08 else ("sstBShareVal" + SIZE_WORD[size] if cap == .1 else "")
            cells = [_cell("rgDShareVal" + tail), _cell(sst) if sst else "--", _cell("rgQShareVal" + tail)]
            if all(c == "--" for c in cells):
                continue
            any_row = True
            pct = f"{100 * cap:g}\\%"
            lines.append(f"{size:,} & {pct} & " + " & ".join(cells) + r" \\")
        if size != 2000:
            lines.append(r"\addlinespace")
    short = [r"\begin{tabular}{@{}rrrrr@{}}\toprule",
             r" & & \multicolumn{2}{c}{DistilBERT} & Qwen2.5 \\ \cmidrule(lr){3-4}\cmidrule(lr){5-5}",
             r"$N$ & Cap & AG News & SST-2 & AG News \\ \midrule"]
    for size in (200, 500):
        for cap in (.05, .08, .1, .125):
            tail = SIZE_WORD[size] + CAP_WORD[cap]
            sst = "sstShareVal" + tail if cap <= .08 else ("sstBShareVal" + SIZE_WORD[size] if cap == .1 else "")
            cells = []
            for key in ("rgDShareVal" + tail, sst, "rgQShareVal" + tail):
                cells.append(f"${M[key]}\\pm{M[key + 'Pm']}$" if key and key in M else "--")
            short.append(f"{size:,} & {100 * cap:g}\\% & " + " & ".join(cells) + r" \\")
        if size == 200:
            short.append(r"\addlinespace")
    if any_row:
        (PAPER.parent / "tab_regimes_letter.tex").write_text("\n".join(short + [r"\bottomrule\end{tabular}"]) + "\n",
                                                            encoding="utf-8")
        (PAPER.parent / "tab_regimes.tex").write_text("\n".join(lines + [r"\bottomrule\end{tabular}"]) + "\n",
                                                     encoding="utf-8")


def main():
    vit_data = vit_runs()
    speech_qbase_runs()
    cifar_table()
    speech_table()
    bench_table()
    invariance()
    robustness()
    denoising()
    tabular()
    latex_tables()
    memory()
    synthetic()
    cifar()
    cifar_extra()
    cifar_qbraca()
    cifar_scarce()
    cifar_qbraca_scarce()
    speech_qbraca()
    speech_matched_precision()
    cifar_qbase()
    cifar_matched_extensions()
    vit(vit_data)
    precision()
    review_results()
    speech()
    distortion()
    rpca()
    historical_checks()
    upgrade_results()
    regime_results()
    expected =[f"sy{t}{m}{q}" for t in ("Ph", "Of") for m in ("Braca", "Val", "Base", "Adapt", "Half")
                for q in ("MeanRegretPct", "ExactPct")] + [f"sy{t}PremisePct" for t in ("Ph", "Of")]
    expected += [f"cf{m}{f}" for m in ("Wrel", "Braca", "Quant", "Val", "Svd", "RankK", "Mag", "ZeroC", "Rand", "Unif")
                 for f in ("Ten", "Twenty", "Thirtyfive")] + ["cfBnRecal", "cfFullFt", "cfLora", "cfZeroDense", "cfCells", "cfCellsWrel", "cfPairs"]
    expected += [f"cfD{m}{q}" for m in ("Braca", "Quant", "Val", "Svd", "RankK", "Mag", "ZeroC", "Rand", "Unif") for q in ("", "Lo", "Hi", "W", "Ex")]
    expected += [f"cfD{m}{f}{q}" for m in ("Quant", "Val", "Mag", "RankK", "Svd", "Unif") for f in ("Ten", "Twenty", "Thirtyfive")
                 for q in ("", "Lo", "Hi", "W", "Ex")] + [f"cfWrelBest{f}" for f in ("Ten", "Twenty", "Thirtyfive")] + ["cfPairsPerBudget", "cfWrelSelMin", "cfMaxExShift"]
    expected += [f"cfQuant{q}{f}" for q in ("Bits", "ByteShare") for f in ("Ten", "Twenty", "Thirtyfive")]
    expected += ["dnSureMcReps", "dnSureMcComparisons", "dnSureMcMaxRelPct", "dnSureMcMaxZ", "dnSureMcTieMaxRelPct"]
    expected += [f"cfDAda{f}{q}" for f in ("Ten", "Twenty", "Thirtyfive") for q in ("", "U", "Lo", "Hi", "W")]
    expected += [f"sp{m}{f}" for m in ("Wrel", "Quant", "Val", "Mag", "Ada", "RankK") for f in ("Ten", "Twenty", "Thirtyfive")]
    expected += [f"spD{m}{f}{q}" for m in ("Quant", "Val", "Mag", "Ada", "RankK") for f in ("Ten", "Twenty", "Thirtyfive")
                 for q in ("", "U", "Lo", "Hi", "W")] + [f"spWrelBest{f}" for f in ("Ten", "Twenty", "Thirtyfive")]
    expected += [f"sp{q}{f}{s}" for q, s in (("BestOther", ""), ("BestOther", "Name"), ("DBest", ""), ("DBest", "Lo"),
                                            ("DBest", "Hi"), ("DBest", "W")) for f in ("Ten", "Twenty", "Thirtyfive")]
    expected += ["spCells", "spPairsPerBudget", "spSourceClean", "spSourceZeroNoisy", "spBnRecal", "spFullFt", "spLora"]
    expected += [f"dl{b}{s}{q}" for b in ("Cf", "Sp") for s in ("Zero", "Adapt", "AdaptNoRand", "AdaptWb", "AdaptNoRandWb") for q in ("Med", "Min", "Max", "Neg", "Cells")]
    expected += [f"cf{m}Five" for m in ("Wrel", "Val", "Mag", "Ada", "Svd", "ZeroC")] + [
        f"cfD{m}Five{q}" for m in ("Val", "Mag", "Ada", "Svd") for q in ("", "U", "Lo", "Hi", "W")] + [
        "cfFiveCells", "cfFiveCapMiB", "cfFiveQuantTwoBitMiB", "cfFiveQuantFeasible", "cfFiveWrelMiB", "cfWrelBestFive"]
    if extra_runs("b08") is not None and extra_runs("b125") is not None:
        expected += [f"cf{m}{f}" for m in ("Wrel", "Val", "Mag", "Ada", "Svd", "Quant") for f in ("Eight", "TwelveHalf")] + [
            f"cfD{m}{f}{q}" for m in ("Val", "Mag", "Ada", "Svd", "Quant") for f in ("Eight", "TwelveHalf")
            for q in ("", "U", "Lo", "Hi", "W")] + [f"cf{q}{f}" for q in ("WrelBest", "QuantBits") for f in ("Eight", "TwelveHalf")] + [
            f"cf{f}{q}" for f in ("Eight", "TwelveHalf") for q in ("Cells", "CapMiB")] + ["cfQuantFourBitMiB"]
    if all(scarce_pair(f) is not None for _, f, _ in SCARCE):
        expected += [f"cf{m}{f}Ns" for m in ("Wrel", "Val", "Quant", "Mag", "Svd", "Ada") for f in ("Eight", "Ten")] + [
            f"cfD{m}{f}Ns{c}{q}" for m in ("Val", "Quant", "Mag", "Svd", "Ada") for f in ("Eight", "Ten")
            for c in ("", "Chg") for q in ("", "U", "Lo", "Hi", "W")] + [f"cfWrelBest{f}Ns" for f in ("Eight", "Ten")]
    for name in expected:
        M.setdefault(name, r"\textbf{??}")
    PAPER.parent.mkdir(parents=True, exist_ok=True)
    bind_table_results()
    lines = ["% AUTO-GENERATED by code/braca/scripts/export_macros.py from result files. Do not edit by hand."]
    for k in sorted(M):
        # Typeset a leading minus as a minus sign (not a hyphen) in text and math mode alike.
        value = re.sub(r"^-(?=[0-9.])", r"\\ensuremath{-}", str(M[k]))
        lines.append(f"\\newcommand{{\\{k}}}{{{value}}}")
    PAPER.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if "--preserve-results" not in sys.argv:
        (RES / "tables" / "macros.json").write_text(json.dumps(M, indent=1))
    print(f"{len(M)} macros -> {PAPER}")
    public_pages(vit_data)


if __name__ == "__main__":
    main()
