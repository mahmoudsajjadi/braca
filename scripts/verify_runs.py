"""Completeness and integrity checks of the result files used in the paper (run before export_macros.py).

For each suite: expected key grid vs present keys, duplicates, non-finite metrics, byte-budget compliance of every
budgeted run, and suite-specific checks (AdaLoRA settings and final adapter storage; speech split disjointness;
distortion-link coverage; independent-draw SURE check). Writes results/tables/run_verification.json and exits 1
if any check fails.
Usage: python scripts/verify_runs.py
"""
from __future__ import annotations

import hashlib
import itertools
import math
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CORR = ["gaussian_noise", "defocus_blur", "fog", "jpeg_compression", "contrast"]
NOISES = ["white_noise", "pink_noise", "running_tap", "exercise_bike", "doing_the_dishes"]
BUDGETS = [0.1, 0.2, 0.35]
SEEDS = [0, 1, 2]
out, ok = {}, True


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    out.setdefault("checks", []).append(dict(check=name, passed=bool(cond), detail=detail))
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")


def grid(df, keys, expected, method):
    sub = df[df.method == method]
    have = set(map(tuple, sub[keys].itertuples(index=False, name=None)))
    dup = int(sub.duplicated(keys).sum())
    missing = sorted(set(expected) - have)
    return len(have), dup, missing


def budget_limits(df, total_conv_bytes, fixed_bytes):
    """Budgeted rows must not exceed frac * dense conv bytes + fixed bytes (the allocator's cap)."""
    b = df[df.budget_frac.notna()]
    cap = b.budget_frac * total_conv_bytes + fixed_bytes
    return int((b.bytes > cap + 1).sum()), len(b)


# ---------------------------------------------------------------- CIFAR AdaLoRA
f = RES / "cifar" / "adalora" / "runs_sev5_n1000.csv"
if f.exists():
    ad = pd.read_csv(f)
    exp = list(itertools.product(CORR, SEEDS, BUDGETS))
    n, dup, miss = grid(ad, ["corruption", "seed", "budget_frac"], exp, "adalora")
    check("adalora: 45 unique (corruption, seed, budget) keys", n == 45 and not miss, f"{n} keys, missing {miss}")
    check("adalora: no duplicates", dup == 0, f"{dup}")
    check("adalora: finite val/test accuracy", np.isfinite(ad[["val_acc", "test_acc"]]).all().all())
    check("adalora: stored bytes <= budget bytes in every run", (ad.bytes <= ad.budget_bytes).all(),
          f"max bytes/budget {float((ad.bytes / ad.budget_bytes).max()):.5f}")
    main = pd.read_csv(RES / "cifar" / "main" / "runs_sev5_n1000.csv")
    sv = main[main.method == "svd_then_lora_r4"].set_index(["corruption", "seed", "budget_frac"])
    same = [json.loads(r.lora_r4_plan) == json.loads(sv.loc[(r.corruption, r.seed, r.budget_frac)].plan)
            for r in ad.itertuples()]
    check("adalora: base plan identical to svd_then_lora_r4 of the same cell", all(same), f"{sum(same)}/{len(same)}")
    plans = [json.loads(p) for p in ad.plan]
    ranks = [v[1] for p in plans for v in p.values()]
    check("adalora: final kept ranks within the initial r0 = 6", max(ranks) <= 6, f"max kept rank {max(ranks)}")
    meta = json.loads((RES / "cifar" / "adalora" / "meta_sev5_n1000.json").read_text())
    check("adalora: settings recorded", all(k in meta for k in ("r0", "orth_weight", "t_init", "t_final", "beta", "lr_adapt")),
          json.dumps({k: meta.get(k) for k in ("r0", "r_target_bytes_equivalent", "orth_weight", "t_init", "t_final", "beta",
                                               "lr_adapt", "epochs")}))
    out["adalora"] = dict(file=str(f.relative_to(ROOT)), sha256_16=sha(f), rows=len(ad),
                          sum_r_range=[int(ad.sum_r.min()), int(ad.sum_r.max())],
                          selected_lr=ad.lr.value_counts().to_dict(), fill_ratio_min=float((ad.bytes / ad.budget_bytes).min()))

# ---------------------------------------------------------------- CIFAR main + v1.3 coverage at each budget
fm, fv = RES / "cifar" / "main" / "runs_sev5_n1000.csv", RES / "cifar" / "v13" / "runs_sev5_n1000.csv"
if fm.exists() and fv.exists():
    c = pd.concat([pd.read_csv(fm), pd.read_csv(fv)])
    for m in ["braca_wrel", "validation_ratio", "quant_then_lora_r4", "magnitude_then_lora_r4", "svd_then_lora_r4",
              "trainable_rankK", "uniform_half", "braca_sure", "zero_shot_compressed", "random_base_control"]:
        n, dup, miss = grid(c, ["corruption", "seed", "budget_frac"], list(itertools.product(CORR, SEEDS, BUDGETS)), m)
        check(f"cifar {m}: 45 keys, no duplicates", n == 45 and dup == 0 and not miss, f"{n} keys, {dup} dup")
    if f.exists():  # the AdaLoRA rows record the byte cap of each budget (same model, same budgets)
        cap = ad.groupby("budget_frac").budget_bytes.first()
        b = c[c.budget_frac.notna()]
        over = b[b.bytes > b.budget_frac.map(cap)]
        check("cifar: every budgeted run within its byte cap", over.empty,
              f"{len(b)} runs; over cap: {sorted(set(over.method))}; caps {cap.to_dict()}")

# ---------------------------------------------------------------- CIFAR added budgets (protocol 1.6: 5%; 1.7: 8%, 12.5%;
# 1.8: n_loc = 250 at 8% and 10%)
for tag, frac, prot, nloc in (("b05", 0.05, 1.6, 1000), ("b08", 0.08, 1.7, 1000), ("b125", 0.125, 1.7, 1000),
                              ("n250_b08", 0.08, 1.8, 250), ("n250_b10", 0.10, 1.8, 250)):
    f5 = RES / "cifar" / tag / f"runs_sev5_n{nloc}.csv"
    if not f5.exists():
        continue
    lab = f"cifar {100 * frac:g}%" + (f" n={nloc}" if nloc != 1000 else "")
    b5 = pd.read_csv(f5)
    check(f"{lab}: every row has n_loc {nloc} and severity 5", (b5.n_loc == nloc).all() and (b5.severity == 5).all())
    fm = RES / "cifar" / tag / f"meta_sev5_n{nloc}.json"
    check(f"{lab}: run finished (meta file written)", fm.exists(), str(fm.relative_to(ROOT)))
    if not fm.exists():
        continue
    meta5 = json.loads(fm.read_text())
    check(f"{lab}: meta budget_frac {frac} and protocol {prot}", meta5["budget_frac"] == frac and meta5["protocol_version"] == prot
          and (b5.budget_frac == frac).all(), f"{meta5['budget_frac']}, {meta5['protocol_version']}")
    exp5 = list(itertools.product(CORR, SEEDS, [frac]))
    for m in ["braca_wrel", "validation_ratio", "magnitude_then_lora_r4", "adalora", "svd_then_lora_r4", "uniform_half",
              "zero_shot_compressed", "zero_shot_compressed_wrel"]:
        n, dup, miss = grid(b5, ["corruption", "seed", "budget_frac"], exp5, m)
        check(f"{lab} {m}: 15 keys, no duplicates", n == 15 and dup == 0 and not miss, f"{n} keys, {dup} dup")
    check(f"{lab}: finite val/test accuracy", np.isfinite(b5[["val_acc", "test_acc"]].fillna(0)).all().all()
          and np.isfinite(b5.test_acc).all())
    cap5 = meta5["budget_bytes"]
    check(f"{lab}: every run within the byte cap", (b5.bytes <= cap5).all() and (b5.budget_bytes == cap5).all(),
          f"cap {cap5} B ({cap5 / 2 ** 20:.3f} MiB); max {int(b5.bytes.max())} B")
    if f.exists():
        caps = ad.groupby("budget_frac").budget_bytes.first()
        lo = caps[caps.index < frac]
        hi = caps[caps.index > frac]
        check(f"{lab}: cap between the neighbouring main-run caps", (lo < cap5).all() and (hi > cap5).all(),
              f"{list(map(int, lo))} < {cap5} < {list(map(int, hi))}")
        if frac in caps.index:
            check(f"{lab}: cap equal to the main-run cap of the same budget", int(caps[frac]) == cap5, f"{int(caps[frac])} = {cap5}")
    ref = RES / "cifar" / f"b{round(100 * frac):02d}" / "meta_sev5_n1000.json"
    if nloc != 1000 and ref.exists():  # same cap as the n = 1000 run of the same added budget, so only n_loc differs
        check(f"{lab}: cap equal to the n=1000 run", json.loads(ref.read_text())["budget_bytes"] == cap5)
    need = {int(k): v for k, v in meta5["quant_lora_r4_bytes_by_bits"].items()}
    fit = [k for k in (8, 4, 3, 2) if need[k] <= cap5]
    qr = b5[b5.method == "quant_then_lora_r4"]
    if fit:
        n, dup, miss = grid(b5, ["corruption", "seed", "budget_frac"], exp5, "quant_then_lora_r4")
        check(f"{lab} quant_then_lora_r4: 15 keys at the largest bit width that fits ({fit[0]})",
              meta5["quant_feasible_bits"] == fit[0] and n == 15 and dup == 0 and (qr.bits == fit[0]).all(),
              f"needs {need[fit[0]]} B vs cap {cap5} B")
    else:
        check(f"{lab}: quantized base + LoRA r=4 infeasible (2 bits exceed the cap) and not run",
              meta5["quant_feasible_bits"] is None and qr.empty, f"2-bit + LoRA needs {need[2]} B vs cap {cap5} B")
    a5 = b5[b5.method == "adalora"]
    check(f"{lab} adalora: bytes <= budget", (a5.bytes <= a5.budget_bytes).all())
    out[f"cifar_{tag}"] = dict(file=str(f5.relative_to(ROOT)), sha256_16=sha(f5), rows=len(b5), cap_bytes=cap5,
                               quant_lora_bytes_by_bits=need, quant_feasible_bits=meta5["quant_feasible_bits"])

# ---------------------------------------------------------------- quantized-base BRaCA (protocols 1.9-1.11)
def _ref_caps(bench):
    """Byte caps of the fp32 runs by budget: AdaLoRA rows of the main runs plus the added-budget meta files."""
    caps = {}
    fa = RES / bench / ("adalora" if bench == "cifar" else "main") / ("runs_sev5_n1000.csv" if bench == "cifar" else "runs_snr0_n1000.csv")
    if fa.exists():
        x = pd.read_csv(fa)
        x = x[x.method == "adalora"]
        caps.update({round(k, 3): int(v) for k, v in x.groupby("budget_frac").budget_bytes.first().items()})
    if bench == "cifar":
        for tag in ("b05", "b08", "b125"):
            mf = RES / "cifar" / tag / "meta_sev5_n1000.json"
            if mf.exists():
                mm = json.loads(mf.read_text())
                caps[round(mm["budget_frac"], 3)] = int(mm["budget_bytes"])
    return caps


sys.path.insert(0, str(ROOT / "src"))
from braca import qbraca as _qb  # noqa: E402

for bench, tag, stem, prot, nloc, cells_list in (
        ("cifar", "qbraca", "sev5_n1000", "1.9", 1000, CORR),
        ("speech", "qbraca", "snr0_n1000", "1.10", 1000, NOISES),
        ("cifar", "qbraca_n250", "sev5_n250", "1.11", 250, CORR)):
    fq = RES / bench / tag / f"runs_{stem}.csv"
    if not fq.exists():
        continue
    lab = f"{bench} quantized BRaCA" + (f" n={nloc}" if nloc != 1000 else "")
    qb = pd.read_csv(fq)
    fmq = RES / bench / tag / f"meta_{stem}.json"
    check(f"{lab}: run finished (meta file written)", fmq.exists())
    if not fmq.exists():
        continue
    mq = json.loads(fmq.read_text())
    fr_q = [round(x, 3) for x in mq["fracs"]]
    check(f"{lab}: protocol {prot}, 4-bit base throughout",
          str(mq["protocol_version"]) == prot and int(mq["bits"]) == 4 and (qb.bits == 4).all(), f"{mq['protocol_version']}, {mq['bits']} bits")
    qb["budget_frac"] = qb.budget_frac.round(3)
    n, dup, miss = grid(qb, ["corruption", "seed", "budget_frac"], list(itertools.product(cells_list, SEEDS, fr_q)), "braca_quant")
    check(f"{lab}: {15 * len(fr_q)} keys (15 cells x {len(fr_q)} budgets), no duplicates",
          n == 15 * len(fr_q) and dup == 0 and not miss, f"{n} keys, {dup} dup")
    check(f"{lab}: n_loc {nloc}, finite accuracy",
          (qb.n_loc == nloc).all() and np.isfinite(qb[["val_acc", "test_acc"]]).all().all())
    check(f"{lab}: every run within its byte cap", (qb.bytes <= qb.budget_bytes).all(),
          f"max bytes/cap {float((qb.bytes / qb.budget_bytes).max()):.4f}")
    rc = _ref_caps(bench)
    got = {k: int(v) for k, v in qb.groupby("budget_frac").budget_bytes.first().items()}
    check(f"{lab}: caps equal to the fp32 caps of the same budgets", all(rc.get(k) == v for k, v in got.items()),
          ", ".join(f"{k:g}: {v}" for k, v in sorted(got.items())))
    shp = RES / bench / tag / "conv_shapes.json"
    check(f"{lab}: layer shapes recorded", shp.exists())
    if shp.exists():
        cs = json.loads(shp.read_text())
        bad = 0
        for _, row in qb.iterrows():
            plan = json.loads(row.plan)
            tot = cs["fixed_values"] * 4 + sum(_qb.layer_bytes(*cs["layers"][nm], k, r, bool(dn), int(row.bits))
                                                for nm, (k, r, dn) in plan.items())
            bad += int(tot != int(row.bytes))
        check(f"{lab}: stored bytes recomputed from every plan", bad == 0, f"{bad} mismatches of {len(qb)}")
    out[f"{bench}_{tag}"] = dict(file=str(fq.relative_to(ROOT)), sha256_16=sha(fq), rows=len(qb), bits=int(mq["bits"]))

# ---------------------------------------------------------------- 4-bit baselines (1.12) and ViT-Tiny (1.13)
from braca import memory as _mem  # noqa: E402


def _recomputed_bytes(row, shapes, fixed_vals):
    """Stored bytes of one run recomputed from its plan with the accounting of its method."""
    plan = json.loads(row["plan"])
    if plan.keys() != shapes.keys():
        return None
    meth, tot = row["method"], fixed_vals * 4
    nnz = json.loads(row["nnz"]) if meth.startswith("magnitude_q") else None
    for nm, (k, r, dn) in plan.items():
        m_, n_ = shapes[nm]
        ad = (m_ + n_) * r * 4
        if meth == "braca_quant" or meth.startswith("validation_ratio_q"):
            tot += _qb.layer_bytes(m_, n_, k, r, bool(dn), int(row["bits"]))
        elif meth.startswith("magnitude_q"):
            tot += _qb.sparse_bytes_q(m_, n_, nnz[nm], int(row["bits"])) + ad
        elif meth == "magnitude_then_lora_r4":
            nz = _mem.max_nnz_for_bytes(m_, n_, (m_ * n_ if dn else (m_ + n_) * k) * 4)
            tot += _mem.sparse_bytes(m_, n_, nz).total + ad
        elif meth == "quant_then_lora_r4":
            tot += -(-m_ * n_ * int(row["bits"]) // 8) + 4 * m_ + ad
        else:  # fp32 low-rank or dense base
            tot += (m_ * n_ if dn else (m_ + n_) * k) * 4 + ad
    return tot


for lab, fq, shp_file, prot, methods in (
        ("cifar 4-bit baselines", RES / "cifar" / "qbase" / "runs_sev5_n1000.csv", RES / "cifar" / "qbraca" / "conv_shapes.json", "1.12",
         ["validation_ratio_q4", "magnitude_q4_lora_r4"]),
        ("cifar 4-bit scarce baselines", RES / "cifar" / "qbase_n250" / "runs_sev5_n250.csv",
         RES / "cifar" / "qbraca" / "conv_shapes.json", "1.15", ["validation_ratio_q4", "magnitude_q4_lora_r4"]),
        ("cifar 4-bit higher baselines", RES / "cifar" / "qbase_higher" / "runs_sev5_n1000.csv",
         RES / "cifar" / "qbraca" / "conv_shapes.json", "1.16", ["validation_ratio_q4", "magnitude_q4_lora_r4"]),
        ("speech 4-bit baselines", RES / "speech" / "qbase" / "runs_snr0_n1000.csv",
         RES / "speech" / "qbraca" / "conv_shapes.json", "1.14", ["validation_ratio_q4", "magnitude_q4_lora_r4"]),
        ("vit main", RES / "vit" / "main" / "runs_sev5_n1000.csv", RES / "vit" / "layer_shapes.json", "1.13",
         ["braca_wrel", "braca_quant", "magnitude_then_lora_r4", "validation_ratio"]),
        ("vit 4-bit baselines", RES / "vit" / "qbase" / "runs_sev5_n1000.csv", RES / "vit" / "layer_shapes.json", "1.13",
         ["validation_ratio_q4", "magnitude_q4_lora_r4"])):
    is_vit = lab.startswith("vit ")
    is_speech = lab.startswith("speech ")
    additional = {"1.15": (250, [0.08, 0.10]), "1.16": (1000, [0.125, 0.20])}.get(prot)
    if (is_vit and shp_file.exists()) or ((is_speech or additional) and fq.parent.is_dir()):
        check(f"{lab}: result CSV exists", fq.is_file())
    if not fq.is_file():
        continue
    x = pd.read_csv(fq)
    fm = fq.with_name(fq.name.replace("runs_", "meta_")).with_suffix(".json")
    check(f"{lab}: run finished (meta file written)", fm.exists())
    if not fm.exists():
        continue
    mt = json.loads(fm.read_text())
    check(f"{lab}: protocol {prot}", str(mt["protocol_version"]) == prot, str(mt["protocol_version"]))
    fr = [round(v, 3) for v in mt["fracs"]]
    if is_vit:
        expected_fracs = [0.05, 0.08, 0.10, 0.20]
        check(f"{lab}: all four specified storage budgets", sorted(fr) == expected_fracs)
        check(f"{lab}: ViT bases use 4 bits", mt["qbits"] == 4 and
              x[x.method.isin(["braca_quant", "validation_ratio_q4", "magnitude_q4_lora_r4"])].bits.eq(4).all())
        fr = expected_fracs
    if is_speech:
        check(f"{lab}: specified budgets, 4-bit bases and 0 dB", sorted(fr) == BUDGETS and
              mt["bits"] == 4 and x.bits.eq(4).all() and x.severity.eq(0).all())
        check(f"{lab}: 90 runs, specified methods and selected ratios",
              len(x) == 90 and x.method.isin(methods).all() and
              x.loc[x.method.eq("validation_ratio_q4"), "selected_ratio"].isin(mt["ratios"]).all())
        fr = BUDGETS
    nloc = 1000
    if additional:
        nloc, expected_fracs = additional
        check(f"{lab}: specified grid, 4-bit bases and severity 5", sorted(fr) == expected_fracs and
              mt["bits"] == 4 and x.bits.eq(4).all() and x.severity.eq(5).all())
        check(f"{lab}: expected methods and selected ratios",
              x.method.isin(methods).all() and
              x.loc[x.method.eq("validation_ratio_q4"), "selected_ratio"].isin(mt["ratios"]).all())
        fr = expected_fracs
    cells = NOISES if is_speech else CORR
    x["budget_frac"] = x.budget_frac.round(3)
    for m in methods:
        n, dup, miss = grid(x, ["corruption", "seed", "budget_frac"], list(itertools.product(cells, SEEDS, fr)), m)
        check(f"{lab} {m}: {15 * len(fr)} keys, no duplicates", n == 15 * len(fr) and dup == 0 and not miss, f"{n} keys, {dup} dup")
    bud = x[x.budget_frac.notna()]
    check(f"{lab}: finite accuracy, n_loc {nloc}", np.isfinite(x[["val_acc", "test_acc"]]).all().all() and x.n_loc.eq(nloc).all())
    check(f"{lab}: every run within its byte cap", (bud.bytes <= bud.budget_bytes).all(),
          f"max bytes/cap {float((bud.bytes / bud.budget_bytes).max()):.4f}")
    sh = json.loads(shp_file.read_text())
    fixed_vals = sh["fixed_values"]
    dense_vals = sh.get("dense_values", sh.get("dense_conv_values"))
    caps = {f: int(f * dense_vals * 4) + fixed_vals * 4 for f in fr}
    check(f"{lab}: caps follow int(frac * dense * 4) + fixed * 4",
          bud.budget_bytes.eq(bud.budget_frac.map(caps)).all(),
          ", ".join(f"{k:g}: {v}" for k, v in sorted(caps.items())))
    if not is_vit and (fq.parent.name == "qbase" or additional):
        rc = _ref_caps("speech" if is_speech else "cifar")
        check(f"{lab}: caps equal to the fp32 caps of the same budgets", all(rc.get(k) == v for k, v in caps.items()))
    if is_speech or additional:
        check(f"{lab}: completion metadata matches the computed caps",
              {float(k): int(v) for k, v in mt["budget_bytes_by_frac"].items()} == caps)
    bad = sum(int(_recomputed_bytes(r, sh["layers"], fixed_vals) != int(r["bytes"])) for _, r in bud.iterrows())
    check(f"{lab}: stored bytes recomputed from every plan", bad == 0, f"{bad} mismatches of {len(bud)}")
    if lab == "vit main":
        for ref in ("zero_shot_dense", "full_ft_dense"):
            n, dup, miss = grid(x, ["corruption", "seed"], itertools.product(CORR, SEEDS), ref)
            check(f"{lab} {ref}: 15 cells", n == 15 and dup == 0 and not miss)
        q = bud[bud.method == "quant_then_lora_r4"]
        lora_units = sum(m_ + n_ for m_, n_ in sh["layers"].values()) * 4 * 4
        costs = {
            bits: sum(-(-m_ * n_ * bits // 8) + 4 * m_ for m_, n_ in sh["layers"].values())
            + lora_units + fixed_vals * 4
            for bits in (8, 4, 3, 2)
        }
        fits = {f: next((bits for bits, cost in costs.items() if cost <= caps[f]), None) for f in fr}
        feasible = [f for f, bits in fits.items() if bits is not None]
        n, dup, miss = grid(q, ["corruption", "seed", "budget_frac"],
                            itertools.product(CORR, SEEDS, feasible), "quant_then_lora_r4")
        check(f"{lab} quant_then_lora_r4: exactly the feasible cells at the largest fitting precision",
              n == 15 * len(feasible) and dup == 0 and not miss and q.bits.eq(q.budget_frac.map(fits)).all(),
              ", ".join(f"{f:g}: {bits if bits is not None else 'infeasible'}" for f, bits in fits.items()))
    out[lab.replace(" ", "_")] = dict(file=str(fq.relative_to(ROOT)), sha256_16=sha(fq), rows=len(x))

# ---------------------------------------------------------------- speech
fs = RES / "speech" / "main" / "runs_snr0_n1000.csv"
if fs.exists():
    s = pd.read_csv(fs)
    exp = list(itertools.product(NOISES, SEEDS, BUDGETS))
    for m in ["braca_wrel", "validation_ratio", "quant_then_lora_r4", "magnitude_then_lora_r4", "svd_then_lora_r4",
              "trainable_rankK", "uniform_half", "braca_sure", "zero_shot_compressed", "random_base_control", "adalora",
              "zero_shot_compressed_wrel"]:
        n, dup, miss = grid(s, ["corruption", "seed", "budget_frac"], exp, m)
        check(f"speech {m}: 45 keys, no duplicates", n == 45 and dup == 0 and not miss, f"{n} keys, {dup} dup, missing {len(miss)}")
    for m in ["zero_shot_dense", "bn_recal_dense", "full_ft_dense", "lora_dense_r8"]:
        sub = s[s.method == m]
        check(f"speech {m}: 15 cells", sub.groupby(["corruption", "seed"]).ngroups == 15 and not sub.duplicated(["corruption", "seed"]).any())
    check("speech: finite accuracies", np.isfinite(s.test_acc).all() and np.isfinite(s.val_acc).all())
    a = s[s.method == "adalora"]
    check("speech adalora: bytes <= budget", (a.bytes <= a.budget_bytes).all())
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        from speech_common import SPEECH, bucket, load_split
        spk = {k: set(load_split(k)[3]) for k in ("train", "val", "test")}
        src = {x for x in spk["train"] if bucket(x, 20) != 0}
        srcval = {x for x in spk["train"] if bucket(x, 20) == 0}
        tval = {x for x in spk["val"] if bucket(x, 5) == 0}
        pool = spk["val"] - tval
        sets = dict(source=src, source_val=srcval, adapt_pool=pool, target_val=tval, test=spk["test"])
        inter = {f"{a}&{b}": len(sets[a] & sets[b]) for a, b in itertools.combinations(sets, 2)}
        check("speech: speaker sets pairwise disjoint", all(v == 0 for v in inter.values()), json.dumps(inter))
        out["speech_speakers"] = {k: len(v) for k, v in sets.items()}
    except Exception as e:  # data not present in a standalone checkout
        check("speech: speaker disjointness (data present)", False, repr(e))
    out["speech"] = dict(file=str(fs.relative_to(ROOT)), sha256_16=sha(fs), rows=len(s))

# ---------------------------------------------------------------- distortion link
for bench, n_cells in (("cifar", 15), ("speech", 15)):
    fd = RES / bench / "distortion_link.csv"
    if fd.exists():
        d = pd.read_csv(fd)
        cells = d.groupby(["corruption", "seed"]).ngroups
        check(f"distortion {bench}: {n_cells} cells, finite D", cells == n_cells and np.isfinite(d[["D", "D_global"]]).all().all()
              and (d.D >= 0).all(), f"{cells} cells, {len(d)} rows")
        out[f"distortion_{bench}"] = dict(rows=len(d), cells=cells, methods=sorted(d.method.unique()))

# ---------------------------------------------------------------- SURE independent-draw check
fu = RES / "theory_checks" / "sure_unbiased.json"
if fu.exists():
    u = json.loads(fu.read_text())
    rows = u["rows"]
    check("sure check: 153 comparisons x reps, |z| below Bonferroni bound", len(rows) == 153 and
          u["summary"]["max_abs_z"] < u["summary"]["bonferroni_z_5pct"],
          f"max|z| {u['summary']['max_abs_z']:.2f} < {u['summary']['bonferroni_z_5pct']:.2f}; reps {u['summary']['reps']}")

# ---------------------------------------------------------------- independent direct-observation draws
ind = RES / "denoising_independent"
manifest = ind / "meta.json"
if manifest.is_file():
    setup = json.loads(manifest.read_text(encoding="utf-8"))
    cal = pd.read_csv(ind / "calibration.csv")
    eva = pd.read_csv(ind / "evaluation.csv")
    key = ["spectrum", "gamma", "eta"]
    loss_columns = [c for c in eva if c.startswith("loss_")]
    check("independent denoising: recorded calibration and evaluation grids",
          cal.groupby(key).size().eq(setup["rank_budget"] + 1).all()
          and eva.groupby(key).size().eq(setup["evaluation_draws"]).all()
          and eva.groupby(key).ngroups == setup["settings"]
          and not eva.duplicated(key + ["trial"]).any()
          and not cal.duplicated(key + ["rank"]).any())
    fixed = cal.loc[cal.groupby(key).estimated_fixed_risk.idxmin(), key + ["rank"]]
    cells = eva.merge(fixed, on=key, validate="many_to_one")
    check("independent denoising: selected calibration rank carried into evaluation",
          len(cells) == len(eva) and cells.r_fixed.eq(cells["rank"]).all())
    check("independent denoising: finite losses and pointwise realized minimum",
          np.isfinite(eva[loss_columns]).all().all()
          and eva[loss_columns].ge(eva.loss_realized - 1e-12, axis="index").all().all())
    out["independent_denoising"] = dict(cases=len(eva), sha256_16=sha(ind / "evaluation.csv"))

# ---------------------------------------------------------------- precision and rank
fp = RES / "theory_checks" / "precision_bound.csv"
if fp.exists():
    p = pd.read_csv(fp)
    err = p[["rel_pred", "rel_err_fp32", "rel_err_q", "rel_lower", "rel_upper"]]
    check("precision bound: 1460 unique layer-budget-precision cases",
          len(p) == 1460 and not p.duplicated(["net", "layer", "frac", "bits"]).any())
    check("precision bound: finite nonnegative errors", np.isfinite(err).all().all() and err.ge(0).all().all())
    check("precision bound: every measured error within its recorded bounds",
          (p.rel_err_q >= p.rel_lower - 1e-9).all() and (p.rel_err_q <= p.rel_upper + 1e-9).all())
    check("precision bound: crossover flags agree with errors",
          p.q_better.eq(p.rel_err_q.lt(p.rel_err_fp32)).all() and
          p.pred_q_better.eq(p.rel_pred.lt(p.rel_err_fp32)).all())
    out["precision_bound"] = dict(file=str(fp.relative_to(ROOT)), sha256_16=sha(fp), rows=len(p))


fc = RES / "theory_checks" / "precision_certificate.csv"
if fc.is_file():
    certificate = pd.read_csv(fc)
    keys = ["net", "layer", "frac", "bits"]
    valid = len(certificate) == len(p) and not certificate.duplicated(keys).any()
    if valid:
        original = p.set_index(keys).sort_index()
        checked = certificate.set_index(keys).sort_index()
        valid = checked.index.equals(original.index) and np.allclose(
            checked[["rel_err_q", "rel_err_fp32", "rel_lower"]], original[["rel_err_q", "rel_err_fp32", "rel_lower"]]
        )
    check("scale certificate: exact original case coverage", valid)
    bounds = certificate[["scale_upper", "post_rounding_upper"]]
    check("scale certificate: both upper bounds cover every measured error",
          np.isfinite(bounds).all().all() and bounds.ge(certificate.rel_err_q - 1e-9, axis="index").all().all())
    check("scale certificate: neither certificate falsely favors the quantized base",
          (~certificate.scale_certificate | certificate.rel_err_q.le(certificate.rel_err_fp32)).all() and
          (~certificate.post_rounding_certificate | certificate.rel_err_q.le(certificate.rel_err_fp32)).all())
    out["precision_certificate"] = dict(file=str(fc.relative_to(ROOT)), sha256_16=sha(fc), rows=len(certificate))

# ---------------------------------------------------------------- external checkpoint and task transfer
holdout_path = RES / "theory_checks" / "heldout_precision.csv"
if holdout_path.exists():
    frame = pd.read_csv(holdout_path)
    meta = json.loads(holdout_path.with_suffix(".json").read_text(encoding="utf-8"))
    check("external precision: full layer and cap grid",
          frame.layer.nunique() == meta["layers"] == 53 and len(frame) == 212
          and set(frame.budget_pct) == {5, 10, 20, 35}
          and not frame.duplicated(["layer", "budget_pct"]).any())
    check("external precision: tight computed byte caps and finite errors",
          frame.cap_bytes.eq(4 * frame.m * frame.n * frame.budget_pct // 100).all()
          and all(frame[f"bytes_{b}"].le(frame.cap_bytes).all() for b in (4, 8, 32))
          and frame.residual_bytes.dropna().le(frame.loc[frame.residual_bytes.notna(), "cap_bytes"]).all()
          and np.isfinite(frame.filter(regex=r"^sq_error_[0-9]+$")).all().all())
    hits = sum(int(frame[f"pred_sq_{b}"].lt(frame.pred_sq_32).eq(
                   frame[f"sq_error_{b}"].lt(frame.sq_error_32)).sum()) for b in (4, 8))
    check("external precision: crossover signs and selected policy agree with rows",
          hits == meta["sign_hits"] and meta["sign_total"] == 2 * len(frame)
          and np.allclose(frame.selected_sq_error, [row[f"sq_error_{row.selected_bits}"] for _, row in frame.iterrows()]))
    storage = meta["serialization"]
    at_cap = frame.loc[frame.budget_pct.eq(10)]
    check("external precision: measured checkpoint payload and container reconcile",
          storage["conv_payload_bytes"] == at_cap.bytes_4.sum()
          and storage["conv_cap_bytes"] == at_cap.cap_bytes.sum()
          and storage["file_bytes"] == sum(storage[k] for k in ("conv_payload_bytes", "fixed_tensor_bytes", "overhead_bytes"))
          and storage["all_round_trips_passed"])
    out["external_precision"] = {"rows": len(frame), "sha256_16": sha(holdout_path)}

compute_path = RES / "theory_checks" / "precision_compute.csv"
if compute_path.exists():
    compute = pd.read_csv(compute_path)
    check("exact precision: Gram agrees with dense and all timings are positive",
          len(compute) == 212 and not compute.duplicated(["layer", "budget_pct"]).any()
          and np.allclose(compute.exact_sq, compute.dense_sq, rtol=1e-9, atol=1e-9)
          and compute[["prediction_ms", "gram_ms", "dense_ms"]].gt(0).all().all())

transfer_dir = RES / "cifar100_transfer"
transfer_meta = transfer_dir / "metadata.json"
if transfer_meta.exists():
    setup = json.loads(transfer_meta.read_text(encoding="utf-8"))
    transfer = pd.read_csv(transfer_dir / "runs.csv")
    splits = json.loads((transfer_dir / "splits.json").read_text(encoding="utf-8"))
    group = transfer.groupby(["seed", "n_loc"])
    check("CIFAR-100 transfer: seed, size and ratio grid complete",
          setup["protocol"] == "1.19" and len(transfer) == 30 and len(group) == 6
          and set(group.groups) == set(itertools.product(range(3), (500, 2000)))
          and group.size().eq(5).all() and
          all(x.loc[x.policy.eq("uniform"), "target_ratio"].tolist() == setup["ratios"]
              and x.policy.eq("braca").sum() == 1 for _, x in group))
    check("CIFAR-100 transfer: nested adaptation subsets share only training and keep validation disjoint",
          all(len(splits[f"{seed}/{size}"]["train"]) == 100 * size
              and len(set(splits[f"{seed}/{size}"]["validation"])) == 500
              and not set(splits[f"{seed}/{size}"]["train"]) & set(splits[f"{seed}/{size}"]["validation"])
              for seed in range(3) for size in (5, 20))
          and all(set(splits[f"{seed}/5"]["train"]) <= set(splits[f"{seed}/20"]["train"])
                  and splits[f"{seed}/5"]["validation"] == splits["0/5"]["validation"]
                  and splits[f"{seed}/20"]["validation"] == splits["0/5"]["validation"] for seed in range(3)))
    shapes = {name: (dims[0], int(np.prod(dims[1:]))) for name, dims in setup["layer_shapes"].items()}
    def transfer_bytes(row):
        plan = json.loads(row.plan)
        assert plan.keys() == shapes.keys()
        used = adapters = 0
        for name, (rank, adapter_rank, dense) in plan.items():
            m, n = shapes[name]
            base = (m * n + 1) // 2 + 4 * m if dense else rank * ((m + n + 1) // 2 + 8)
            adapters += 4 * (m + n) * adapter_rank
            used += base
        cap = int(.10 * 4 * sum(m * n for m, n in shapes.values())) + row.fixed_bytes
        return (row.bytes, row.adapter_bytes, row.cap_bytes) == (used + adapters + row.fixed_bytes, adapters, cap)
    check("CIFAR-100 transfer: identical caps, exact plan bytes and valid split scores",
          group.cap_bytes.nunique().eq(1).all()
          and transfer.apply(transfer_bytes, axis=1).all()
          and transfer.bytes.le(transfer.cap_bytes).all()
          and transfer[["test_acc", "val_acc"]].apply(lambda x: x.between(0, 1)).all().all()
          and transfer.fit_seconds.gt(0).all())
    out["cifar100_transfer"] = dict(rows=len(transfer), sha256_16=sha(transfer_dir / "runs.csv"))

residual_meta = transfer_dir / "residual_metadata.json"
if residual_meta.exists():
    residual = pd.read_csv(transfer_dir / "residual_runs.csv")
    info = json.loads(residual_meta.read_text(encoding="utf-8"))
    pairs = residual.groupby(["seed", "n_loc"])
    check("CIFAR-100 residual: both initializations on all completed transfer cells",
          info["protocol"] == "1.20" and len(residual) == 12 and set(pairs.groups) == set(group.groups)
          and all(set(x.method) == {"zero_update", "residual_svd"} and len(x) == 2
                  and x.plan.nunique() == 1 for _, x in pairs))
    def residual_plan_bytes(row):
        plan = json.loads(row.plan)
        if plan.keys() != shapes.keys():
            return False
        charged = row.fixed_bytes
        for name, settings in plan.items():
            m, n = shapes[name]
            bits, rank = settings["bits"], settings["rank"]
            cap = 4 * m * n // 10
            candidates = [b for b in (4, 3, 2) if (m * n * b + 7) // 8 + 4 * m <= cap]
            base = (m * n * bits + 7) // 8 + 4 * m
            unit = 4 * (m + n)
            if (bits != candidates[0] or rank != min(m, n, (cap - base) // unit)
                    or settings["bytes"] != base + unit * rank or settings["bytes"] > cap):
                return False
            charged += settings["bytes"]
        return charged == row.bytes <= row.cap_bytes
    check("CIFAR-100 residual: exact per-layer caps and scored runs",
          residual.apply(residual_plan_bytes, axis=1).all()
          and residual[["test_acc", "val_acc"]].apply(lambda x: x.between(0, 1)).all().all()
          and residual.fit_seconds.gt(0).all())
    out["cifar100_residual"] = dict(rows=len(residual), sha256_16=sha(transfer_dir / "residual_runs.csv"))

native_path = RES / "theory_checks" / "packed_inference.json"
if native_path.exists():
    native = json.loads(native_path.read_text(encoding="utf-8"))
    check("packed inference: checkpoint, payload and CUDA launches match",
          native["protocol"] == "1.21"
          and native["bundle_sha256"] == meta["serialization"]["sha256"]
          and native["checkpoint_sha256"] == meta["checkpoint_sha256"]
          and native["compressed_layers"] == meta["layers"]
          and native["packed_cuda_launches"] == 2 * meta["layers"]
          and all("tinygemm" in kernel and "int4" in kernel for kernel in native["native_kernel_names"])
          and bool(native["native_kernel_names"]))
    native_cells = [
        native["results"][name][batch]
        for name in ("bf16_decoded_convolutions", "cuda_packed_int4") for batch in ("1", "8")
    ]
    check("packed inference: complete latency samples and valid allocator peaks",
          all(row["peak_allocated_bytes"] >= row["resident_allocated_bytes"] > 0
              and all(len(row[key]) == native["repeats"] == 30 and np.isfinite(row[key]).all()
                      and min(row[key]) > 0 for key in ("cuda_ms_samples", "wall_ms_samples"))
              for row in native_cells))
    check("packed inference: output agreement and round-off recorded",
          all(0 <= row["relative_logit_l2_vs_decoded"] < .05
              and 0 <= row["top1_agreement_count"] <= int(batch)
              for batch, row in native["results"]["cuda_packed_int4"].items()))
    out["packed_inference"] = dict(file=str(native_path.relative_to(ROOT)), sha256_16=sha(native_path))

for directory, pct, protocol, policies in (
    ("cifar100_timed_loftq", 15, "1.22", ("uniform", "braca", "loftq4", "loftq1")),
    ("cifar100_timed_original_cap", 10, "1.23", ("uniform", "braca")),
):
    meta_file = RES / directory / "metadata.json"
    if not meta_file.exists():
        continue
    settings = json.loads(meta_file.read_text(encoding="utf-8"))
    path = meta_file.with_name("runs.csv")
    runs = pd.read_csv(path)
    fields = ["seed", "n_loc", "policy"]
    check(f"{directory}: checkpoint and complete policy grid",
          settings["protocol"] == protocol and settings["checkpoint_sha256"].startswith("0676ba61")
          and set(runs[fields].itertuples(index=False, name=None)) == set(itertools.product(range(3), (500, 2000), policies))
          and not runs.duplicated(fields).any())
    cap = settings["fixed_bytes"] + sum(4 * m * n for m, n in settings["shapes"].values()) * pct // 100
    for row in runs.itertuples(index=False):
        attempts = json.loads(row.attempts)
        eligible = [a for a in attempts if a["elapsed"] <= row.deadline_s]
        valid = row.deadline_s == settings["deadline_seconds"] == 120 and row.cap_bytes == cap
        for trial in attempts:
            used = settings["fixed_bytes"]
            assert trial["plan"].keys() == settings["shapes"].keys()
            for name, (m, n) in settings["shapes"].items():
                k, r, dense = trial["plan"][name]
                base = (m * n + 1) // 2 + 4 * m if dense else k * ((m + n + 1) // 2 + 8)
                used += base + (m + n) * r * 4
            valid &= used == trial["bytes"] <= cap and 0 <= trial["val_acc"] <= 1
            if row.policy.startswith("loftq"):
                for name, (m, n) in settings["shapes"].items():
                    remaining = 4 * m * n * pct // 100 - ((m * n + 1) // 2 + 4 * m)
                    valid &= trial["plan"][name] == [0, min(m, n, remaining // (4 * (m + n))), True]
        if eligible:
            winner = max(eligible, key=lambda a: a["val_acc"])
            valid &= (bool(row.eligible) and 0 <= row.test_acc <= 1
                      and math.isclose(winner["elapsed"], row.completed_s)
                      and math.isclose(winner["val_acc"], row.val_acc)
                      and winner["plan"] == json.loads(row.plan))
        else:
            valid &= not row.eligible and pd.isna(row.test_acc)
        check(f"{directory}: seed {row.seed}, n {row.n_loc}, {row.policy} selection and bytes", valid)
    out[directory] = dict(file=str(path.relative_to(ROOT)), sha256_16=sha(path), rows=len(runs))

# Upgrade campaign output is committed one completed cell or layer at a time.
task = RES / "upgrade/task_shift"
if (task / "runs.csv").is_file():
    meta = json.loads((task/"design.json").read_text(encoding="utf-8"))
    runs = pd.read_csv(task/"runs.csv")
    keys = ["seed","size","cap","method"]
    methods = ("base_only","braca","validation","dense_lora")
    expected = set(itertools.product(meta["seeds"],meta["sizes"],meta["caps"],methods))
    got = set(runs[keys].itertuples(index=False,name=None))
    complete_cells = set(runs[keys[:3]].itertuples(index=False,name=None))
    check("2.1 task shift: only prespecified, complete cell groups",
          got <= expected and len(got)==len(runs) and len(got)==4*len(complete_cells),
          f"{len(complete_cells)} of {len(expected)//4} cells")
    valid=True
    for row in runs.itertuples(index=False):
        cap = meta["fixed_bytes"] + int(row.cap * 4 * meta["eligible_values"])
        valid &= row.cap_bytes==cap
        if row.status=="infeasible":
            valid &= row.method=="dense_lora" and row.minimum_bytes>cap and pd.isna(row.test_acc)
            continue
        plan=json.loads(row.plan)
        valid &= plan.keys()==meta["layers"].keys()
        count=meta["fixed_bytes"]
        count_adapter=0
        for name, (m,n) in meta["layers"].items():
            k,r,dense=plan[name]
            valid &= 0<=k<=min(m,n) and 0<=r<=min(m,n)
            count += (m*n+1)//2+4*m if dense else k*((m+n+1)//2+8)
            count_adapter += 4*(m+n)*r
        valid &= row.status=="ok" and count+count_adapter==row.bytes<=cap
        valid &= count_adapter==row.adapter_bytes and all(0<=v<=1 for v in (row.val_acc,row.test_acc,row.macro_f1))
        if row.method=="base_only":
            valid &= count_adapter==0
        if row.method=="validation":
            valid &= row.ratio in meta["validation_ratios"]
    check("2.1 task shift: byte accounting, infeasibility and metrics",valid)
    split_ok=True
    for seed in runs.seed.unique():
        sample=json.loads((task/f"split_{seed}.json").read_text(encoding="utf-8"))
        val=sample["validation"]
        small=sample["train"]["256"]
        large=sample["train"]["1024"]
        split_ok &= (len(set(val))==len(val)==512 and len(set(small))==len(small)==256
                     and len(set(large))==len(large)==1024 and set(small)<=set(large)
                     and set(val).isdisjoint(large))
    check("2.1 task shift: held-out validation and nested adaptation subsets",split_ok)
    out["upgrade_task_shift"]=dict(rows=len(runs),complete_cells=len(complete_cells),
                                   expected_cells=len(expected)//4,sha256_16=sha(task/"runs.csv"))

held = RES / "upgrade/heldout"
if (held / "runs.csv").is_file():
    runs=pd.read_csv(held/"runs.csv")
    fam=("vit_b","distilbert","decoder")
    expected={(family,layer,pct,b) for family in fam
              for layer in json.loads((held/f"{family}_complete.json").read_text(encoding="utf-8"))
              for pct in (5,8,10,12.5,20,35) for b in (3,4,8)}
    keys=["family","layer","pct","bits"]
    check("2.2 held-out crossover: complete registered grids",set(runs[keys].itertuples(index=False,name=None))==expected
          and len(runs)==len(expected),f"{len(runs)} cases")
    cap=(4*runs.m*runs.n*runs.pct/100).astype(int)
    ref=cap//(4*(runs.m+runs.n))
    unit=(runs.bits*(runs.m+runs.n)+7)//8+8
    check("2.2 held-out crossover: exact byte caps and rank ceilings",
          (runs.cap_bytes.eq(cap) & runs.k.eq(np.minimum(cap//unit,np.minimum(runs.m,runs.n)))
           & runs.k32.eq(np.minimum(ref,np.minimum(runs.m,runs.n)))).all())
    check("2.2 held-out crossover: reconstruction bounds, sign tolerance and certificate consistency",
          (runs.error.le(runs.scale_bound+5e-5) & runs.error.le(runs.observed_bound+5e-5)
           & runs.measured_win.eq(runs.error.lt(runs.fp32-1e-6))
           & runs.predicted_win.eq(runs.predicted.lt(runs.fp32-1e-6))
           & runs.scale_cert.eq(runs.scale_bound.le(runs.fp32))
           & runs.observed_cert.eq(runs.observed_bound.le(runs.fp32))).all())
    out["upgrade_heldout"]=dict(rows=len(runs),sha256_16=sha(held/"runs.csv"))

formats = RES / "upgrade/task_shift_formats/runs.csv"
if formats.is_file():
    runs = pd.read_csv(formats)
    design = json.loads((RES / "upgrade/task_shift/design.json").read_text(encoding="utf-8"))
    methods = ("nf4","loftq1","loftq4","pissa_nf4","fp16_factors","bf16_factors","lq_lora")
    keys = ["seed","size","cap","method"]
    expected = set(itertools.product(design["seeds"],design["sizes"],design["caps"],methods))
    actual = set(runs[keys].itertuples(index=False,name=None))
    cells=set(runs[keys[:3]].itertuples(index=False,name=None))
    check("2.3 topic format controls: preregistered cell groups",actual<=expected and len(actual)==len(runs)
          and len(actual)==len(cells)*len(methods),f"{len(cells)} of {len(expected)//len(methods)} cells")
    formats_ok=True
    for row in runs.itertuples(index=False):
        cap = design["fixed_bytes"] + int(row.cap*4*design["eligible_values"])
        formats_ok &= row.cap_bytes==cap
        if row.status=="unavailable":
            formats_ok &= row.method=="lq_lora" and pd.isna(row.test_acc)
            continue
        if row.status=="infeasible":
            formats_ok &= row.minimum_bytes>cap and pd.isna(row.test_acc)
            continue
        plan=json.loads(row.plan)
        used=design["fixed_bytes"]
        formats_ok &= plan.keys()==design["layers"].keys()
        for name,(m,n) in design["layers"].items():
            k,r,dense=plan[name]
            formats_ok &= 0<=k<=min(m,n) and 0<=r<=min(m,n)
            if row.method in ("fp16_factors","bf16_factors"):
                formats_ok &= not dense
                base=2*k*(m+n)
            elif row.method in ("nf4","pissa_nf4"):
                formats_ok &= dense and k==0
                base=(m*n+1)//2+4*((m*n+63)//64)+64
            else:
                formats_ok &= dense and k==0
                base=(m*n+1)//2+4*m
            used+=base+4*r*(m+n)
        formats_ok &= (row.status=="ok" and used==row.bytes<=cap
                       and all(0<=v<=1 for v in (row.test_acc,row.val_acc,row.macro_f1)))
    check("2.3 topic format controls: bytes, coverage markers and finite accuracy",formats_ok)
    out["upgrade_task_formats"]=dict(rows=len(runs),complete_cells=len(cells),sha256_16=sha(formats))

cifar_formats = RES / "upgrade/cifar100_formats/runs.csv"
if cifar_formats.is_file():
    data=pd.read_csv(cifar_formats)
    shapes=json.loads((RES/"cifar100_timed_loftq/metadata.json").read_text(encoding="utf-8"))
    keys=["seed","size","pct","method"]
    methods=("nf4","loftq1","loftq4","pissa_nf4","fp16_factors","bf16_factors","lq_lora")
    complete=set(data[keys[:3]].itertuples(index=False,name=None))
    expected=set(itertools.product(range(3),(500,2000),(10,15),methods))
    check("2.3 CIFAR-100: registered cell groups",
          set(data[keys].itertuples(index=False,name=None))<=expected
          and len(data)==len(complete)*len(methods) and not data.duplicated(keys).any(),f"{len(complete)} of 12 cells")
    valid=True
    for row in data.itertuples(index=False):
        cap=shapes["fixed_bytes"]+4*sum(m*n for m,n in shapes["shapes"].values())*row.pct//100
        valid &= row.cap==cap and row.source==("11ad3fa6" if row.pct==10 else "0676ba61")
        if row.status=="unavailable":
            valid &= row.method=="lq_lora" and pd.isna(row.test_acc)
            continue
        if row.status=="infeasible":
            valid &= row.minimum_bytes>cap and pd.isna(row.test_acc)
            continue
        if row.status=="deadline":
            valid &= row.pct==15 and row.seconds>120 and pd.isna(row.test_acc)
            continue
        plan=json.loads(row.plan)
        valid &= plan.keys()==shapes["shapes"].keys()
        total=shapes["fixed_bytes"]
        for name,(m,n) in shapes["shapes"].items():
            k,r,dense=plan[name]
            valid &= 0<=k<=min(m,n) and 0<=r<=min(m,n)
            if row.method in ("fp16_factors","bf16_factors"):
                valid &= not dense
                size=2*k*(m+n)
            elif row.method in ("nf4","pissa_nf4"):
                valid &= dense and k==0
                size=(m*n+1)//2+4*((m*n+63)//64)+64
            else:
                valid &= dense and k==0
                size=(m*n+1)//2+4*m
            total+=size+4*r*(m+n)
        valid &= (row.status=="ok" and total==row.bytes<=cap and 0<=row.test_acc<=1 and 0<=row.val_acc<=1)
    check("2.3 CIFAR-100: modeled bytes, deadline markers and finite accuracy",valid)
    out["upgrade_cifar_formats"]=dict(rows=len(data),complete_cells=len(complete),sha256_16=sha(cifar_formats))

sources = RES / "upgrade/source_robustness"
for checkpoint in sorted(sources.glob("source_*.json")):
    d=json.loads(checkpoint.read_text(encoding="utf-8"))
    hist=d["history"]
    check(f"2.4 independent source {d['seed']}: complete training history and digest",
          d["seed"] in (6101,6102,6103) and [x["epoch"] for x in hist]==list(range(1,31))
          and math.isclose(d["best_val_acc"],max(x["val_acc"] for x in hist)) and len(d["sha256"])==64)
if (sources/"runs.csv").is_file():
    data=pd.read_csv(sources/"runs.csv")
    keys=["source_seed","seed","corruption","budget_frac","method"]
    expected=set(itertools.product((6101,6102,6103),range(3),CORR, (.05,.10,.20),
                                   ("braca_quant","validation_ratio_q4","magnitude_q4_lora_r4")))
    complete=set(data[keys[:4]].itertuples(index=False,name=None))
    check("2.4 independent sources: registered matched cell groups",
          set(data[keys].itertuples(index=False,name=None))<=expected
          and len(data)==len(complete)*3 and not data.duplicated(keys).any(),f"{len(complete)} of 135 cells")
    shape=json.loads((RES/"cifar/qbraca/conv_shapes.json").read_text(encoding="utf-8"))
    bytes_ok=all(_recomputed_bytes(row,shape["layers"],shape["fixed_values"])==row["bytes"]
                 <=row["budget_bytes"] and 0<=row["test_acc"]<=1 for row in data.to_dict("records"))
    check("2.4 independent sources: modeled exact bytes and finite scores",bytes_ok)
    out["upgrade_source_replication"]=dict(rows=len(data),complete_cells=len(complete),sha256_16=sha(sources/"runs.csv"))
for path in sorted(sources.glob("exact_*.json")):
    rows=json.loads(path.read_text(encoding="utf-8"))
    check(f"2.4 exact objective validation {path.stem}",len(rows)==3 and all(
          r["greedy_bytes"]<=r["cap"] and (r["status"]=="capped"
          or (r["exact"]+1e-9>=r["greedy"] and r["exact_bytes"]<=r["cap"])) for r in rows))

cpu = RES / "upgrade/cpu_packed/measurements.json"
if cpu.is_file():
    d=json.loads(cpu.read_text(encoding="utf-8"))
    packed=d["variants"].get("native_int4",{})
    if "native_calls" in packed:
        check("2.5 CPU int4: native calls, one thread, complete samples and logits parity",
              d["threads"]==1 and packed["native_calls"]>0 and
              all(len(batch["samples_ms"])==30 and batch["median_ms"]>0
                  for v in d["variants"].values() for batch in v["measurements"].values()) and
              all(packed["measurements"][key]["relative_logit_l2"]<.05 for key in ("1","8")))
        out["upgrade_cpu_int4"]=dict(sha256_16=sha(cpu))

if "--read-only" not in sys.argv:
    (RES / "tables").mkdir(exist_ok=True)
    (RES / "tables" / "run_verification.json").write_text(json.dumps(dict(all_passed=ok, **out), indent=1, default=str))
print("ALL PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
