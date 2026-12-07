"""Integrity checks for the amendment 2.x and pilot result trees (complements verify_runs.py).

For every runs.csv under results/upgrade/ and results/pilots/: stored bytes within the cap for each measured row,
finite accuracies in [0, 1], no duplicate (cell, method) rows, and per-cell JSON files matching runs.csv.
Writes results/tables/upgrade_verification.json; exits 1 if any check fails.
Usage: python scripts/verify_upgrade_runs.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
TREES = [ROOT / "results/upgrade", ROOT / "results/pilots"]
KEYS = ["model", "dataset", "domain", "corruption", "seed", "size", "cap", "budget_frac", "method", "source_seed",
        "policy", "n_loc"]


def check(csv):
    out = dict(rows=0, measured=0, failures=[])
    try:
        runs = pd.read_csv(csv)
    except Exception as error:
        out["failures"].append(f"unreadable: {error}")
        return out
    out["rows"] = len(runs)
    measured = runs[runs.status.fillna("ok") == "ok"] if "status" in runs else runs
    acc_col = next((c for c in ("test_acc", "accuracy") if c in measured), None)
    if acc_col:
        measured = measured[measured[acc_col].notna()]
        out["measured"] = len(measured)
        bad = measured[~measured[acc_col].between(0, 1)]
        if len(bad):
            out["failures"].append(f"{len(bad)} accuracies outside [0, 1]")
    if {"bytes", "cap_bytes"} <= set(measured.columns):
        over = measured[measured.bytes > measured.cap_bytes]
        if len(over):
            out["failures"].append(f"{len(over)} rows above the byte cap")
    elif {"bytes", "budget_bytes"} <= set(measured.columns):
        over = measured[measured.bytes > measured.budget_bytes]
        if len(over):
            out["failures"].append(f"{len(over)} rows above the byte cap")
    keys = [k for k in KEYS if k in runs.columns]
    if keys and "method" in keys:
        dup = runs.duplicated(keys).sum()
        if dup:
            out["failures"].append(f"{dup} duplicate rows on {keys}")
    cells = list(csv.parent.glob("cell_*.json"))
    if cells:
        n = sum(len(json.loads(c.read_text(encoding="utf-8"))) for c in cells)
        if n != len(runs):
            out["failures"].append(f"cell files hold {n} rows, runs.csv {len(runs)}")
    return out


def main():
    report, ok = {}, True
    for tree in TREES:
        for csv in sorted(tree.rglob("runs.csv")):
            r = check(csv)
            report[str(csv.relative_to(ROOT))] = r
            ok &= not r["failures"]
            status = "PASS" if not r["failures"] else "FAIL " + "; ".join(r["failures"])
            print(f"{status:6s} {csv.relative_to(ROOT)} ({r['measured']} measured of {r['rows']} rows)")
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/tables/upgrade_verification.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("ALL PASSED" if ok else "FAILURES FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
