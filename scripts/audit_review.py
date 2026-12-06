"""Audit the sensing conditions, split selection and tuning records of the manuscript."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"


def sensing(suite):
    directory = RESULTS / "synthetic" / suite
    runs = pd.read_csv(directory / "runs.csv")
    settings = pd.read_csv(directory / "configs.csv").rename(columns={"id": "cfg_id"})
    joined = runs.merge(settings[["cfg_id", "m", "n", "operator", "N_multiple", "rstar"]],
                        on="cfg_id", how="left", validate="many_to_one")
    assert not joined[["m", "n", "N_multiple", "rstar"]].isna().any().any()
    joined["measurements"] = joined.N_multiple * joined.rstar * (joined.m + joined.n)
    min_dimension = joined[["m", "n"]].min(axis=1)
    max_dimension = joined[["m", "n"]].max(axis=1)
    joined["required_dimension"] = np.minimum(2 * joined.r, min_dimension) * max_dimension
    joined["dimension_impossible"] = joined.measurements < joined.required_dimension
    joined["missing_entry_impossible"] = (joined.operator.eq("entry") & joined.r.gt(0) &
                                          joined.measurements.lt(joined.m * joined.n))
    ruled_out = joined.dimension_impossible | joined.missing_entry_impossible
    joined["uniform_bound_ruled_out"] = ruled_out
    joined.to_csv(RESULTS / "tables" / f"sensing_{suite}_eligibility.csv", index=False)
    return {"solves": len(joined), "objective_passed": int(joined.premise_holds.sum()),
            "dimension_impossible": int(joined.dimension_impossible.sum()),
            "ruled_out": int(ruled_out.sum()), "eligible_uncertified": int((~ruled_out).sum())}


def sure():
    raw = pd.read_csv(RESULTS / "denoising" / "selections.csv")
    index = ["spectrum", "gamma", "eta", "seed", "K"]
    oracle = raw[raw.method.eq("oracle_best")][index + ["r"]].rename(columns={"r": "oracle_rank"})
    raw = raw.merge(oracle, on=index, validate="many_to_one")
    cohorts = {"all": raw, "interior": raw[raw.oracle_rank.gt(0) & raw.oracle_rank.lt(raw.K)]}
    return {
        cohort: {method: {"cases": len(cases), "rank_agreement": float(cases.r.eq(cases.oracle_rank).mean()),
                          "mean_regret": float(cases.regret.mean()), "median_regret": float(cases.regret.median()),
                          "p95_regret": float(cases.regret.quantile(.95)), "worst_regret": float(cases.regret.max())}
                 for method, cases in data.groupby("method")}
        for cohort, data in cohorts.items()
    }


def tuning():
    path = RESULTS / "cifar"
    matched = pd.read_csv(path / "qbase" / "runs_sev5_n1000.csv")
    braca = pd.read_csv(path / "qbraca" / "runs_sev5_n1000.csv")
    meta = json.loads((path / "qbase" / "meta_sev5_n1000.json").read_text(encoding="utf-8"))
    joined = matched[matched.method.eq("validation_ratio_q4") & matched.budget_frac.eq(.10)].merge(
        braca[braca.budget_frac.eq(.10)], on=["corruption", "seed", "budget_frac", "budget_bytes"],
        validate="one_to_one", suffixes=("_val", "_braca"))
    assert len(joined) == 15
    return {"ratios": len(meta["ratios"]), "learning_rates": len(meta["lr_adapt"]),
            "validation_fit_calls_per_cell": len(meta["ratios"]) * len(meta["lr_adapt"]),
            "braca_pilot_fits_per_cell": 2, "braca_final_fit_calls_per_cell": len(meta["lr_adapt"]),
            "validation_selected_fit_median_minutes": float(joined.train_seconds_val.median() / 60),
            "validation_grid_timing_recorded": "selection_seconds" in matched.columns,
            "braca_plan_median_minutes": float(joined.selection_seconds.median() / 60)}


def main():
    audit = {"sensing": {suite: sensing(suite) for suite in ("phase", "ofat")}, "sure": sure(), "tuning": tuning()}
    path = RESULTS / "tables" / "review_audit.json"
    path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit["sensing"], indent=2))
    print(json.dumps(audit["tuning"], indent=2))


if __name__ == "__main__":
    main()
