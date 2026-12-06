"""Protocol 1.9 selection rule: the bit width (8 or 4) with the larger mean seed-0 test accuracy over the 5 corruptions
and the 8, 10, 12.5, 20% budgets. Prints the chosen bit width only; writes choice.json."""
import json
import pathlib

import pandas as pd

OUT = pathlib.Path(__file__).resolve().parent
d = pd.read_csv(OUT / "runs_diag_seed0.csv")
means = {}
for q in (8, 4):
    x = d[d.method == f"braca_q{q}"]
    assert len(x) == 20 and x.corruption.nunique() == 5 and x.budget_frac.round(3).nunique() == 4, (q, len(x))
    means[q] = float(x.test_acc.mean())
best = max(means, key=means.get)
(OUT / "choice.json").write_text(json.dumps(dict(mean_test_acc=means, chosen_bits=best,
                                                 rule="larger mean over 5 corruptions x 4 budgets, seed 0"), indent=1))
print(best)
