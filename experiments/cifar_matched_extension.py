"""Additional precision matched CIFAR comparisons in two fixed cohorts.

Run only after the primary ViT and Speech jobs have completed; no results are
written to the original CIFAR baseline directories.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import pathlib
import time

import pandas as pd
import torch

from cifar_adapt import B, DEV, LR_ADAPT, RATIOS, dense_conv_values, fixed_values
from cifar_common import CACHE, CORRUPTIONS, load_cifar10c, resnet18_cifar
from cifar_qbaselines import base_specs, run_budget

ROOT = pathlib.Path(__file__).resolve().parents[1] / "results" / "cifar"
COHORTS = {
    "scarce": ("qbase_n250", 250, (0.08, 0.10), "1.15"),
    "higher": ("qbase_higher", 1000, (0.125, 0.20), "1.16"),
}
SEEDS = (0, 1, 2)
METHODS = ("validation_ratio_q4", "magnitude_q4_lora_r4")
EPOCHS = 20
BITS = 4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True, choices=COHORTS)
    args = parser.parse_args()
    tag, nloc, fracs, protocol = COHORTS[args.cohort]
    source = resnet18_cifar()
    checkpoint = CACHE / "checkpoints" / "resnet18_cifar10_seed0.pt"
    source.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    source.eval()
    out = ROOT / tag
    out.mkdir(parents=True, exist_ok=True)
    filename = out / f"runs_sev5_n{nloc}.csv"
    meta = out / f"meta_sev5_n{nloc}.json"
    rows = pd.read_csv(filename).to_dict("records") if filename.exists() else []
    completed = {(r["corruption"], int(r["seed"])) for r in rows}
    expected = Counter((fraction, method) for fraction in fracs for method in METHODS)
    for cell in completed:
        got = Counter((r["budget_frac"], r["method"]) for r in rows if (r["corruption"], r["seed"]) == cell)
        assert got == expected and cell[0] in CORRUPTIONS and cell[1] in SEEDS, cell
    t0 = time.monotonic()
    for seed in SEEDS:
        for corruption in CORRUPTIONS:
            if (corruption, seed) in completed:
                continue
            x, y = load_cifar10c(corruption, 5, DEV)
            generator = torch.Generator().manual_seed(seed)
            pool = torch.randperm(5000, generator=generator)[:nloc].to(DEV)
            data = dict(xtr=x[pool], ytr=y[pool], xva=x[5000:6000], yva=y[5000:6000],
                        xte=x[6000:10000], yte=y[6000:10000])
            del x, y
            torch.manual_seed(seed)
            specs = base_specs(source, data)
            for fraction in fracs:
                for row in run_budget(source, data, specs, fraction, BITS, EPOCHS):
                    rows.append(dict(corruption=corruption, severity=5, n_loc=nloc, seed=seed, **row))
                    print(corruption, seed, {k:v for k,v in row.items() if k not in ("plan","nnz")}, flush=True)
            temporary = filename.with_suffix(".csv.tmp")
            pd.DataFrame(rows).to_csv(temporary, index=False)
            temporary.replace(filename)
            print(f"Saved {corruption}, seed {seed} ({len(rows)} rows)", flush=True)
            del data
            torch.cuda.empty_cache()
    if not meta.is_file():
        caps = {f: int(f * dense_conv_values(source) * B) + fixed_values(source) * B for f in fracs}
        data = dict(protocol_version=protocol, cohort=args.cohort, seeds=SEEDS, fracs=fracs, n_loc=nloc,
                    bits=BITS, epochs=EPOCHS, lr_adapt=LR_ADAPT, ratios=RATIOS, budget_bytes_by_frac=caps,
                    device=torch.cuda.get_device_name(0), torch=torch.__version__,
                    wall_seconds_this_invocation=time.monotonic() - t0, checkpoint=checkpoint.name)
        temp = meta.with_suffix(".json.tmp")
        temp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        temp.replace(meta)


if __name__ == "__main__":
    main()
