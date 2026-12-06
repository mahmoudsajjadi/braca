"""Protocol amendment 1.13: ViT-Tiny (experiments/vit_common.py) adapted to CIFAR-10-C under the byte-budget protocol.

Cells, data indices, seeds, epochs, learning-rate grids, validation-only selection and the byte-cap formula are those
of the ResNet-18 study (cap = int(frac * dense values of the compressible layers * 4) + fixed values * 4). The
compressible layers are the Q/K/V, attention-output and both MLP linear maps of all 12 blocks; patch embedding, class
token, positions, LayerNorms and the head are fixed storage (LayerNorms and head train, as BatchNorm and fc do in the
ResNet study). There is no BatchNorm, so no recalibration takes place.

--group main   (budgets 5, 8, 10, 20%): braca_wrel (fp32 base), braca_quant (4-bit base, amendment 1.9 code path),
               quant_then_lora_r4 (dense base at the largest of 8/4/3/2 bits that fits, else recorded infeasible),
               magnitude_then_lora_r4 and validation_ratio (fp32 bases, protocol 1.2 code paths);
               references per cell: zero_shot_dense, full_ft_dense.
--group qbase  validation_ratio_q4 and magnitude_q4_lora_r4 (amendment 1.12 code path, experiments/cifar_qbaselines.py).
Results: results/vit/<group>/runs_sev5_n1000.csv, meta_sev5_n1000.json.
Usage: python experiments/vit_adapt.py --group main; python experiments/vit_adapt.py --group qbase
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
from braca import allocation, memory, qbraca  # noqa: E402
import cifar_adapt_v13  # noqa: E402
import cifar_qbaselines  # noqa: E402
from cifar_adapt import (B, DEV, LR_ADAPT, LR_FULL, RATIOS, accuracy, build, conv_names, dense_conv_values,  # noqa: E402
                         fixed_values, get, plan_of, select_lr, storage_bytes, summarize_plan)
from cifar_common import CACHE, CORRUPTIONS, load_cifar10c  # noqa: E402
from cifar_qbraca import q_build, q_storage  # noqa: E402
from vit_common import ViTTiny  # noqa: E402
from vit_source import CKPT  # noqa: E402

FRACS = [0.05, 0.08, 0.10, 0.20]
QBITS = 4


def load_source():
    m = ViTTiny()
    m.load_state_dict(torch.load(CACHE / "checkpoints" / CKPT, map_location="cpu", weights_only=True))
    return m.eval()


def main_budget(source, d, wspecs, bspecs, frac, epochs, sel_s):
    out = []
    budget = int(frac * dense_conv_values(source) * B) + fixed_values(source) * B
    alloc = budget - fixed_values(source) * B
    names = conv_names(source)

    def rec(method, res, nbytes, plan, extra=None):
        assert nbytes <= budget, (method, nbytes, budget)
        out.append(dict(method=method, budget_frac=frac, budget_bytes=budget, bytes=int(nbytes), **res,
                        **summarize_plan(plan), **(extra or {})))

    pb = plan_of(allocation.greedy_allocate(wspecs, alloc))
    rec("braca_wrel", select_lr(lambda: build(source, pb), d, LR_ADAPT, epochs), storage_bytes(source, pb), pb,
        {"selection_seconds": sel_s})
    pq, used = qbraca.greedy_allocate_quant(wspecs, alloc, QBITS)
    assert q_storage(source, pq, QBITS) == used + fixed_values(source) * B
    rec("braca_quant", select_lr(lambda: q_build(source, pq, QBITS), d, LR_ADAPT, epochs), q_storage(source, pq, QBITS), pq,
        {"bits": QBITS, "selection_seconds": sel_s})
    lora4 = {n: (0, 4, True) for n in names}
    for bits in (8, 4, 3, 2):
        if storage_bytes(source, lora4, "quant", bits=bits) <= budget:
            rec("quant_then_lora_r4", select_lr(lambda: build(source, lora4, "quant", bits=bits), d, LR_ADAPT, epochs),
                storage_bytes(source, lora4, "quant", bits=bits), lora4, {"bits": bits})
            break
    pseq = plan_of(allocation.sequential_allocation(bspecs, alloc, adapter_rank=4))
    nnz = {sp.name: memory.max_nnz_for_bytes(sp.m, sp.n, (sp.m * sp.n if pseq[sp.name][2] else (sp.m + sp.n) * pseq[sp.name][0]) * B)
           for sp in bspecs}
    rec("magnitude_then_lora_r4", select_lr(lambda: build(source, pseq, "sparse", nnz), d, LR_ADAPT, epochs),
        storage_bytes(source, pseq, "sparse", nnz), pseq)
    vbest = None
    for rho in RATIOS:
        pu = plan_of(allocation.uniform_allocation(bspecs, alloc, rho))
        res = select_lr(lambda: build(source, pu), d, LR_ADAPT, epochs)
        if vbest is None or res["val_acc"] > vbest[0]["val_acc"]:
            vbest = (res, pu, rho)
    rec("validation_ratio", vbest[0], storage_bytes(source, vbest[1]), vbest[1], {"selected_ratio": vbest[2]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="main", choices=["main", "qbase"])
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--fracs", default=",".join(map(str, FRACS)))
    ap.add_argument("--corruptions", default="all")
    ap.add_argument("--protocol", default="1.13")
    a = ap.parse_args()
    fracs = [float(x) for x in a.fracs.split(",")]
    corrs = CORRUPTIONS if a.corruptions == "all" else a.corruptions.split(",")
    epochs, n_loc = 20, 1000
    source = load_source()
    out = ROOT / "results" / "vit" / a.group
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / "layer_shapes.json").write_text(json.dumps(dict(
        fixed_values=fixed_values(source), dense_values=dense_conv_values(source),
        layers={n: [get(source, n).weight.shape[0], get(source, n).weight[0].numel()] for n in conv_names(source)}), indent=1))
    fname = out / f"runs_sev5_n{n_loc}.csv"
    rows = pd.read_csv(fname).to_dict("records") if fname.exists() else []
    last = "validation_ratio" if a.group == "main" else f"magnitude_q{QBITS}_lora_r4"
    done = {(r["corruption"], int(r["seed"]), round(float(r["budget_frac"]), 3)) for r in rows if r["method"] == last}
    refs_done = {(r["corruption"], int(r["seed"])) for r in rows if r["method"] == "full_ft_dense"}
    caps = {f: int(f * dense_conv_values(source) * B) + fixed_values(source) * B for f in fracs}
    lo, hi = map(int, a.seeds.split("-"))
    t0 = time.time()
    for s in range(lo, hi + 1):
        for c in corrs:
            todo = [f for f in fracs if (c, s, round(f, 3)) not in done]
            if not todo:
                continue
            torch.manual_seed(s)
            x, y = load_cifar10c(c, 5, DEV)
            g = torch.Generator().manual_seed(s)
            pool = torch.randperm(5000, generator=g)[:n_loc].to(DEV)
            d = dict(xtr=x[pool], ytr=y[pool], xva=x[5000:6000], yva=y[5000:6000], xte=x[6000:10000], yte=y[6000:10000])
            del x, y
            keys = dict(corruption=c, severity=5, n_loc=n_loc, seed=s)

            def push(r):
                rows.append(dict(keys, **r))
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items() if k not in ("plan", "nnz")}, flush=True)

            if a.group == "main" and (c, s) not in refs_done:
                src = copy.deepcopy(source).to(DEV)
                dense_bytes = (dense_conv_values(source) + fixed_values(source)) * B
                push(dict(method="zero_shot_dense", budget_frac=np.nan, bytes=dense_bytes,
                          val_acc=accuracy(src, d["xva"], d["yva"]), test_acc=accuracy(src, d["xte"], d["yte"])))

                def make_full():
                    m = copy.deepcopy(source).to(DEV)
                    for p in m.parameters():
                        p.requires_grad_(True)
                    return m

                push(dict(method="full_ft_dense", budget_frac=np.nan, bytes=dense_bytes, **select_lr(make_full, d, LR_FULL, epochs)))
            bspecs = cifar_qbaselines.base_specs(source, d)
            if a.group == "main":
                torch.manual_seed(s)
                wspecs, sel_s = cifar_adapt_v13.wrel_specs(source, d, epochs, s)
            for frac in todo:
                new = (main_budget(source, d, wspecs, bspecs, frac, epochs, sel_s) if a.group == "main"
                       else cifar_qbaselines.run_budget(source, d, bspecs, frac, QBITS, epochs))
                for r in new:
                    push(r)
                pd.DataFrame(rows).to_csv(fname, index=False)
            del d
            torch.cuda.empty_cache()
    meta = dict(wall_seconds_this_invocation=time.time() - t0, epochs=epochs, torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0), fracs=fracs, n_loc=n_loc, ratios=RATIOS, lr_adapt=LR_ADAPT,
                lr_full=LR_FULL, qbits=QBITS, group=a.group, budget_bytes_by_frac={str(f): v for f, v in caps.items()},
                protocol_version=a.protocol)
    (out / f"meta_sev5_n{n_loc}.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
