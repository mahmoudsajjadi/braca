"""Independent CIFAR sources and allocation frontier comparisons, amendment 2.4."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from braca import qbraca
from braca.allocation import LayerSpec
from braca.exact_allocation import exact_frontier, FrontierLimitExceeded
from cifar_adapt import B, DEV, LR_ADAPT, dense_conv_values, fixed_values, select_lr
from cifar_adapt_v13 import wrel_specs
from cifar_common import CACHE, CORRUPTIONS, load_cifar10c, resnet18_cifar
from cifar_qbaselines import base_specs, run_budget
from cifar_qbraca import q_build, q_storage
from cifar_source import main as train_source
from task_shift import atomic_json, sha

OUT=Path(__file__).resolve().parents[1]/"results/upgrade/source_robustness"
SOURCE_SEEDS=(6101,6102,6103)
CAPS=(.05,.1,.2)


def save_rows():
    rows=[r for file in sorted(OUT.glob("cell_*.json")) for r in json.loads(file.read_text(encoding="utf-8"))]
    temp=OUT/"runs.part"
    pd.DataFrame(rows).to_csv(temp,index=False)
    temp.replace(OUT/"runs.csv")


def gains_record(specs):
    return [dict(name=l.name,m=l.m,n=l.n,base_gains=l.base_gains.tolist(),
                 adapter_gains=l.adapter_gains.tolist(),min_base_rank=l.min_base_rank) for l in specs]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=("source","adapt","exact"),required=True)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.stage=="source":
        for seed in SOURCE_SEEDS:
            train_source(seed=seed)
        return
    if args.stage=="exact":
        exact()
        return
    for source_seed in SOURCE_SEEDS:
        source_file=CACHE/"checkpoints"/f"resnet18_cifar10_seed{source_seed}.pt"
        meta=json.loads((OUT/f"source_{source_seed}.json").read_text())
        assert meta["seed"]==source_seed and len(meta["history"])==30 and meta["sha256"]==sha(source_file)
        source=resnet18_cifar()
        source.load_state_dict(torch.load(source_file,map_location="cpu",weights_only=True))
        source.eval()
        for seed in range(3):
            for corruption in CORRUPTIONS:
                paths=[(f,OUT/f"cell_{source_seed}_{seed}_{corruption}_{round(100*f)}.json") for f in CAPS]
                if all(path.exists() for _,path in paths):
                    continue
                x,y=load_cifar10c(corruption,5,DEV)
                pool=torch.randperm(5000,generator=torch.Generator().manual_seed(seed))[:1000].to(DEV)
                data=dict(xtr=x[pool],ytr=y[pool],xva=x[5000:6000],yva=y[5000:6000],
                          xte=x[6000:10000],yte=y[6000:10000])
                del x,y
                specs, seconds=wrel_specs(source,data,20,seed)
                other=base_specs(source,data)
                atomic_json(OUT/f"gains_{source_seed}_{seed}_{corruption}.json",gains_record(specs))
                for f,path in paths:
                    if path.exists():
                        continue
                    cap=int(f*dense_conv_values(source)*B)
                    fixed=fixed_values(source)*B
                    plan,used=qbraca.greedy_allocate_quant(specs,cap,4)
                    assert used+fixed==q_storage(source,plan,4)<=cap+fixed
                    result=select_lr(lambda:q_build(source,plan,4),data,LR_ADAPT,20)
                    rows=run_budget(source,data,other,f,4,20)
                    rows.append(dict(result, method="braca_quant",budget_frac=f,budget_bytes=cap+fixed,
                                     bytes=used+fixed,bits=4,plan=json.dumps(plan),selection_seconds=seconds))
                    atomic_json(path,[dict(r,source_seed=source_seed,seed=seed,corruption=corruption) for r in rows])
                    save_rows()
                    print(path.stem,[(r["method"],r["test_acc"]) for r in rows],flush=True)
                del data
                torch.cuda.empty_cache()


def exact():
    for file in sorted(OUT.glob("gains_[0-9]*.json")):
        destination=file.with_name(file.name.replace("gains_","exact_"))
        if destination.exists():
            continue
        raw=json.loads(file.read_text(encoding="utf-8"))
        layers=[LayerSpec(**dict(x,base_gains=np.array(x["base_gains"]),
                                  adapter_gains=np.array(x["adapter_gains"]))) for x in raw]
        results=[]
        for frac in CAPS:
            cap=int(frac*4*sum(l.m*l.n for l in layers))
            plan,used=qbraca.greedy_allocate_quant(layers,cap,4)
            greedy=sum(float((l.base_gains if plan[l.name][2] else l.base_gains[:plan[l.name][0]]).sum()
                             + l.adapter_gains[:plan[l.name][1]].sum()) for l in layers)
            start=time.perf_counter()
            row=dict(frac=frac,cap=cap,greedy=greedy,greedy_bytes=used)
            try:
                frontier=exact_frontier(layers,cap,4)
            except FrontierLimitExceeded as error:
                row.update(status="capped",reason=str(error))
            else:
                best=frontier.at(cap)
                assert best+1e-9>=greedy
                row.update(status="ok",exact=best,gap=max(0.,best-greedy),exact_bytes=int(frontier.costs[-1]))
            results.append(dict(row,seconds=time.perf_counter()-start))
        atomic_json(destination,results)
        print(destination.name,flush=True)


if __name__=="__main__":
    main()
