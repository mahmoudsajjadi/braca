"""Exact and greedy base-only allocation on accessible frozen checkpoints."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from braca import qbraca
from braca.allocation import LayerSpec
from braca.exact_allocation import exact_frontier, FrontierLimitExceeded
from heldout_families import FAMILIES, weights
from precision_bound import conv_names, get, sources
from task_shift import atomic_json

OUT=Path(__file__).resolve().parents[1]/"results/upgrade/source_robustness"


def source_matrices(model):
    for name in conv_names(model):
        yield name,get(model,name).weight.detach().flatten(1)


def gains(matrices, device):
    spec=[]
    for name,w in matrices:
        if not torch.any(w):
            continue
        values=torch.linalg.svdvals(w.float().to(device)).double().square().cpu().numpy()
        gains=values/values.sum()
        spec.append(dict(name=name,m=w.shape[0],n=w.shape[1],min_base_rank=1,base_gains=gains.tolist()))
    return spec


def report(raw):
    spec=[LayerSpec(**dict(row,base_gains=np.asarray(row["base_gains"]))) for row in raw]
    data=[]
    for share in (.05,.10,.20):
        cap=int(share*4*sum(l.m*l.n for l in spec))
        greedy_plan,used=qbraca.greedy_allocate_quant(spec,cap,4)
        greedy=sum(float((l.base_gains if greedy_plan[l.name][2] else l.base_gains[:greedy_plan[l.name][0]]).sum())
                   for l in spec)
        start=time.perf_counter()
        row=dict(frac=share,cap=cap,greedy=greedy,greedy_bytes=used)
        try:
            best=exact_frontier(spec,cap,4,include_adapters=False)
        except FrontierLimitExceeded as error:
            row.update(status="capped",reason=str(error))
        else:
            value=best.at(cap)
            assert value+1e-9>=greedy
            row.update(status="ok",exact=value,exact_bytes=int(best.costs[-1]),gap=value-greedy)
        data.append(dict(row,seconds=time.perf_counter()-start))
    return data


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    models=sources()
    for family in (*tuple(models),*FAMILIES):
        data_path=OUT/f"spectra_{family}.json"
        target=OUT/f"exact_base_{family}.json"
        if target.exists():
            continue
        if data_path.exists():
            raw=json.loads(data_path.read_text())
        else:
            matrices=source_matrices(models[family]) if family in models else weights(family)
            raw=gains(matrices,args.device)
            atomic_json(data_path,raw)
        atomic_json(target,report(raw))
        print(family,target,flush=True)


if __name__=="__main__":
    main()
