"""Compare the topic-shift pilot objective with exact allocation, amendment 2.4."""
import json
import time

import numpy as np
import torch

from braca import qbraca
from braca.allocation import LayerSpec
from braca.exact_allocation import exact_frontier, FrontierLimitExceeded, zero_adapter_certificate
from source_robustness import gains_record
from task_shift import CACHE, OUT as STUDY, atomic_json, eligible, encode, pilot, project_inputs, split

OUT=STUDY.with_name("source_robustness")


def main():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    design=json.loads((STUDY/"design.json").read_text(encoding="utf-8"))
    local=CACHE/"upgrade/distilbert"
    tokenizer=AutoTokenizer.from_pretrained(local,local_files_only=True)
    source=AutoModelForSequenceClassification.from_pretrained(
        local,local_files_only=True,num_labels=4,ignore_mismatched_sizes=True).cuda().requires_grad_(False)
    frames,_=project_inputs()
    spec=[]
    for name,module in eligible(source).items():
        m,n=module.weight.shape
        _,s,_=torch.linalg.svd(module.weight.detach(),full_matrices=False)
        gains=(s*s)/(s*s).sum()
        spec.append(LayerSpec(name,m,n,gains.cpu().numpy(),np.empty(0),1))
    OUT.mkdir(parents=True,exist_ok=True)
    for seed in design["seeds"]:
        _,training=split(frames["train"],seed)
        for size,indices in training.items():
            target=OUT/f"exact_topic_{seed}_{size}.json"
            if target.exists():
                continue
            train=encode(frames["train"].iloc[indices],tokenizer)
            specs=pilot(source,train,spec,seed)
            atomic_json(OUT/f"gains_topic_{seed}_{size}.json",gains_record(specs))
            rows=[]
            for fraction in design["caps"]:
                cap=int(fraction*4*design["eligible_values"])
                plan,used=qbraca.greedy_allocate_quant(specs,cap,4)
                greedy=sum(float((l.base_gains if plan[l.name][2] else l.base_gains[:plan[l.name][0]]).sum()
                                 + l.adapter_gains[:plan[l.name][1]].sum()) for l in specs)
                start=time.perf_counter()
                row=dict(frac=fraction,cap=cap,greedy=greedy,greedy_bytes=used)
                try:
                    solution=exact_frontier(specs,cap,4)
                    base=exact_frontier(specs,cap,4,include_adapters=False)
                    best=solution.at(cap)
                    only=base.at(cap)
                    threshold=max(float(l.adapter_gains.max())/(4*(l.m+l.n)) for l in specs)
                    cheapest=min(4*(l.m+l.n) for l in specs)
                    certificate=zero_adapter_certificate(base,cap,threshold,cheapest)
                    assert best+1e-9>=greedy and best+1e-9>=only and (not certificate or abs(best-only)<1e-9)
                    row.update(status="ok",exact=best,exact_bytes=int(solution.costs[-1]),gap=max(0.,best-greedy),
                               base_only=only,base_optimum=abs(best-only)<1e-9,zero_certificate=certificate)
                except FrontierLimitExceeded as error:
                    row.update(status="capped", reason=str(error))
                rows.append(dict(row,seconds=time.perf_counter()-start))
            atomic_json(target,rows)
            print(target.name,[r["status"] for r in rows],flush=True)


if __name__=="__main__":
    main()
