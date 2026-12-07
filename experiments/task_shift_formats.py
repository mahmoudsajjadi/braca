"""Matched byte-cap format controls for amendment 2.3."""
import json
import math
import time
from functools import partial

import pandas as pd
import torch
from torch.nn import functional as F

from task_shift import CACHE, OUT as CORE, BudgetLinear, atomic_json, eligible, encode, evaluate, fit, project_inputs, split
from braca.adapters import quantize_rows
from braca.qbraca import dense_bytes

OUT=CORE.with_name("task_shift_formats")
FACTORS={"fp16_factors":torch.float16,"bf16_factors":torch.bfloat16}
DENSE=("nf4","loftq1","loftq4","pissa_nf4")
NF4=(-1.,-.6961928009986877,-.5250730514526367,-.39491748809814453,
     -.28444138169288635,-.18477343022823334,-.09105003625154495,0.,
     .07958029955625534,.16093020141124725,.24611230194568634,.33791524171829224,
     .44070982933044434,.5626170039176941,.7229568362236023,1.)


def nf4(weight):
    flat=weight.flatten()
    blocks=F.pad(flat,(0,(-len(flat))%64)).view(-1,64)
    scale=blocks.abs().amax(1,keepdim=True).clamp_min(1e-12)
    table=weight.new_tensor(NF4)
    idx=torch.bucketize(blocks/scale,(table[1:]+table[:-1])/2)
    return (table[idx]*scale).flatten()[:len(flat)].view_as(weight)


class FormatLinear(BudgetLinear):
    def __init__(self, original, decomposition, k, r, dense, *, method):
        super().__init__(original,decomposition,k,r,dense)
        w=original.weight.detach()
        u,v=decomposition
        if method in FACTORS:
            dtype=FACTORS[method]
            self.left=u[:,:k].to(dtype).float().contiguous() if k else None
            self.right=v[:k].to(dtype).float().contiguous() if k else None
            return
        if method=="nf4":
            self.dense=nf4(w)
            return
        if method=="pissa_nf4":
            root=u[:,:r].norm(dim=0).clamp_min(1e-20).sqrt()
            b,a=u[:,:r]/root,v[:r]*root[:,None]
            self.dense=nf4(w-b@a)
        else:
            correction=0
            for _ in range(int(method[-1])):
                self.dense=quantize_rows(w-correction,4)
                if r:
                    left,s,right=torch.linalg.svd(w-self.dense,full_matrices=False)
                    half=s[:r].sqrt()
                    b,a=left[:,:r]*half,right[:r]*half[:,None]
                    correction=b@a
        if r:
            with torch.no_grad():
                self.a.copy_(a)
                self.b.copy_(b)


def factor_plan(shapes,cap,ratio):
    def cost(rank):
        ra=round(rank*ratio)
        p={name:(min(rank-ra,min(m,n)),min(ra,min(m,n)),False) for name,(m,n) in shapes.items()}
        return p,sum((m+n)*(2*p[name][0]+4*p[name][1]) for name,(m,n) in shapes.items())
    lo,hi=0,2*max(min(v) for v in shapes.values())+1
    while lo+1<hi:
        mid=(lo+hi)//2
        if cost(mid)[1]<=cap:
            lo=mid
        else:
            hi=mid
    return cost(lo)


def dense_plan(shapes,cap,method):
    base=sum((m*n+1)//2+4*math.ceil(m*n/64)+64 if method in ("nf4","pissa_nf4")
             else dense_bytes(m,n,4) for m,n in shapes.values())
    if base>cap:
        return None,base
    unit=sum(4*(m+n) for m,n in shapes.values())
    r=min((cap-base)//unit,min(min(shape) for shape in shapes.values()))
    return {name:(0,r,True) for name in shapes},base+r*unit


def main():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    local=CACHE/"upgrade/distilbert"
    tokenizer=AutoTokenizer.from_pretrained(local,local_files_only=True)
    source=AutoModelForSequenceClassification.from_pretrained(
        local,local_files_only=True,num_labels=4,ignore_mismatched_sizes=True).to("cuda").requires_grad_(False)
    design=json.loads((CORE/"design.json").read_text())
    shapes=design["layers"]
    factors={}
    for name,layer in eligible(source).items():
        u,s,v=torch.linalg.svd(layer.weight.detach(),full_matrices=False)
        factors[name]=(u*s,v)
    frames,_=project_inputs()
    test=encode(frames["test"],tokenizer)
    OUT.mkdir(parents=True,exist_ok=True)
    fixed=design["fixed_bytes"]
    for seed in design["seeds"]:
        val,train=split(frames["train"],seed)
        validation=encode(frames["train"].iloc[val],tokenizer)
        for size,indices in train.items():
            training=encode(frames["train"].iloc[indices],tokenizer)
            for fraction in design["caps"]:
                path=OUT/f"cell_{seed}_{size}_{int(fraction*100)}.json"
                if path.exists():
                    continue
                rows=[]
                cap=int(fraction*4*design["eligible_values"])
                for method in (*DENSE,*FACTORS,"lq_lora"):
                    row=dict(method=method,cap=fraction,seed=seed,size=size,cap_bytes=cap+fixed)
                    if method=="lq_lora":
                        rows.append(dict(row,status="unavailable",reason="No verified local implementation"))
                        continue
                    if method in DENSE:
                        plan,used=dense_plan(shapes,cap,method)
                        if plan is None:
                            rows.append(dict(row,status="infeasible",minimum_bytes=used+fixed))
                            continue
                        options=[(None,(plan,used))]
                    else:
                        options=[(ratio,factor_plan(shapes,cap,ratio)) for ratio in design["validation_ratios"]]
                    start=time.perf_counter()
                    best=None
                    for ratio,(plan,used) in options:
                        acc,model=fit(source,factors,plan,training,validation,seed,partial(FormatLinear,method=method))
                        if best is None or acc>best[0]:
                            best=acc,model,ratio,plan,used
                        del model
                    torch.cuda.synchronize()
                    elapsed=time.perf_counter()-start
                    va,model,ratio,plan,used=best
                    acc,f1=evaluate(model,test)
                    rows.append(dict(row,status="ok",val_acc=va,test_acc=acc,macro_f1=f1,ratio=ratio,
                                     seconds=elapsed,bytes=used+fixed,plan=json.dumps(plan,sort_keys=True)))
                    del best,model
                atomic_json(path,rows)
                all_rows=[row for f in sorted(OUT.glob("cell_*.json")) for row in json.loads(f.read_text())]
                next_file=OUT/"runs.part"
                pd.DataFrame(all_rows).to_csv(next_file,index=False)
                next_file.replace(OUT/"runs.csv")
                print(path.stem, [(r["method"],r.get("test_acc",r["status"])) for r in rows],flush=True)


if __name__=="__main__":
    main()
