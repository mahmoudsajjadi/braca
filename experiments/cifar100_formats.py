"""New format controls at the existing CIFAR-100 caps in amendment 2.3."""
from copy import deepcopy
import json
from pathlib import Path
import time

import pandas as pd
import torch
from torch import nn
from torchvision.models.resnet import Bottleneck

import cifar_adapt as adapt
import cifar100_transfer as transfer
from braca.adapters import BudgetedConv2d
from cifar100_timed_loftq import loftq_build
from task_shift import atomic_json, sha
from task_shift_formats import DENSE, FACTORS, dense_plan, factor_plan, nf4
from cifar_common import CACHE

OUT=Path(__file__).resolve().parents[1]/"results/upgrade/cifar100_formats"


def build(source, plan, method):
    if method in ("loftq1","loftq4"):
        return loftq_build(source,plan,int(method[-1]))
    if method in FACTORS:
        model=adapt.build(source,plan)
        with torch.no_grad():
            for name,(k,_,_) in plan.items():
                if k:
                    layer=adapt.get(model,name)
                    layer.U.copy_(layer.U.to(FACTORS[method]))
                    layer.V.copy_(layer.V.to(FACTORS[method]))
        return model
    model=deepcopy(source).requires_grad_(False)
    for name,(_,rank,_) in plan.items():
        layer=adapt.get(model,name)
        module=BudgetedConv2d(layer,"quant",r=rank,bits=4).cuda()
        weight=layer.weight.detach().flatten(1).cuda()
        with torch.no_grad():
            if method=="pissa_nf4" and rank:
                u,s,v=torch.linalg.svd(weight,full_matrices=False)
                h=s[:rank].sqrt()
                b,a=u[:,:rank]*h,v[:rank]*h[:,None]
                module.A.copy_(a.reshape_as(module.A))
                module.B.copy_(b.reshape_as(module.B))
                weight=weight-b@a
            module.Wd.copy_(nf4(weight).reshape_as(module.Wd))
        adapt.set_(model,name,module)
    for layer in model.modules():
        if isinstance(layer,nn.BatchNorm2d):
            layer.requires_grad_(True)
    model.fc.requires_grad_(True)
    return model.cuda()


def main():
    transfer.configure()
    train,test=transfer.load_cifar()
    OUT.mkdir(parents=True,exist_ok=True)
    for pct,tag in ((10,"11ad3fa6"),(15,"0676ba61")):
        path=CACHE/"checkpoints"/f"resnet50-{tag}.pth"
        if not path.is_file():
            print(f"Unavailable checkpoint {tag}",flush=True)
            continue
        checksum=sha(path)
        assert checksum.startswith(tag)
        weights=torch.load(path,map_location="cpu",weights_only=True)
        for seed in transfer.SEEDS:
            torch.manual_seed(seed)
            source=transfer.TransferModel(Bottleneck,[3,4,6,3])
            source.load_state_dict(weights)
            source.fc=nn.Linear(source.fc.in_features,100)
            source.eval()
            shapes={n:(adapt.get(source,n).weight.shape[0],adapt.get(source,n).weight[0].numel())
                    for n in transfer.eligible(source)}
            cap=4*sum(m*n for m,n in shapes.values())*pct//100
            fixed=4*source.fixed_values()
            for per_class in transfer.SIZES:
                cell=OUT/f"cell_{pct}_{seed}_{per_class}.json"
                if cell.exists():
                    continue
                data,_,_=transfer.data_for(train,test,seed,per_class)
                results=[]
                for method in (*DENSE,*FACTORS,"lq_lora"):
                    row=dict(pct=pct,source=tag,seed=seed,size=100*per_class,method=method,cap=cap+fixed)
                    if method=="lq_lora":
                        results.append(dict(row,status="unavailable"))
                        continue
                    if method in DENSE:
                        plan,nbytes=dense_plan(shapes,cap,method)
                        if plan is None:
                            results.append(dict(row,status="infeasible",minimum_bytes=nbytes+fixed))
                            continue
                        candidates=[(None,(plan,nbytes))]
                    else:
                        candidates=[(ratio,factor_plan(shapes,cap,ratio)) for ratio in transfer.RATIOS]
                    best=None
                    start=time.perf_counter()
                    for ratio,(plan,used) in candidates:
                        torch.manual_seed(seed)
                        model,acc,_=adapt.fit_lr(lambda:build(source,plan,method),data,[transfer.LR],transfer.EPOCHS)
                        torch.cuda.synchronize()
                        elapsed=time.perf_counter()-start
                        if pct==15 and elapsed>120:
                            break
                        if best is None or acc>best[0]:
                            best=(acc,model,ratio,plan,used)
                        del model
                    if best is None:
                        results.append(dict(row,status="deadline",seconds=elapsed))
                        continue
                    acc,model,ratio,plan,used=best
                    test_acc=adapt.DOMAIN["accuracy"](model,data["xte"],data["yte"])
                    results.append(dict(row,status="ok",val_acc=acc,test_acc=test_acc,ratio=ratio,bytes=used+fixed,
                                        seconds=elapsed,plan=json.dumps(plan,sort_keys=True)))
                    del best,model
                atomic_json(cell,results)
                rows=[r for f in sorted(OUT.glob("cell_*.json")) for r in json.loads(f.read_text())]
                target=OUT/"runs.part"
                pd.DataFrame(rows).to_csv(target,index=False)
                target.replace(OUT/"runs.csv")
                print(cell.stem,[(r["method"],r.get("test_acc",r["status"])) for r in results],flush=True)
                del data


if __name__=="__main__":
    main()
