"""Held-out factor reconstruction and certificates, amendment 2.2."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from safetensors import safe_open
from torchvision.models import ViT_B_16_Weights

from braca.qbraca import base_unit_bytes
from cifar_common import CACHE
from task_shift import atomic_json, sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/upgrade/heldout"
CAP_PCT = (5, 8, 10, 12.5, 20, 35)
BITS = (3, 4, 8)
FAMILIES = ("vit_b", "distilbert", "decoder")


def prefix(x):
    return torch.cat((x.new_zeros(1), x.double().cumsum(0)))


def measured_cases(w, majority):
    w = w.to(dtype=torch.float32)
    m, n = w.shape
    a, s, v = torch.linalg.svd(w, full_matrices=False)
    u = a*s
    spec = s.double().square()
    total = float(spec.sum())
    tail = torch.cat((spec.flip(0).cumsum(0).flip(0), spec.new_zeros(1)))
    out = []
    for bits in BITS:
        qmax = (1<<(bits-1))-1
        us = u.abs().amax(0).clamp_min(1e-12)/qmax
        vs = v.abs().amax(1).clamp_min(1e-12)/qmax
        uq = (u/us).round().clamp(-qmax,qmax)*us
        vq = (v/vs[:,None]).round().clamp(-qmax,qmax)*vs[:,None]
        gu = m*us.double().square()/12
        gv = n*vs.double().square()/12
        predicted = tail + prefix(gu + spec*gv + gu*gv)
        du = torch.linalg.vector_norm(uq-u,dim=0).double()
        dv = torch.linalg.vector_norm(vq-v,dim=1).double()
        pre_u = prefix(m*us.double().square()/4).sqrt()
        pre_v = prefix(n*spec*vs.double().square()/4).sqrt()
        pre = (tail+(pre_u+pre_v).square()).sqrt() + prefix((m*n)**.5*us.double()*vs.double()/4)
        post = (tail+(prefix(du.square()).sqrt()+prefix(spec*dv.square()).sqrt()).square()).sqrt() + prefix(du*dv)
        errors = {}
        for pct in CAP_PCT:
            cap = int(4*m*n*pct/100)
            k = min(cap//base_unit_bytes(m,n,bits),len(s))
            ref = min(cap//(4*(m+n)),len(s))
            if k not in errors:
                delta = w - uq[:,:k] @ vq[:k]
                errors[k] = float(delta.double().norm())
            norm = total**.5
            err, fp32 = errors[k]/norm, float(tail[ref].sqrt())/norm
            pred = float(predicted[k].sqrt())/norm
            upper, observed = float(pre[k])/norm,float(post[k])/norm
            out.append(dict(bits=bits,pct=pct,m=m,n=n,cap_bytes=cap,k=k,k32=ref,
                            error=err,fp32=fp32,predicted=pred,
                            measured_win=err<fp32-1e-6,predicted_win=pred<fp32-1e-6,
                            bit_win=majority[bits],scale_bound=upper,observed_bound=observed,
                            scale_cert=upper<=fp32,observed_cert=observed<=fp32))
    return out


def keep(name,w):
    excludes = ("embeddings", "embed_tokens", "classifier", "pre_classifier", "lm_head", "heads")
    return (w.ndim==2 and min(w.shape)>=128 and not any(x in name for x in excludes)
            and (name.endswith(".weight") or name.endswith("in_proj_weight")))


def weights(family):
    if family=="vit_b":
        tag=ViT_B_16_Weights.IMAGENET1K_V1
        location=CACHE/"upgrade/vit_b"
        state=torch.hub.load_state_dict_from_url(tag.url, model_dir=str(location),
                                                map_location="cpu", check_hash=True, weights_only=True)
        checkpoint=location / tag.url.rsplit("/",1)[-1]
    else:
        checkpoint=CACHE / "upgrade" / family / "model.safetensors"
        state=None
    print(family, sha(checkpoint), flush=True)
    if state is not None:
        for name,w in state.items():
            if keep(name,w):
                yield name,w
    else:
        with safe_open(checkpoint,framework="pt",device="cpu") as in_file:
            for name in in_file.keys():
                shape=in_file.get_slice(name).get_shape()
                if len(shape)==2 and min(shape)>=128 and name.endswith(".weight"):
                    w=in_file.get_tensor(name)
                    if keep(name,w):
                        yield name,w


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",default="cuda",choices=["cuda","cpu"])
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    original=pd.read_csv(ROOT/"results/theory_checks/precision_bound.csv")
    majority={b: bool(original[original.bits.eq(b)].q_better.mean()>.5) for b in BITS}
    OUT.mkdir(parents=True,exist_ok=True)
    for family in FAMILIES:
        intended=[]
        for index,(name,w) in enumerate(weights(family)):
            intended.append(name)
            part=OUT/f"{family}_{index:03}.json"
            if not part.exists():
                cases=measured_cases(w.to(args.device),majority)
                atomic_json(part,[dict(r, family=family,layer=name) for r in cases])
            if index%10==0:
                print(family,index,name,flush=True)
        atomic_json(OUT/f"{family}_complete.json",intended)
    rows=[row for part in OUT.glob("*_[0-9][0-9][0-9].json")
          for row in json.loads(part.read_text(encoding="utf-8"))]
    df=pd.DataFrame(rows)
    temp=OUT/"runs.part"
    df.to_csv(temp,index=False)
    temp.replace(OUT/"runs.csv")
    summaries=df.assign(model_correct=df.predicted_win==df.measured_win,
                        bit_correct=df.bit_win==df.measured_win)
    print(summaries.groupby(["family","bits"])[["model_correct","bit_correct","scale_cert","observed_cert"]].mean())


if __name__=="__main__":
    main()
