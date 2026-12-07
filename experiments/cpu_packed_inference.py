"""CPU packed int4 versus decoded fp32 on the verified ResNet-50 layout."""
import json
import platform
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50

from braca.adapters import replace_modules
from braca.qbraca import base_unit_bytes
from heldout_precision import CACHE, decode_factors, sha256, unpack
from task_shift import atomic_json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/upgrade/cpu_packed"
GROUP=32


def pack(codes):
    rows,columns=codes.shape
    m=(rows+31)//32*32
    n=(columns+127)//128*128
    unsigned=torch.full((m,n),8,dtype=torch.int32)
    unsigned[:rows,:columns]=torch.from_numpy(codes.astype(np.int32)+8)
    packed=torch.ops.aten._convert_weight_to_int4pack_for_cpu(unsigned,8)
    factors=torch.zeros((n//GROUP,m,2))
    factors[...,0]=1
    return packed,factors,n-columns


class CPUFactors(nn.Module):
    def __init__(self, conv, payload, rank, native):
        super().__init__()
        self.weight_shape=tuple(conv.weight.shape)
        self.stride,self.padding,self.dilation=conv.stride,conv.padding,conv.dilation
        self.rank,self.native=rank,native
        m,c,kh,kw=self.weight_shape
        n=c*kh*kw
        if not native:
            left,right=decode_factors(payload,m,n,rank)
            self.register_buffer("left",torch.from_numpy(left.T.reshape(m,rank,1,1).copy()))
            self.register_buffer("right",torch.from_numpy(right.reshape(rank,c,kh,kw).copy()))
            return
        units=payload.reshape(rank,base_unit_bytes(m,n,4))
        codes=np.stack([unpack(unit[:-8],4,m+n) for unit in units])
        scales=units[:,-8:].copy().view("<f4")
        self.register_buffer("scale",torch.from_numpy(scales[:,0]*scales[:,1]))
        left,lp,self.left_pad=pack(codes[:,:m].T)
        right,rp,self.right_pad=pack(codes[:,m:])
        for name,tensor in (("left",left),("right",right),("lp",lp),("rp",rp)):
            self.register_buffer(name,tensor)

    def forward(self,x):
        if not self.native:
            z=F.conv2d(x,self.right,stride=self.stride,padding=self.padding,dilation=self.dilation)
            return F.conv2d(z,self.left)
        m,_,kh,kw=self.weight_shape
        b,_,h,w=x.shape
        oh=(h+2*self.padding[0]-self.dilation[0]*(kh-1)-1)//self.stride[0]+1
        ow=(w+2*self.padding[1]-self.dilation[1]*(kw-1)-1)//self.stride[1]+1
        if (kh,kw)==(1,1) and self.padding==(0,0):
            patches=x[:,:,::self.stride[0],::self.stride[1]].permute(0,2,3,1).reshape(b*oh*ow,-1)
        else:
            patches=F.unfold(x,(kh,kw),self.dilation,self.padding,self.stride).transpose(1,2).reshape(b*oh*ow,-1)
        kernel=torch.ops.aten._weight_int4pack_mm_for_cpu
        z=kernel(F.pad(patches,(0,self.right_pad)).contiguous(),self.right,GROUP,self.rp)
        z=z[:,:self.rank]*self.scale
        y=kernel(F.pad(z,(0,self.left_pad)).contiguous(),self.left,GROUP,self.lp)
        return y[:,:m].reshape(b,oh,ow,m).permute(0,3,1,2).contiguous()


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(20261205)
    checkpoint=CACHE/"checkpoints/resnet50_conv_4bit_10pct.npz"
    prior=json.loads((ROOT/"results/theory_checks/heldout_precision.json").read_text())
    digest=sha256(checkpoint)
    assert digest==prior["serialization"]["sha256"]
    OUT.mkdir(parents=True,exist_ok=True)
    samples=torch.randn(8,3,224,224)
    report=dict(protocol="2.5",cpu=platform.processor(),os=platform.platform(),
                torch=str(torch.__version__),threads=torch.get_num_threads(),checkpoint_sha256=digest,
                bundle_bytes=checkpoint.stat().st_size,variants={})
    reference={}
    with np.load(checkpoint,allow_pickle=False) as bundle:
        layout=json.loads(bundle["layout"].tobytes())
        fixed={name:torch.from_numpy(bundle[name]) for name in bundle.files if name not in layout and name!="layout"}
        for native in (False,True):
            start=time.perf_counter()
            model=resnet50(weights=None).eval()
            diff=model.load_state_dict(fixed,strict=False)
            assert set(diff.missing_keys)==set(layout) and not diff.unexpected_keys
            builders={key.removesuffix(".weight"): (lambda layer,key=key: CPUFactors(layer,bundle[key],layout[key]["rank"],native))
                      for key in layout}
            model=replace_modules(model,builders)
            conversion=1000*(time.perf_counter()-start)
            resident=sum(t.numel()*t.element_size() for t in (*model.parameters(),*model.buffers()))
            method="native_int4" if native else "decoded_fp32"
            variant=report["variants"][method]=dict(conversion_ms=conversion,tensor_bytes=resident,measurements={})
            for size in (1,8):
                x=samples[:size]
                for _ in range(10):
                    model(x)
                times=[]
                for _ in range(30):
                    start=time.perf_counter()
                    output=model(x)
                    times.append(1000*(time.perf_counter()-start))
                record=dict(samples_ms=times,median_ms=statistics.median(times),p95_ms=float(np.percentile(times,95)))
                if not native:
                    reference[size]=output
                else:
                    record["relative_logit_l2"]=float((output-reference[size]).norm()/reference[size].norm())
                    assert record["relative_logit_l2"]<.05
                variant["measurements"][size]=record
                atomic_json(OUT/"measurements.json",report)
                print(method,size,record["median_ms"],record.get("relative_logit_l2"),flush=True)
            if native:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    model(samples[:1])
                variant["native_calls"]=sum(x.count for x in prof.key_averages()
                                           if x.key=="aten::_weight_int4pack_mm_for_cpu")
                assert variant["native_calls"]==2*len(layout)
            del model
    atomic_json(OUT/"measurements.json",report)


if __name__=="__main__":
    main()
