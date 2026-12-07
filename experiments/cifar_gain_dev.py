"""Development study (source-domain data only): which cross-layer base gain should the greedy rule use?

Uses the 5,000 held-out CIFAR-10 *training* images (the source validation split of cifar_source.py) and never
CIFAR-10 test or CIFAR-10-C images. For each gain definition and budget, allocate base rank only (no adapter),
recalibrate BN on 2,000 source training images, and measure source validation accuracy.

Gain definitions per rank unit i of layer l (W_l reshaped to out x in*kh*kw; S_l = C_l^{1/2}, C_l = patch covariance):
  energy        s_l * sigma_i(W_l)^2                      (protocol v1.2)
  relative      sigma_i(W_l)^2 / ||W_l||_F^2
  whitened      sigma_i(W_l S_l)^2                        (output-space distortion of layer l)
  whitened_rel  sigma_i(W_l S_l)^2 / ||W_l S_l||_F^2
  uniform       same rank in every layer (reference)
Usage: python experiments/cifar_gain_dev.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
from braca import allocation  # noqa: E402
from cifar_adapt import build, conv_names, dense_conv_values, fixed_values, get, recalibrate_bn  # noqa: E402
from cifar_common import CACHE, accuracy, load_cifar10, norm, resnet18_cifar  # noqa: E402

DEV = "cuda"


@torch.no_grad()
def patch_covariances(model, names, x, max_patches=60000, prep=None):
    acts = {}
    hooks = [get(model, n).register_forward_hook(lambda m, i, o, n=n: acts.__setitem__(n, i[0].float())) for n in names]
    model.eval()
    model((prep or norm)(x))
    for h in hooks:
        h.remove()
    C = {}
    for n in names:
        conv = get(model, n)
        P = F.unfold(acts[n], conv.kernel_size, conv.dilation, conv.padding, conv.stride)  # B x (cin*kh*kw) x L
        P = P.transpose(1, 2).reshape(-1, P.shape[1])
        if P.shape[0] > max_patches:
            P = P[torch.randperm(P.shape[0], device=P.device)[:max_patches]]
        C[n] = (P.T.double() @ P.double() / P.shape[0]).cpu().numpy()
    return C


def sqrtm_psd(C, eps=1e-6):
    w, V = np.linalg.eigh(C + eps * np.trace(C) / len(C) * np.eye(len(C)))
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def main():
    torch.manual_seed(0)
    xtr, ytr, _, _ = load_cifar10(DEV)
    g = torch.Generator(device="cpu").manual_seed(0)
    perm = torch.randperm(50000, generator=g).to(DEV)
    tr, va = perm[:45000], perm[45000:]  # identical to cifar_source.py
    source = resnet18_cifar()
    source.load_state_dict(torch.load(CACHE / "checkpoints" / "resnet18_cifar10_seed0.pt", map_location="cpu", weights_only=True))
    source = source.to(DEV).eval()
    names = conv_names(source)
    calib = xtr[tr[:2000]]
    C = patch_covariances(source, names, xtr[tr[:256]])
    s = {n: float(np.trace(C[n]) / len(C[n])) for n in names}
    W = {n: get(source, n).weight.detach().double().view(get(source, n).weight.shape[0], -1).cpu().numpy() for n in names}
    sv = {n: np.linalg.svd(W[n], compute_uv=False) for n in names}
    svw = {n: np.linalg.svd(W[n] @ sqrtm_psd(C[n]), compute_uv=False) for n in names}
    gains = {
        "energy": {n: s[n] * sv[n] ** 2 for n in names},
        "relative": {n: sv[n] ** 2 / np.sum(sv[n] ** 2) for n in names},
        "whitened": {n: svw[n] ** 2 for n in names},
        "whitened_rel": {n: svw[n] ** 2 / np.sum(svw[n] ** 2) for n in names},
    }
    src_cpu = source.cpu()
    total = dense_conv_values(src_cpu)
    out = []
    for frac in (0.1, 0.2, 0.35):
        alloc = int(frac * total * 4)
        plans = {}
        for gname, gl in gains.items():
            specs = [allocation.LayerSpec(n, W[n].shape[0], W[n].shape[1], gl[n], np.zeros(0), min_base_rank=1) for n in names]
            plans[gname] = {n: tuple(v) for n, v in allocation.base_only_greedy(specs, alloc).ranks.items()}
        specs = [allocation.LayerSpec(n, W[n].shape[0], W[n].shape[1], sv[n] ** 2, np.zeros(0), min_base_rank=1) for n in names]
        plans["uniform"] = {n: tuple(v) for n, v in allocation.uniform_allocation(specs, alloc, 0.0).ranks.items()}
        for pname, plan in plans.items():
            m = build(src_cpu, plan)
            recalibrate_bn(m, calib)
            acc = accuracy(m, xtr[va], ytr[va])
            out.append(dict(budget_frac=frac, gain=pname, source_val_acc=acc, sum_k=int(sum(v[0] for v in plan.values())),
                            min_k=int(min(v[0] for v in plan.values() if not v[2])) if any(not v[2] for v in plan.values()) else None,
                            layer4_k=[plan[n][0] for n in names if n.startswith("layer4")]))
            print(out[-1], flush=True)
    dense = source.to(DEV)
    res = ROOT / "results" / "cifar"
    (res / "gain_dev.json").write_text(json.dumps(dict(rows=out, dense_source_val_acc=accuracy(dense, xtr[va], ytr[va]),
                                                       data="CIFAR-10 training images only (45k/5k split of cifar_source.py)"), indent=1))


if __name__ == "__main__":
    main()
