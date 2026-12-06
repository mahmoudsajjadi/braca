"""Protocol amendment 1.9: BRaCA with a quantized frozen base (src/braca/qbraca.py) on the CIFAR-10-C cells.

Same cells (5 corruptions x seeds 0-2, severity 5, 1,000 local images, same indices), same BRaCA gains
(cifar_adapt_v13.wrel_specs), epochs, learning-rate grid, BN recalibration and validation-only selection, and the same
byte caps (int(frac * dense conv values * 4) + fixed values * 4) at 5, 8, 10, 12.5 and 20%. Only the base storage
changes: factors (or a dense base) are stored at --bits bits with fp32 scale metadata, which the allocator is charged
for, and the adapters stay fp32.
Seed-0 rows at 8-20% may be taken over from the seed-0 diagnostic (results/cifar/quantized_braca_diag/), which ran the
identical computation (--reuse_diag); they are marked reused_from_diag=True.
Results: results/cifar/qbraca/runs_sev5_n1000.csv, meta_sev5_n1000.json.
Usage: python experiments/cifar_qbraca.py --bits 4 --reuse_diag
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import pandas as pd
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
from braca import qbraca  # noqa: E402
import cifar_adapt_v13  # noqa: E402
from cifar_adapt import B, DEV, LR_ADAPT, build, dense_conv_values, fixed_values, get, select_lr  # noqa: E402
from cifar_common import CACHE, CORRUPTIONS, load_cifar10c, resnet18_cifar  # noqa: E402

FRACS = [0.05, 0.08, 0.10, 0.125, 0.20]
METHOD = "braca_quant"


def q_storage(source, plan, q):
    tot = fixed_values(source) * B
    for name, (k, r, dense) in plan.items():
        w = get(source, name).weight
        tot += qbraca.layer_bytes(w.shape[0], w[0].numel(), k, r, dense, q)
    return tot


def q_build(source, plan, q):
    m = build(source, plan)
    with torch.no_grad():
        for name, (k, r, dense) in plan.items():
            qbraca.quantize_factors_(get(m, name), q, dense)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, required=True)
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--reuse_diag", action="store_true")
    ap.add_argument("--protocol", default="1.9")  # string: "1.10" must not read as 1.1
    ap.add_argument("--bench", default="cifar", choices=["cifar", "speech"])
    ap.add_argument("--n_loc", type=int, default=1000)
    ap.add_argument("--fracs", default=",".join(map(str, FRACS)))
    ap.add_argument("--tag", default="qbraca")
    a = ap.parse_args()
    q = a.bits
    fracs = [float(x) for x in a.fracs.split(",")]
    epochs = 20
    if a.bench == "cifar":
        source = resnet18_cifar()
        source.load_state_dict(torch.load(CACHE / "checkpoints" / "resnet18_cifar10_seed0.pt", map_location="cpu", weights_only=True))
        cells, sev, stem = CORRUPTIONS, 5, f"sev5_n{a.n_loc}"
    else:  # Speech Commands, protocol 1.5 data and domain hooks (as experiments/speech_adapt.py)
        import cifar_adapt
        from speech_common import NOISES, SNR_DB, SPEECH, SpeechCNN, accuracy, norm, shift
        cifar_adapt.set_domain(norm, shift, accuracy)
        man = json.loads((SPEECH / "manifest.json").read_text())
        source = SpeechCNN(len(man["words"]))
        source.load_state_dict(torch.load(SPEECH / "speech_cnn_seed0.pt", map_location="cpu", weights_only=True))
        cells, sev, stem = NOISES, SNR_DB, f"snr{int(SNR_DB)}_n{a.n_loc}"
    source.eval()
    out = ROOT / "results" / a.bench / a.tag
    out.mkdir(parents=True, exist_ok=True)
    from cifar_adapt import conv_names
    (out / "conv_shapes.json").write_text(json.dumps(dict(
        fixed_values=fixed_values(source), dense_conv_values=dense_conv_values(source),
        layers={n: [get(source, n).weight.shape[0], get(source, n).weight[0].numel()] for n in conv_names(source)}), indent=1))
    fname = out / f"runs_{stem}.csv"
    rows = pd.read_csv(fname).to_dict("records") if fname.exists() else []
    if a.reuse_diag and not any(str(r.get("reused_from_diag")) == "True" for r in rows):
        assert a.bench == "cifar" and a.n_loc == 1000
        dg = pd.read_csv(ROOT / "results" / "cifar" / "quantized_braca_diag" / "runs_diag_seed0.csv")
        dg = dg[dg.method == f"braca_q{q}"].assign(method=METHOD, reused_from_diag=True)
        rows += dg.to_dict("records")
        pd.DataFrame(rows).to_csv(fname, index=False)
    done = {(r["corruption"], int(r["seed"]), round(float(r["budget_frac"]), 3)) for r in rows}
    caps = {f: int(f * dense_conv_values(source) * B) + fixed_values(source) * B for f in fracs}
    lo, hi = map(int, a.seeds.split("-"))
    t0 = time.time()
    for s in range(lo, hi + 1):
        for c in cells:
            todo = [f for f in fracs if (c, s, round(f, 3)) not in done]
            if not todo:
                continue
            torch.manual_seed(s)
            g = torch.Generator().manual_seed(s)
            if a.bench == "cifar":
                x, y = load_cifar10c(c, 5, DEV)
                pool = torch.randperm(5000, generator=g)[:a.n_loc].to(DEV)
                d = dict(xtr=x[pool], ytr=y[pool], xva=x[5000:6000], yva=y[5000:6000], xte=x[6000:10000], yte=y[6000:10000])
                del x, y
            else:
                from speech_common import target_sets
                t = target_sets(c, DEV)
                pool = torch.randperm(len(t["xpool"]), generator=g)[:a.n_loc].to(DEV)
                d = dict(xtr=t["xpool"][pool], ytr=t["ypool"][pool], xva=t["xva"], yva=t["yva"], xte=t["xte"], yte=t["yte"])
                del t
            specs, sel_s = cifar_adapt_v13.wrel_specs(source, d, epochs, s)
            for frac in todo:
                budget = caps[frac]
                plan, used = qbraca.greedy_allocate_quant(specs, budget - fixed_values(source) * B, q)
                nbytes = q_storage(source, plan, q)
                assert nbytes <= budget and nbytes == used + fixed_values(source) * B
                res = select_lr(lambda: q_build(source, plan, q), d, LR_ADAPT, epochs)
                r = dict(corruption=c, severity=sev, n_loc=a.n_loc, seed=s, method=METHOD, budget_frac=frac, budget_bytes=budget,
                         bytes=int(nbytes), bits=q, sum_k=int(sum(v[0] for v in plan.values())),
                         sum_r=int(sum(v[1] for v in plan.values())), n_dense=int(sum(v[2] for v in plan.values())),
                         plan=json.dumps(plan), selection_seconds=sel_s, reused_from_diag=False, **res)
                rows.append(r)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "plan"}, flush=True)
                pd.DataFrame(rows).to_csv(fname, index=False)
            del d
            torch.cuda.empty_cache()
    meta = dict(wall_seconds_this_invocation=time.time() - t0, epochs=epochs, torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0), bits=q, fracs=fracs, bench=a.bench, n_loc=a.n_loc,
                budget_bytes_by_frac={str(f): v for f, v in caps.items()},
                lr_adapt=LR_ADAPT, protocol_version=a.protocol, reused_seed0_from_diag=bool(a.reuse_diag))
    (out / f"meta_{stem}.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
