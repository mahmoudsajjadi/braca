"""Compare precision screening cost and exact reconstruction, conditional on the SVD."""
import json
import time

import pandas as pd
import torch

from heldout_precision import CAPS, ROOT, quantize_rows, predicted_sq_error
from braca.qbraca import base_unit_bytes
from cifar_common import CACHE


def timed(fn):
    result = fn()
    durations = []
    for _ in range(3):
        start = time.perf_counter()
        fn()
        durations.append(time.perf_counter() - start)
    return result, sorted(durations)[1]


def gram_error(A, s, B, U, V):
    product_norm = ((U.T @ U) * (V @ V.T)).sum()
    overlap = ((A.T @ U) * (V @ B.T).T * s[:, None]).sum()
    return float(s.square().sum() + product_norm - 2 * overlap)


@torch.no_grad()
def main():
    torch.set_num_threads(6)
    checkpoint = CACHE / "checkpoints" / "resnet50-11ad3fa6.pth"
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    raw = []
    for name, tensor in state.items():
        if tensor.ndim != 4:
            continue
        weight = tensor.reshape(tensor.shape[0], -1).double()
        m, n = weight.shape
        A, s, B = torch.linalg.svd(weight, full_matrices=False)
        for budget in CAPS:
            cap = 4 * m * n * budget // 100
            rank = min(len(s), cap // base_unit_bytes(m, n, 4))
            U, V = A[:, :rank] * s[:rank], B[:rank]
            energy = float(s.square().sum())
            tail = float(s[rank:].square().sum())
            pred, pt = timed(lambda: predicted_sq_error(A.numpy(), s.numpy(), B.numpy(), rank, 4, tail))
            def rounded():
                return quantize_rows(U.T.float(), 4).T.double(), quantize_rows(V.float(), 4).double()
            (Uq, Vq), qt = timed(rounded)
            exact, gt = timed(lambda: gram_error(A, s, B, Uq, Vq))
            dense, dt = timed(lambda: float((weight - Uq @ Vq).square().sum()))
            assert abs(exact - dense) <= 1e-9 * max(1, energy)
            rank16 = min(len(s), cap // (2 * (m + n)))
            U16, V16 = A[:, :rank16] * s[:rank16], B[:rank16]
            errors = {}
            for label, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
                rounded16 = U16.to(dtype).double().contiguous() @ V16.to(dtype).double().contiguous()
                errors[label + "_sq"] = float((weight - rounded16).square().sum())
            raw.append(dict(layer=name, budget_pct=budget, energy=energy, rank_4=rank, rank_16=rank16,
                            predicted_sq=pred, exact_sq=exact, dense_sq=dense, **errors,
                            prediction_ms=1000 * pt, gram_ms=1000 * (qt + gt), dense_ms=1000 * (qt + dt)))
    output = ROOT / "results" / "theory_checks"
    frame = pd.DataFrame(raw)
    frame.to_csv(output / "precision_compute.csv", index=False)
    columns = ["prediction_ms", "gram_ms", "dense_ms"]
    by_cap = {}
    for cap, cases in frame.groupby("budget_pct"):
        by_cap[int(cap)] = {"milliseconds_median": cases[columns].median().to_dict(),
                           "relative_errors": (cases[["fp16_sq", "bf16_sq", "dense_sq"]].sum() /
                                                cases.energy.sum()).pow(.5).to_dict()}
    summary = {"by_cap_pct": by_cap, "cases": len(frame), "threads": torch.get_num_threads(),
               "timing_reps": 3, "max_gram_dense_sq_difference": float((frame.exact_sq - frame.dense_sq).abs().max())}
    (output / "precision_compute.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
