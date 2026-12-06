"""Evaluate the frozen external checkpoint and packed storage in protocol 1.18."""
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from cifar_common import CACHE
from precision_bound import predicted_sq_error
from braca.adapters import quantize_rows
from braca.qbraca import base_unit_bytes, dense_bytes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_packed_payload import pack, unpack

URL = "https://download.pytorch.org/models/resnet50-11ad3fa6.pth"
CAPS = (5, 10, 20, 35)
BITS = (32, 8, 4)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def residual_baseline(weight, cap):
    """One quantization/residual-SVD step with symmetric per-row quantization."""
    m, n = weight.shape
    feasible = [bits for bits in (4, 3, 2) if dense_bytes(m, n, bits) <= cap]
    if not feasible:
        return {}
    bits = feasible[0]
    base_bytes = dense_bytes(m, n, bits)
    unit = 4 * (m + n)
    rank = min(m, n, (cap - base_bytes) // unit)
    residual = weight - quantize_rows(weight, bits)
    error = torch.linalg.svdvals(residual)[rank:].square().sum() if rank else residual.square().sum()
    return {"residual_bits": bits, "residual_rank": rank, "residual_bytes": base_bytes + rank * unit,
            "residual_sq_error": float(error)}


def encode_factors(left, right):
    scales = [factor.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 7 for factor in (left, right)]
    codes = [torch.round(factor / scale).clamp(-8, 7).numpy()
             for factor, scale in zip((left, right), scales, strict=True)]
    pairs = torch.cat(scales, dim=1).numpy().astype("<f4")
    payload = bytearray()
    for vector, pair in zip(np.concatenate(codes, axis=1), pairs, strict=True):
        payload.extend(pack(vector, 4))
        payload.extend(pair.tobytes())
    return np.frombuffer(payload, dtype=np.uint8)


def decode_factors(payload, m, n, rank):
    codes = np.empty((rank, m + n), dtype=np.float32)
    scales = np.empty((rank, 2), dtype=np.float32)
    for i, unit in enumerate(payload.reshape(rank, base_unit_bytes(m, n, 4))):
        codes[i] = unpack(unit[:-8], 4, m + n)
        scales[i] = unit[-8:].copy().view("<f4")
    return codes[:, :m] * scales[:, :1], codes[:, m:] * scales[:, 1:]


def serialize(path, packed, fixed, layout):
    payload = sum(array.nbytes for array in packed.values())
    fixed_bytes = sum(array.nbytes for array in fixed.values())
    manifest = np.frombuffer(json.dumps(layout, sort_keys=True).encode("utf-8"), np.uint8)
    np.savez(path, **packed, **fixed, layout=manifest)
    with np.load(path, allow_pickle=False) as loaded:
        assert set(loaded.files) == set(packed) | set(fixed) | {"layout"}
        assert json.loads(loaded["layout"].tobytes()) == layout
        for name, array in (packed | fixed).items():
            np.testing.assert_array_equal(loaded[name], array)
    size = path.stat().st_size
    return {"file_bytes": size, "conv_payload_bytes": payload, "fixed_tensor_bytes": fixed_bytes,
            "overhead_bytes": size - payload - fixed_bytes, "conv_cap_bytes": sum(v["cap"] for v in layout.values()),
            "sha256": sha256(path), "all_round_trips_passed": True}


@torch.no_grad()
def evaluate(checkpoint, bundle):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    rows, packed, fixed, layout = [], {}, {}, {}
    for name, tensor in state.items():
        if tensor.ndim != 4:
            fixed[name] = tensor.numpy()
            continue
        weight = tensor.reshape(tensor.shape[0], -1).double()
        m, n = weight.shape
        A, s, B = torch.linalg.svd(weight, full_matrices=False)
        tail = torch.cat((s.square().flip(0).cumsum(0).flip(0), s.new_zeros(1)))
        for frac in CAPS:
            cap = 4 * m * n * frac // 100
            result = {"layer": name, "m": m, "n": n, "budget_pct": frac, "cap_bytes": cap,
                      "weight_energy": float(tail[0])}
            prediction, measured = {}, {}
            for bits in BITS:
                unit = 4 * (m + n) if bits == 32 else base_unit_bytes(m, n, bits)
                rank = min(len(s), cap // unit)
                left, right = (A[:, :rank] * s[:rank]).T, B[:rank]
                if bits == 32 or not rank:
                    prediction[bits] = float(tail[rank])
                    approximation = left.float().double().T @ right.float().double()
                else:
                    prediction[bits] = predicted_sq_error(A.numpy(), s.numpy(), B.numpy(), rank,
                                                          bits, float(tail[rank]))
                    left, right = left.float(), right.float()
                    approximation = quantize_rows(left, bits).double().T @ quantize_rows(right, bits).double()
                measured[bits] = float(torch.linalg.vector_norm(weight - approximation).square())
                result.update({f"rank_{bits}": rank, f"bytes_{bits}": rank * unit,
                               f"pred_sq_{bits}": prediction[bits], f"sq_error_{bits}": measured[bits]})
                if frac == 10 and bits == 4:
                    packed[name] = encode_factors(left, right)
                    layout[name] = {"shape": list(tensor.shape), "rank": rank, "cap": cap}
                    assert packed[name].nbytes == rank * unit
                    restored = decode_factors(packed[name], m, n, rank)
                    for factor, decoded in zip((left, right), restored, strict=True):
                        np.testing.assert_array_equal(decoded, quantize_rows(factor, 4).numpy())
            chosen = min(BITS, key=prediction.__getitem__)
            result.update(selected_bits=chosen, oracle_bits=min(BITS, key=measured.__getitem__),
                          selected_sq_error=measured[chosen], oracle_sq_error=min(measured.values()))
            result.update(residual_baseline(weight, cap))
            assert max(result[f"bytes_{bits}"] for bits in BITS) <= cap
            assert result.get("residual_bytes", 0) <= cap
            rows.append(result)
        print(f"Verified convolution {name}", flush=True)
    return pd.DataFrame(rows), serialize(bundle, packed, fixed, layout)


def summarize(rows):
    scores = {}
    fields = ["sq_error_32", "sq_error_8", "sq_error_4", "selected_sq_error", "oracle_sq_error"]
    for frac, cases in rows.groupby("budget_pct"):
        feasible = cases.dropna(subset=["residual_sq_error"])
        relative = (cases[fields].sum() / cases.weight_energy.sum()).pow(0.5)
        paired = (feasible[["selected_sq_error", "residual_sq_error"]].sum() /
                  feasible.weight_energy.sum()).pow(0.5) if len(feasible) else None
        scores[int(frac)] = {"relative_errors": relative.to_dict(),
                             "selected_precision_counts": cases.selected_bits.value_counts().to_dict(),
                             "residual_comparison_layers": len(feasible),
                             "paired_relative_errors": paired.to_dict() if paired is not None else {},
                             "selected_wins_against_residual": int((feasible.selected_sq_error < feasible.residual_sq_error).sum())}
    signs = {bits: (rows[f"pred_sq_{bits}"] < rows.pred_sq_32) ==
             (rows[f"sq_error_{bits}"] < rows.sq_error_32) for bits in (4, 8)}
    return {"layers": rows.layer.nunique(), "cases": len(rows), "sign_hits": sum(int(x.sum()) for x in signs.values()),
            "sign_total": len(signs) * len(rows), "signs_by_precision": {b: int(x.sum()) for b, x in signs.items()},
            "by_cap_pct": scores}


def main():
    torch.set_num_threads(6)
    checkpoint = CACHE / "checkpoints" / "resnet50-11ad3fa6.pth"
    if not checkpoint.exists():
        torch.hub.download_url_to_file(URL, str(checkpoint), hash_prefix="11ad3fa6")
    digest = sha256(checkpoint)
    if not digest.startswith("11ad3fa6"):
        raise ValueError(f"Unexpected checkpoint SHA-256: {digest}")
    destination = ROOT / "results" / "theory_checks"
    rows, storage = evaluate(checkpoint, CACHE / "checkpoints" / "resnet50_conv_4bit_10pct.npz")
    rows.to_csv(destination / "heldout_precision.csv", index=False)
    result = summarize(rows) | {"serialization": storage, "protocol": "1.18",
                                "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "checkpoint_url": URL, "checkpoint_sha256": digest,
                                "torch": torch.__version__, "numpy": np.__version__}
    (destination / "heldout_precision.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
