"""Check packed factor/dense payload size and integer round trips.

This is a layout witness for individual matrices. It does not serialize a
trained network, include a container header, or provide a low-bit runtime.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from braca import qbraca


def pack(codes, bits):
    unsigned = codes.ravel().astype(np.int32) & ((1 << bits) - 1)
    binary = (unsigned[:, None] >> np.arange(bits, dtype=np.int32)) & 1
    return np.packbits(binary.ravel(), bitorder="little").tobytes()


def unpack(buffer, bits, count):
    digits = np.unpackbits(np.frombuffer(buffer, dtype=np.uint8), bitorder="little")[:count * bits]
    decoded = (digits.reshape(count, bits) << np.arange(bits, dtype=np.int32)).sum(axis=1)
    return np.where(decoded >= (1 << (bits - 1)), decoded - (1 << bits), decoded)


def check():
    rng = np.random.default_rng(20261204)
    cases = []
    for m, n in ((3, 5), (7, 10), (32, 17), (32, 64)):
        for bits in (2, 3, 4, 8):
            limit = (1 << (bits - 1)) - 1
            for k, r in ((0, 0), (1, 0), (1, 1), (min(m, n), 2)):
                adapter = np.zeros((r, m + n), dtype="<f4").tobytes()
                codes = rng.integers(-limit, limit + 1, size=(k, m + n))
                factor_base = bytearray()
                for unit in codes:
                    payload = pack(unit, bits)
                    np.testing.assert_array_equal(unpack(payload, bits, m + n), unit)
                    factor_base.extend(payload)
                    factor_base.extend(np.ones(2, dtype="<f4").tobytes())
                assert len(factor_base + adapter) == qbraca.layer_bytes(m, n, k, r, False, bits)
                dense_codes = rng.integers(-limit, limit + 1, size=m * n)
                packed_dense = pack(dense_codes, bits)
                np.testing.assert_array_equal(unpack(packed_dense, bits, m * n), dense_codes)
                dense_base = packed_dense + np.ones(m, dtype="<f4").tobytes()
                assert len(dense_base + adapter) == qbraca.layer_bytes(m, n, k, r, True, bits)
                cases.append(dict(m=m, n=n, bits=bits, k=k, r=r,
                                  factor_bytes=len(factor_base + adapter), dense_bytes=len(dense_base + adapter)))
    output = ROOT / "results" / "tables" / "packed_payload_checks.json"
    output.write_text(json.dumps({"seed": 20261204, "cases": cases, "all_passed": True}, indent=2), encoding="utf-8")
    print(f"PASS: {len(cases)} rank/precision configurations, factor and dense byte equality and integer round trips")


if __name__ == "__main__":
    check()
