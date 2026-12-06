"""Storage and memory accounting.

Analytical storage is reported in bytes and separates values, indices and metadata.
Measured quantities (serialized checkpoint size, peak memory, latency) live in
``measure_*`` helpers; they never replace the analytical numbers.
"""
from __future__ import annotations

import io
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "fp64": 8}


def dense_bytes(m: int, n: int, dtype: str = "fp32") -> int:
    return m * n * BYTES[dtype]


def lowrank_bytes(m: int, n: int, k: int, dtype: str = "fp32", store_singular_values: bool = False) -> int:
    """(m + n) k values; + k if singular values are stored separately."""
    vals = (m + n) * k + (k if store_singular_values else 0)
    return vals * BYTES[dtype]


def index_bytes_needed(max_index: int) -> int:
    """Smallest standard unsigned integer width able to hold ``max_index``."""
    for b in (1, 2, 4, 8):
        if max_index < 2 ** (8 * b):
            return b
    raise ValueError(max_index)


@dataclass
class SparseCost:
    fmt: str
    value_bytes: int
    index_bytes: int
    metadata_bytes: int

    @property
    def total(self) -> int:
        return self.value_bytes + self.index_bytes + self.metadata_bytes


def sparse_bytes(m: int, n: int, nnz: int, dtype: str = "fp32", fmt: str = "best", index_dtype_bytes: int | None = None) -> SparseCost:
    """Storage of an m x n matrix with ``nnz`` stored entries.

    fmt: ``csr`` (values + column indices + (m+1) row pointers), ``coo`` (values + row + col),
    ``bitmap`` (values + m*n bits), or ``best`` (cheapest of the three).
    Index width defaults to the narrowest unsigned integer that fits; pass 4 for int32."""
    vb = nnz * BYTES[dtype]
    if fmt == "best":
        cands = [sparse_bytes(m, n, nnz, dtype, f, index_dtype_bytes) for f in ("csr", "coo", "bitmap")]
        return min(cands, key=lambda c: c.total)
    if fmt == "csr":
        ib = index_dtype_bytes or index_bytes_needed(n)
        pb = index_dtype_bytes or index_bytes_needed(nnz)
        return SparseCost("csr", vb, nnz * ib, (m + 1) * pb)
    if fmt == "coo":
        rb = index_dtype_bytes or index_bytes_needed(m)
        cb = index_dtype_bytes or index_bytes_needed(n)
        return SparseCost("coo", vb, nnz * (rb + cb), 0)
    if fmt == "bitmap":
        return SparseCost("bitmap", vb, 0, math.ceil(m * n / 8))
    raise ValueError(fmt)


def max_nnz_for_bytes(m: int, n: int, budget_bytes: int, dtype: str = "fp32", fmt: str = "best") -> int:
    """Largest nnz whose sparse storage (with indices) fits in ``budget_bytes``."""
    lo, hi = 0, m * n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sparse_bytes(m, n, mid, dtype, fmt).total <= budget_bytes:
            lo = mid
        else:
            hi = mid - 1
    return lo


@dataclass
class LayerStorage:
    name: str
    m: int
    n: int
    base_kind: str  # dense | lowrank | sparse | none
    base_rank: int = 0
    base_nnz: int = 0
    adapter_rank: int = 0
    sparse_adapter_nnz: int = 0
    bias: int = 0
    dtype: str = "fp32"
    detail: dict = field(default_factory=dict)

    def bytes(self) -> dict:
        b = BYTES[self.dtype]
        d = {"base_values": 0, "base_indices": 0, "base_metadata": 0, "adapter_values": 0,
             "sparse_adapter_values": 0, "sparse_adapter_indices": 0, "bias": self.bias * b}
        if self.base_kind == "dense":
            d["base_values"] = self.m * self.n * b
        elif self.base_kind == "lowrank":
            d["base_values"] = (self.m + self.n) * self.base_rank * b
        elif self.base_kind == "sparse":
            c = sparse_bytes(self.m, self.n, self.base_nnz, self.dtype)
            d["base_values"], d["base_indices"], d["base_metadata"] = c.value_bytes, c.index_bytes, c.metadata_bytes
            d["base_format"] = c.fmt
        d["adapter_values"] = (self.m + self.n) * self.adapter_rank * b
        if self.sparse_adapter_nnz:
            c = sparse_bytes(self.m, self.n, self.sparse_adapter_nnz, self.dtype)
            d["sparse_adapter_values"] = c.value_bytes
            d["sparse_adapter_indices"] = c.index_bytes + c.metadata_bytes
        d["total"] = sum(v for k, v in d.items() if isinstance(v, int))
        return d


def training_state_bytes(trainable_params: int, optimizer: str = "adam", dtype: str = "fp32") -> dict:
    """Gradients + optimizer state for the trainable parameters (activations excluded)."""
    b = BYTES[dtype]
    states = {"sgd": 0, "momentum": 1, "adam": 2, "adamw": 2}[optimizer]
    return {"params": trainable_params * b, "grads": trainable_params * b,
            "optimizer_state": states * trainable_params * b,
            "total": (2 + states) * trainable_params * b}


# ---------------------------------------------------------------- measurements (torch)
def serialized_bytes(state_dict) -> int:
    import torch

    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return buf.getbuffer().nbytes


def measure_latency(fn, warmup: int = 10, reps: int = 50, cuda: bool = False) -> dict:
    """Median and inter-quartile range of ``fn()`` execution time in milliseconds."""
    import torch

    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts = np.asarray(ts)
    return {"median_ms": float(np.median(ts)), "q25_ms": float(np.percentile(ts, 25)),
            "q75_ms": float(np.percentile(ts, 75)), "warmup": warmup, "reps": reps}


def measure_peak_cuda(fn) -> dict:
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return {"peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "baseline_allocated_bytes": int(base),
            "peak_minus_baseline_bytes": int(torch.cuda.max_memory_allocated() - base)}


def as_dict(x) -> dict:
    return asdict(x)
