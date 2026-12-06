import numpy as np
import pytest
import torch

from braca import allocation, qbraca
from braca.adapters import BudgetedConv2d


def _layers(seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i, (m, n) in enumerate([(64, 576), (128, 1152), (256, 2304), (32, 288)]):
        bg = np.sort(rng.random(min(m, n)))[::-1]
        ag = np.sort(rng.random(12))[::-1] * bg[0]
        out.append(allocation.LayerSpec(f"l{i}", m, n, bg, ag, min_base_rank=1))
    return out


@pytest.mark.parametrize("q", [8, 4, 3, 2])
@pytest.mark.parametrize("budget", [20_000, 80_000, 400_000, 3_000_000])
def test_quant_allocation_respects_cap_and_accounting(q, budget):
    layers = _layers()
    plan, used = qbraca.greedy_allocate_quant(layers, budget, q)
    assert used <= budget
    assert used == sum(qbraca.layer_bytes(L.m, L.n, *plan[L.name], q) for L in layers)
    for L in layers:
        k, r, dense = plan[L.name]
        assert (dense and k == 0) or (not dense and 1 <= k <= L.k_cap)


def test_cheaper_base_buys_at_least_as_much_base_rank():
    layers = _layers(1)
    budget = 200_000
    fp32 = allocation.greedy_allocate(layers, budget)
    q4, _ = qbraca.greedy_allocate_quant(layers, budget, 4)
    k32 = sum(fp32.ranks[L.name][0] for L in layers)
    k4 = sum(v[0] for v in q4.values()) + sum(L.k_cap for L in layers if q4[L.name][2])
    assert k4 >= k32


def test_unit_costs():
    assert qbraca.base_unit_bytes(64, 576, 8) == 640 + 8
    assert qbraca.base_unit_bytes(64, 576, 4) == 320 + 8
    assert qbraca.dense_bytes(64, 576, 4) == 64 * 576 // 2 + 4 * 64


def test_factor_quantization_in_place():
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(16, 32, 3, bias=False)
    mod = BudgetedConv2d(conv, "lowrank", k=6, r=2)
    U0, V0 = mod.U.clone(), mod.V.clone()
    with torch.no_grad():
        qbraca.quantize_factors_(mod, 4, dense=False)
    assert mod.U.shape == U0.shape and mod.V.shape == V0.shape
    # 4-bit: at most 15 distinct magnitudes (plus sign) per row of V
    assert len(torch.unique(mod.V.view(6, -1)[0])) <= 16
    rel = float((mod.V - V0).norm() / V0.norm())
    assert 0 < rel < 0.2


# ---------------------------------------------------------------- quantized baselines (amendment 1.12)
@pytest.mark.parametrize("q", [8, 4, 2])
@pytest.mark.parametrize("rho", [0.0, 0.125, 0.25, 0.5])
def test_uniform_allocation_quant_fits_and_is_uniform(q, rho):
    layers = _layers()
    budget = 600_000
    plan, used = qbraca.uniform_allocation_quant(layers, budget, rho, q)
    assert used <= budget
    assert used == sum(qbraca.layer_bytes(L.m, L.n, *plan[L.name], q) for L in layers)
    totals = {plan[L.name][1] + (plan[L.name][0] if not plan[L.name][2] else 0) for L in layers if not plan[L.name][2]}
    assert len(totals) <= 1  # same total rank in every layer stored as factors
    for L in layers:
        k, r, dense = plan[L.name]
        assert (k == 0) if dense else (k <= qbraca.dense_cap_q(L.m, L.n, q))


def test_uniform_allocation_quant_uses_cheaper_units():
    layers = _layers()
    p32 = allocation.uniform_allocation(layers, 600_000, 0.25)
    p4, _ = qbraca.uniform_allocation_quant(layers, 600_000, 0.25, 4)
    assert sum(k + r for k, r, d in p4.values() if not d) >= sum(k + r for k, r, d in p32.ranks.values() if not d)


@pytest.mark.parametrize("q", [8, 4])
def test_sequential_allocation_quant(q):
    layers = _layers()
    plan, used = qbraca.sequential_allocation_quant(layers, 500_000, 4, q)
    assert used <= 500_000 and all(r == 4 for _, r, _ in plan.values())
    assert used == sum(qbraca.layer_bytes(L.m, L.n, *plan[L.name], q) for L in layers)
    with pytest.raises(ValueError):
        qbraca.sequential_allocation_quant(layers, 1_000, 4, q)


def test_sparse_bytes_q_and_max_nnz():
    from braca import memory

    m, n = 64, 576
    assert qbraca.sparse_bytes_q(m, n, 0, 4) == 0
    for nnz in (1, 100, 5000, m * n):
        c = min((memory.sparse_bytes(m, n, nnz, "fp32", f) for f in ("csr", "coo", "bitmap")), key=lambda c: c.index_bytes + c.metadata_bytes)
        assert qbraca.sparse_bytes_q(m, n, nnz, 4) == -(-nnz * 4 // 8) + c.index_bytes + c.metadata_bytes + 4 * m
    for budget in (0, 100, 4 * m + 10, 20_000, 200_000):
        k = qbraca.max_nnz_q(m, n, budget, 4)
        assert qbraca.sparse_bytes_q(m, n, k, 4) <= budget
        if k < m * n:
            assert qbraca.sparse_bytes_q(m, n, k + 1, 4) > budget
    assert qbraca.max_nnz_q(m, n, 10 ** 9, 4) == m * n
    assert qbraca.sparse_bytes_q(m, n, 9000, 4) < memory.sparse_bytes(m, n, 9000).total  # cheaper than fp32 values


def test_quantize_sparse_keeps_mask_and_levels():
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(8, 16, 3, bias=False)
    mod = BudgetedConv2d(conv, "sparse", r=2, base_nnz=300)
    mask = mod.Ws != 0
    with torch.no_grad():
        qbraca.quantize_sparse_(mod, 4)
    assert torch.equal((mod.Ws != 0) & ~mask, torch.zeros_like(mask))  # nothing outside the mask
    W = mod.Ws.view(16, -1)
    for row in W:
        nz = row[row != 0]
        if len(nz):
            assert len(torch.unique(nz.abs())) <= 8  # at most 2^(q-1) magnitudes per row


# ---------------------------------------------------------------- rank or precision (experiments/precision_bound.py)
@pytest.mark.parametrize("q", [8, 4, 3, 2])
@pytest.mark.parametrize("k", [1, 5, 20])
def test_quantized_base_error_bounds(q, k):
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
    from precision_bound import predicted_sq_error, quantized_error

    rng = np.random.default_rng(q * 100 + k)
    m, n = 48, 80
    W = rng.standard_normal((m, n)) @ np.diag(0.9 ** np.arange(n)) @ np.linalg.qr(rng.standard_normal((n, n)))[0]
    A, s, B = np.linalg.svd(W, full_matrices=False)
    tail = float(np.sum(s[k:] ** 2))
    head = float(np.sum(s[:k] ** 2))
    qmax = 2 ** (q - 1) - 1
    mu = m * np.max(A[:, :k] ** 2)
    nu = n * np.max(B[:k] ** 2)
    eps = (np.sqrt(mu) + np.sqrt(nu)) / (2 * qmax) + np.sqrt(k * mu * nu) / (4 * qmax ** 2)
    err = quantized_error(W, A, s, B, k, q)
    assert np.sqrt(tail) - 1e-9 <= err <= np.sqrt(tail) + eps * np.sqrt(head) + 1e-9  # Eckart-Young and rounding bound
    pred = np.sqrt(predicted_sq_error(A, s, B, k, q, tail))
    assert pred >= np.sqrt(tail)
    if q >= 4:
        assert abs(err / pred - 1) < 0.25  # high-resolution model is accurate at fine quantization
