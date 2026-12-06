import copy
import pathlib
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from braca.adapters import BudgetedConv2d, BudgetedLinear, trainable_parameters  # noqa: E402

pytestmark = pytest.mark.torch


def test_linear_lowrank_base_matches_truncation():
    torch.manual_seed(0)
    lin = torch.nn.Linear(12, 9)
    m = BudgetedLinear(lin.weight, lin.bias, "lowrank", k=3, r=0)
    W = lin.weight.detach().double().numpy()
    u, s, vt = np.linalg.svd(W, full_matrices=False)
    W3 = (u[:, :3] * s[:3]) @ vt[:3]
    assert np.allclose(m.merge().double().numpy(), W3, atol=1e-5)
    x = torch.randn(5, 12)
    assert torch.allclose(m(x), x @ m.merge().T + lin.bias, atol=1e-5)


def test_zero_rank_base_and_adapter():
    lin = torch.nn.Linear(6, 4)
    m = BudgetedLinear(lin.weight, lin.bias, "lowrank", k=0, r=0)
    x = torch.randn(3, 6)
    assert torch.allclose(m(x), lin.bias.expand(3, 4))
    assert trainable_parameters(m) == 4  # bias only


def test_adapter_starts_at_zero_and_counts():
    lin = torch.nn.Linear(10, 8)
    m = BudgetedLinear(lin.weight, lin.bias, "dense", r=2)
    x = torch.randn(4, 10)
    assert torch.allclose(m(x), lin(x), atol=1e-6)
    assert trainable_parameters(m) == 2 * (10 + 8) + 8


def test_finite_difference_gradient_adapter():
    torch.manual_seed(1)
    lin = torch.nn.Linear(5, 4).double()
    m = BudgetedLinear(lin.weight, lin.bias, "lowrank", k=2, r=2).double()
    with torch.no_grad():
        m.B.normal_()
    x = torch.randn(7, 5, dtype=torch.double)
    f = lambda: (m(x) ** 2).sum()  # noqa: E731
    loss = f()
    loss.backward()
    g = m.A.grad.clone()
    eps = 1e-6
    num = torch.zeros_like(g)
    for idx in np.ndindex(*g.shape):
        with torch.no_grad():
            m.A[idx] += eps
            fp = f().item()
            m.A[idx] -= 2 * eps
            fm = f().item()
            m.A[idx] += eps
        num[idx] = (fp - fm) / (2 * eps)
    assert torch.allclose(g, num, atol=1e-6)


def test_sparse_projection_exact_nnz():
    lin = torch.nn.Linear(8, 8)
    m = BudgetedLinear(lin.weight, lin.bias, "dense", sparse_nnz=5)
    with torch.no_grad():
        m.S.normal_()
    m.project_sparse()
    assert int((m.S != 0).sum()) == 5


def test_conv_lowrank_matches_dense_at_full_rank():
    torch.manual_seed(2)
    conv = torch.nn.Conv2d(4, 6, 3, padding=1, bias=True)
    full = BudgetedConv2d(conv, "lowrank", k=6, r=0)  # rank 6 = min(6, 36): exact
    x = torch.randn(2, 4, 8, 8)
    assert torch.allclose(full(x), conv(x), atol=1e-4)
    low = BudgetedConv2d(conv, "lowrank", k=2, r=3)
    assert low(x).shape == conv(x).shape
    assert torch.allclose(low.adapter_update(), torch.zeros(6, 36))


def test_tabular_partition_disjoint():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
    try:
        import tabular
    except Exception as e:  # pragma: no cover
        pytest.skip(f"tabular import failed: {e}")
    d = tabular.make_partition("wdbc", 0, noise=0.25)
    rows = lambda t: {tuple(np.round(r, 6)) for r in t[0].numpy()}  # noqa: E731
    sets = [rows(d[k]) for k in ("pool", "val", "test")]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert d["sizes"]["test"] == 80


def test_new_base_modes_and_audit():
    from braca.budget import audit_model, split_for_matrix

    torch.manual_seed(3)
    lin = torch.nn.Linear(10, 8)
    W = lin.weight.detach().double().numpy()
    s = np.linalg.svd(W, compute_uv=False)
    rnd = BudgetedLinear(lin.weight, lin.bias, "lowrank_random", k=3, seed=1)
    # random-direction base keeps the pretrained singular values
    assert np.allclose(np.linalg.svd(rnd.merge().double().numpy(), compute_uv=False)[:3], s[:3], atol=1e-5)
    tr = BudgetedLinear(lin.weight, lin.bias, "lowrank_trainable", k=3)
    assert trainable_parameters(tr) == 3 * (10 + 8) + 8
    q = BudgetedLinear(lin.weight, lin.bias, "quant", bits=8)
    assert (q.Wd - lin.weight).abs().max() <= lin.weight.abs().max() / 127 / 2 + 1e-6
    rep = audit_model(tr)
    assert rep["trainable_parameters"] == 3 * 18 + 8 and rep["optimizer_state_bytes"] == 2 * 4 * (3 * 18 + 8)
    plan = split_for_matrix(100, 50, 150 * 4 * 10, 0.7)
    assert plan["rank_budget_K"] == 10 and plan["base_rank_k"] == 7 and plan["adapter_rank_r"] == 3
