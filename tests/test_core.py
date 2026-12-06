import numpy as np
import pytest

from braca import allocation, compression, memory, metrics, recovery, sensing


def rand_lowrank(m, n, r, rng):
    return rng.standard_normal((m, r)) @ rng.standard_normal((r, n))


# ---------------------------------------------------------------- compression
@pytest.mark.parametrize("m,n", [(7, 5), (5, 7), (6, 6)])
def test_truncate_shapes_rank_and_error(m, n):
    rng = np.random.default_rng(0)
    W = rng.standard_normal((m, n))
    s = np.linalg.svd(W, compute_uv=False)
    for k in range(0, min(m, n) + 1):
        Wk = compression.truncate(W, k)
        assert Wk.shape == (m, n)
        assert np.linalg.matrix_rank(Wk, tol=1e-9) == k
        assert np.isclose(np.linalg.norm(W - Wk), np.sqrt(np.sum(s[k:] ** 2)))
        assert np.isclose(compression.tail(W, k, "op"), s[k] if k < len(s) else 0.0)


def test_zero_and_full_rank():
    W = np.random.default_rng(1).standard_normal((4, 6))
    assert np.allclose(compression.truncate(W, 0), 0)
    assert np.allclose(compression.truncate(W, 4), W)
    assert np.allclose(compression.truncate(W, 10), W)  # clipped to min(m, n)


def test_eckart_young_nonuniqueness_regression():
    # identity: every rank-one projector is optimal (error 1)
    for theta in (0.0, 0.3, 1.2):
        u = np.array([[np.cos(theta)], [np.sin(theta)]])
        assert np.isclose(np.linalg.norm(np.eye(2) - u @ u.T), 1.0)
    assert np.isclose(compression.tail(np.eye(2), 1), 1.0)


def test_magnitude_prune_exact_nnz_with_ties():
    W = np.ones((4, 4))
    for nnz in (0, 3, 16):
        assert np.count_nonzero(compression.magnitude_prune(W, nnz)) == nnz


def test_whitened_truncation_identity_covariance_matches_svd():
    rng = np.random.default_rng(2)
    W = rng.standard_normal((6, 5))
    f = compression.whitened_truncate_factors(W, np.eye(5), 2, eps=1e-12)
    assert np.allclose(f.dense(), compression.truncate(W, 2), atol=1e-6)


# ---------------------------------------------------------------- memory
def test_lowrank_and_dense_bytes():
    assert memory.dense_bytes(10, 20) == 800
    assert memory.lowrank_bytes(10, 20, 3) == 360
    assert memory.lowrank_bytes(10, 20, 3, store_singular_values=True) == 372


def test_sparse_index_accounting():
    c = memory.sparse_bytes(128, 128, 1000, fmt="csr", index_dtype_bytes=4)
    assert c.value_bytes == 4000 and c.index_bytes == 4000 and c.metadata_bytes == 129 * 4
    c2 = memory.sparse_bytes(128, 128, 1000, fmt="coo")
    assert c2.index_bytes == 1000 * 2  # uint8 row + uint8 col (128 < 256)
    bm = memory.sparse_bytes(128, 128, 1000, fmt="bitmap")
    assert bm.metadata_bytes == 128 * 128 // 8
    best = memory.sparse_bytes(128, 128, 1000)
    assert best.total == min(c2.total, bm.total, memory.sparse_bytes(128, 128, 1000, fmt="csr").total)
    assert best.total > 1000 * 4  # indices are never free


def test_max_nnz_for_bytes_fits():
    for budget in (100, 5000, 40000):
        nnz = memory.max_nnz_for_bytes(64, 64, budget)
        assert memory.sparse_bytes(64, 64, nnz).total <= budget
        if nnz < 64 * 64:
            assert memory.sparse_bytes(64, 64, nnz + 1).total > budget


def test_training_state_bytes_adam():
    d = memory.training_state_bytes(1000, "adam")
    assert d["total"] == 4 * 4000


def test_layer_storage_sparse_includes_indices():
    L = memory.LayerStorage("x", 64, 64, "sparse", base_nnz=500, adapter_rank=2)
    b = L.bytes()
    assert b["base_indices"] + b["base_metadata"] > 0
    assert b["adapter_values"] == 128 * 2 * 4


# ---------------------------------------------------------------- theory
def test_sandwich_and_monotonicity_random():
    rng = np.random.default_rng(3)
    for _ in range(20):
        W0 = rng.standard_normal((12, 10)) @ np.diag(np.exp(-0.3 * np.arange(10)))
        rstar = int(rng.integers(1, 4))
        D = rand_lowrank(12, 10, rstar, rng) * 0.5
        Ws = W0 + D
        for K in range(rstar, 9):
            b = recovery.approximation_sandwich(W0, Ws, K, rstar)
            prev = np.inf
            for r in range(0, K + 1):
                e = recovery.split_approx_error(W0, Ws, K - r, r)
                assert e <= prev + 1e-9  # monotone in r
                prev = e
                assert e >= b["lower_unrestricted"] - 1e-9 >= b["lower_base"] - 2e-9
                if r >= rstar:
                    assert e <= b["upper_split_invariant"] + 1e-9
                else:
                    assert e >= recovery.lower_bound_rank_deficient(W0, D, K - r, r, rstar) - 1e-9


def test_merged_spectrum_split():
    base = np.array([10, 5, 3, 1.0])
    task = np.array([16.0, 4.0])  # squared gains
    assert allocation.merged_spectrum_split(base, task, 1) == (1, 0)  # 100 > 16
    assert allocation.merged_spectrum_split(base, task, 3) == (2, 1)  # 100, 25, 16
    assert allocation.merged_spectrum_split(base, task, 5) == (3, 2)  # +9, +4 (tie order)


# ---------------------------------------------------------------- sensing / recovery
@pytest.mark.parametrize("kind", ["gaussian", "rademacher", "entry", "rank_one"])
def test_operator_adjoint(kind):
    rng = np.random.default_rng(4)
    op = sensing.make(kind, 6, 5, 40, rng)
    X, v = rng.standard_normal((6, 5)), rng.standard_normal(40)
    assert np.isclose(np.dot(op(X), v), np.sum(X * op.adjoint(v)))
    sub = op.subset(np.arange(20))
    assert sub.N == 20 and sub(X).shape == (20,)


def test_svp_recovers_exact_lowrank():
    rng = np.random.default_rng(5)
    m = n = 16
    X = rand_lowrank(m, n, 2, rng)
    op = sensing.gaussian(m, n, 8 * 2 * (m + n), rng)
    D, obj, _ = recovery.rank_constrained_ls(op, op(X), 2, iters=500)
    assert metrics.rel_error(D, X) < 1e-4
    assert np.linalg.matrix_rank(D, tol=1e-8) <= 2


def test_rpca_exact_easy_case():
    rng = np.random.default_rng(6)
    n = 40
    L = rand_lowrank(n, n, 2, rng) / np.sqrt(n)
    S = np.zeros((n, n))
    mask = rng.random((n, n)) < 0.03
    S[mask] = rng.choice([-1.0, 1.0], mask.sum())
    Lh, Sh, _ = recovery.rpca_ialm(L + S)
    assert metrics.rel_error(Lh, L) < 1e-3


# ---------------------------------------------------------------- allocation
def make_layers():
    return [allocation.LayerSpec("a", 32, 16, np.linspace(10, 1, 16) ** 2, np.array([50.0, 1.0])),
            allocation.LayerSpec("b", 64, 64, np.linspace(5, 0.1, 64) ** 2, np.array([30.0, 20.0, 0.5]))]


def test_greedy_respects_budget_and_caps():
    for budget in (500, 2000, 8000, 30000):
        a = allocation.greedy_allocate(make_layers(), budget)
        assert a.used_bytes <= budget
        for L in make_layers():
            k, r, dense = a.ranks[L.name]
            assert k <= L.k_cap and r <= len(L.adapter_gains)
            assert allocation.layer_bytes(L, k, r, dense) >= 0
        tot = sum(allocation.layer_bytes(L, *a.ranks[L.name]) for L in make_layers())
        assert tot == a.used_bytes


def test_greedy_prefers_higher_gain_per_byte():
    layers = [allocation.LayerSpec("x", 10, 10, np.array([1.0, 0.5]), np.array([100.0]))]
    a = allocation.greedy_allocate(layers, 20 * 4)  # exactly one unit
    assert a.ranks["x"] == (0, 1, False)


def test_uniform_and_sequential_fit_budget():
    for budget in (3000, 10000, 40000):
        u = allocation.uniform_allocation(make_layers(), budget, 0.5)
        assert u.used_bytes <= budget
    s = allocation.sequential_allocation(make_layers(), 20000, adapter_rank=2)
    assert s.used_bytes <= 20000 and all(v[1] == 2 for v in s.ranks.values())


def test_probe_gains_noise_floor():
    rng = np.random.default_rng(7)
    D = rand_lowrank(20, 20, 2, rng)
    n1, n2 = 0.01 * rng.standard_normal((2, 20, 20))
    g = allocation.adapter_gains_from_probes(D + n1, D + n2)
    assert g["gains"][0] > 0 and g["gains"][1] > 0 and np.all(g["gains"][3:] == 0)


# ---------------------------------------------------------------- statistics, seeds
def test_paired_and_summary():
    a, b = np.array([1.0, 2, 3, 4]), np.array([0.5, 2, 2, 3])
    p = metrics.paired(a, b)
    assert p["wins"] == 3 and p["ties"] == 1 and np.isclose(p["mean"], 0.625)
    s = metrics.summarize(a)
    assert s["ci_low"] < s["mean"] < s["ci_high"]


def test_seed_reproducibility():
    x1 = sensing.gaussian(4, 4, 10, np.random.default_rng(9)).M
    x2 = sensing.gaussian(4, 4, 10, np.random.default_rng(9)).M
    assert np.array_equal(x1, x2)


def test_trunc_divergence_matches_finite_differences():
    rng = np.random.default_rng(11)
    for (m, n, r) in ((6, 4, 2), (5, 5, 3), (4, 7, 1)):
        X = rng.standard_normal((m, n))
        eps = 1e-6
        num = 0.0
        for i in range(m):
            for j in range(n):
                E = np.zeros((m, n))
                E[i, j] = eps
                num += (compression.truncate(X + E, r)[i, j] - compression.truncate(X - E, r)[i, j]) / (2 * eps)
        s = np.linalg.svd(X, compute_uv=False)
        assert np.isclose(recovery.trunc_divergence(s, r, m, n), num, rtol=1e-4)
        assert np.isclose(recovery.trunc_divergence(s, min(m, n), m, n), m * n)


def test_noise_sigma_median_estimate():
    rng = np.random.default_rng(12)
    R = rand_lowrank(80, 60, 2, rng) * 0.1 + 0.5 * rng.standard_normal((80, 60))
    assert abs(recovery.noise_sigma_median(R) - 0.5) < 0.05


def _exhaustive_layers(layers, budget):
    """Reference: enumerate every (k, r) per layer (prefix choices, min base rank respected)."""
    import itertools

    opts = []
    for L in layers:
        o = []
        for k in range(L.min_base_rank, L.k_cap + 1):
            for r in range(0, len(L.adapter_gains) + 1):
                cost = (L.m + L.n) * (k + r) * 4
                gain = float(np.sum(L.base_gains[:k]) + np.sum(L.adapter_gains[:r]))
                o.append((cost, gain))
        opts.append(o)
    best = 0.0
    for combo in itertools.product(*opts):
        if sum(c for c, _ in combo) <= budget:
            best = max(best, sum(g for _, g in combo))
    return best


def test_merged_split_equals_exhaustive():
    rng = np.random.default_rng(13)
    for _ in range(200):
        base = np.sort(rng.exponential(1, 10))[::-1]
        task = np.sort(rng.exponential(1, 6))[::-1] ** 2
        K = int(rng.integers(1, 12))
        k, r = allocation.merged_spectrum_split(base, task, K)
        val = np.sum(base[:k] ** 2) + np.sum(task[:r])
        best = max(np.sum(base[:K - rr] ** 2) + np.sum(task[:rr]) for rr in range(0, min(K, 6) + 1) if K - rr <= 10)
        assert np.isclose(val, best)


def test_greedy_within_one_item_of_exhaustive():
    rng = np.random.default_rng(14)
    for _ in range(25):
        layers = []
        for i in range(2):
            m, n = int(rng.integers(3, 8)), int(rng.integers(3, 8))
            bg = np.sort(rng.exponential(1, min(m, n)))[::-1]
            ag = np.sort(rng.exponential(1, 3))[::-1]
            layers.append(allocation.LayerSpec(f"l{i}", m, n, bg, ag, min_base_rank=1))
        budget = int(rng.integers(30, 160)) * 4
        try:
            a = allocation.greedy_allocate(layers, budget, allow_dense=False)
        except ValueError:
            continue
        g = sum(np.sum(L.base_gains[:a.k(L.name)]) + np.sum(L.adapter_gains[:a.r(L.name)]) for L in layers)
        opt = _exhaustive_layers(layers, budget)
        max_item = max(max(L.base_gains.max(), L.adapter_gains.max()) for L in layers)
        assert g <= opt + 1e-9 and g >= opt - max_item - 1e-9
