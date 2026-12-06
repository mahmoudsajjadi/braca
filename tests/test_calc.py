import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from braca import calc, qbraca  # noqa: E402


def _tiny():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 16, 3), nn.ReLU(), nn.Conv2d(16, 32, 3), nn.ReLU(), nn.Conv2d(32, 64, 3),
                         nn.Flatten(), nn.Linear(64, 48), nn.ReLU(), nn.Linear(48, 10))


def _recompute(row, bits):
    m, n = row["shape"]
    if bits == 32:
        base = m * n * 4 if row["dense"] else (m + n) * row["k"] * 4
    else:
        base = qbraca.base_bytes_q(m, n, row["k"], row["dense"], bits)
    return base, (m + n) * row["r"] * 4


@pytest.mark.parametrize("bits", [32, 8, 4, 3, 2])
@pytest.mark.parametrize("frac", [0.15, 0.3, 0.6])
def test_plan_fits_budget_and_bytes_recompute(bits, frac):
    model = _tiny()
    layers = calc.compressible_layers(model)
    budget = int(frac * sum(m * n for _, _, m, n in layers) * 4) + calc.fixed_bytes(model, layers)
    p = calc.plan_model(model, budget, bits=bits, adapter_rank=2)
    assert p["total_bytes"] <= budget
    assert p["total_bytes"] == p["fixed_bytes"] + sum(r["base_bytes"] + r["adapter_bytes"] for r in p["layers"])
    for r in p["layers"]:
        assert (r["base_bytes"], r["adapter_bytes"]) == _recompute(r, bits)
        assert r["r"] == 2 and (r["dense"] or r["k"] >= 1)


def test_ends_are_fixed_by_default_and_fixed_bytes_count_them():
    model = _tiny()
    names = [r[0] for r in calc.compressible_layers(model)]
    assert names == ["2", "4", "6"]  # first conv and classifier stay fixed
    assert [r[0] for r in calc.compressible_layers(model, compress_ends=True)] == ["0", "2", "4", "6", "8"]
    assert [r[0] for r in calc.compressible_layers(model, exclude="^4$")] == ["2", "6"]
    expect = sum(p.numel() for p in model.parameters()) - sum(model[i].weight.numel() for i in (2, 4, 6))
    assert calc.fixed_bytes(model, calc.compressible_layers(model)) == 4 * expect


def test_lower_precision_retains_more_energy():
    model = _tiny()
    layers = calc.compressible_layers(model)
    budget = int(0.25 * sum(m * n for _, _, m, n in layers) * 4) + calc.fixed_bytes(model, layers)
    gains = {n: calc.weight_energy_gains(mod) for n, mod, _, _ in layers}

    def kept(bits):
        p = calc.plan_model(model, budget, bits=bits, adapter_rank=1)
        return sum(1.0 if r["dense"] else float(np.sum(gains[r["name"]][:r["k"]])) for r in p["layers"])

    assert kept(4) >= kept(8) >= kept(32)


def test_gains_mode_follows_adapter_gains():
    model = _tiny()
    layers = calc.compressible_layers(model)
    budget = int(0.3 * sum(m * n for _, _, m, n in layers) * 4) + calc.fixed_bytes(model, layers)
    base = {n: calc.weight_energy_gains(mod) for n, mod, _, _ in layers}
    none = {n: {"base": list(g), "adapter": []} for n, g in base.items()}
    big = {n: {"base": list(g), "adapter": [10.0] * 8} for n, g in base.items()}
    assert all(r["r"] == 0 for r in calc.plan_model(model, budget, 4, gains=none)["layers"])
    assert all(r["r"] == 8 for r in calc.plan_model(model, budget, 4, gains=big)["layers"])
    with pytest.raises(ValueError, match="no entry"):
        calc.plan_model(model, budget, 4, gains={})


def test_budget_errors():
    model = _tiny()
    with pytest.raises(ValueError, match="fixed storage"):
        calc.plan_model(model, 100, 4)
    layers = calc.compressible_layers(model)
    with pytest.raises(ValueError, match="too small"):
        calc.plan_model(model, calc.fixed_bytes(model, layers) + 64, 4, adapter_rank=4)
    with pytest.raises(ValueError, match="bits"):
        calc.plan_model(model, 10 ** 7, 16)


def test_cli_reproduces_paper_cap_and_prints(capsys):
    pytest.importorskip("torchvision")
    # ResNet-18 (CIFAR stem) at 10%: the paper's cap int(0.1 * dense conv values * 4) + fixed values * 4 = 4,567,233 B
    assert calc.main(["--model", "resnet18-cifar", "--budget-frac", "0.1", "--bits", "4", "--json"]) == 0
    p = json.loads(capsys.readouterr().out)
    assert p["budget_bytes"] == 4_567_233 and p["total_bytes"] <= p["budget_bytes"] and len(p["layers"]) == 19
    assert calc.main(["--model", "resnet18-cifar", "--budget-mib", "3.5", "--bits", "4"]) == 0
    text = capsys.readouterr().out
    assert "layer4.1.conv2" in text and "MiB of budget 3.500 MiB" in text
    assert calc.main(["--model", "resnet18-cifar", "--budget-mib", "0.5", "--bits", "4"]) == 2


def test_vit_tiny_layers_match_benchmark():
    p = calc.plan_model(calc.load_model("vit-tiny-cifar"), 3 * 2 ** 20, bits=4, adapter_rank=2)
    assert len(p["layers"]) == 48  # Q/K/V, attention output and two MLP maps in 12 blocks
    assert p["dense_compressible_fp32_bytes"] == 5_308_416 * 4
