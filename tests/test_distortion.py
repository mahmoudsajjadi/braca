"""Output-distortion score used for the weight-error/accuracy association (experiments/distortion_link.py)."""
import json
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
import distortion_link as dl  # noqa: E402

pytestmark = pytest.mark.torch


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.a = torch.nn.Conv2d(4, 6, 3, bias=False)
        self.b = torch.nn.Conv2d(6, 5, 1, bias=False)


def _score(net, C, plan, method="svd_then_lora_r4"):
    row = {"plan": json.dumps(plan), "method": method, "seed": 0, "bits": 4}
    return dl.distortions(net, C, row)


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(dl, "DEV", "cpu")
    net = _Net()
    g = torch.Generator().manual_seed(1)
    C = {}
    for n, d in (("a", 36), ("b", 6)):
        X = torch.randn(200, d, generator=g)
        C[n] = X.T @ X / 200
    return net, C


def test_dense_is_zero_and_rank_zero_is_one(setup):
    net, C = setup
    d0, g0 = _score(net, C, {"a": [0, 4, True], "b": [0, 4, True]})
    assert d0 == pytest.approx(0.0, abs=1e-12) and g0 == pytest.approx(0.0, abs=1e-12)
    d1, g1 = _score(net, C, {"a": [0, 4, False], "b": [0, 4, False]})
    assert d1 == pytest.approx(1.0) and g1 == pytest.approx(1.0)


def test_truncation_monotone_in_rank(setup):
    net, C = setup
    vals = [_score(net, C, {"a": [k, 0, False], "b": [min(k, 5), 0, False]})[0] for k in range(0, 7)]
    assert all(a >= b - 1e-9 for a, b in zip(vals, vals[1:]))
    assert vals[-1] == pytest.approx(0.0, abs=1e-6)


def test_quantization_error_decreases_with_bits(setup):
    net, C = setup
    plan = {"a": [0, 4, True], "b": [0, 4, True]}
    errs = [dl.distortions(net, C, {"plan": json.dumps(plan), "method": "quant_then_lora_r4", "seed": 0, "bits": b})[0]
            for b in (2, 4, 8)]
    assert errs[0] > errs[1] > errs[2] > 0
