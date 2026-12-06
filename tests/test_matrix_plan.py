import json

import pytest

from braca.calc import main
from braca.matrix_plan import plan_matrix


def case(**overrides):
    return dict({"rows": 32, "columns": 3, "budget_bytes": 160, "base_bits": 4,
                 "adapter_bits": 32, "singular_values": [4, 2, 1],
                 "adapter_gains": [0, 0, 0], "base_column_steps": [0.001]*3,
                 "base_row_steps": [0.001]*3}, **overrides)


def test_prediction_and_certificates():
    result = plan_matrix(case(base_column_error_norms=[.001]*3, base_row_error_norms=[.001]*3))
    assert result["base_rank"] == 3
    assert result["adapter_rank"] == 0
    assert result["bytes_used"] <= 160
    cross = result["crossover"]
    assert cross["fp32_rank"] == 1
    assert cross["predicted_better"]
    assert cross["pre_rounding"]["certified"]
    assert cross["a_posteriori"]["certified"]


def test_joint_split_and_absent_rounding_evidence():
    result = plan_matrix(case(adapter_gains=[30, 0, 0]))
    assert (result["base_rank"], result["adapter_rank"]) == (0, 1)
    assert result["crossover"]["a_posteriori"] is None


def test_cli_and_invalid_input(tmp_path, capsys):
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(case()), encoding="utf-8")
    assert main(["--matrix-plan", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["base_rank"] == 3
    with pytest.raises(ValueError, match="descending"):
        plan_matrix(case(singular_values=[1, 2, 3]))
