import pytest
from mcaq_yolo.scripts.precision_gradient_audit import synthetic_precision, mapper_curve


def test_fractional_precision_derivative_on_open_intervals_and_boundaries():
    result=synthetic_precision()
    assert result["max_analytic_error"]<1e-6
    assert result["max_fd_error"]<3e-5
    assert any(abs(v)>1e-6 for v in result["autograd_grad"])
    assert result["cap_task_gradient"]==result["tied_adjacent_gradient"]==0
    assert result["warmup_gradient"]==0
    assert result["cap_budget_gradient"]==8
    knot=result["integer_knot"]
    assert knot["autograd_derivative"]==pytest.approx(knot["right_fd"],abs=1e-4)


def test_positive_mapper_is_monotonic_but_bias_changes_range_and_gain():
    result=mapper_curve(42)
    assert result["unshifted"]["monotonic"] and result["shifted"]["monotonic"]
    assert result["shifted"]["max_dbit_dcomplexity"]>result["unshifted"]["max_dbit_dcomplexity"]
    values=result["same_complexity_different_tiles"]
    assert values[0]==pytest.approx(values[1],abs=1e-5)
