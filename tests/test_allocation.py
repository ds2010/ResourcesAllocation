import numpy as np
import pytest

import pyqallocation as qa
from pyqallocation.legacy import LP, LPb, LPnew


def test_exact_counts_and_legacy_rounding():
    planes = [[[1, 0, 0]], [[2, 0, 0]]]
    result = qa.maximize_output(planes, [0, 0], 3)
    np.testing.assert_array_equal(result.groups, [0, 0, 1])
    assert result.objective == 4
    assert result.emissions is None
    assert LP(planes, (0, 0, 3)) == 6


def test_all_planes_apply_and_groups_can_be_empty():
    planes = [[[0, 2], [3, 0]], [[100, 10]], [[0, 1]]]
    result = qa.maximize_output(planes, [5], [2, 0, 1])
    np.testing.assert_array_equal(result.groups, [0, 0, 2])
    np.testing.assert_allclose(result.inputs[:, 0], [1.5, 1.5, 2])
    np.testing.assert_allclose(result.outputs, [3, 3, 2])
    assert result.objective == pytest.approx(8)


def test_emissions_and_infeasible_target():
    planes = [[[0, 2, 1, 2]]]
    result = qa.minimize_emissions(planes, [2, 3], 4, output_target=11, emission_cap=5)
    assert result.objective == pytest.approx(2)
    assert result.emissions.sum() == pytest.approx(2)
    assert result.outputs.sum() >= 11 - 1e-8
    np.testing.assert_allclose(result.inputs.sum(axis=0), [2, 3])
    with pytest.raises(qa.OptimizationError, match="infeasible"):
        qa.minimize_emissions(planes, [2, 3], 4, output_target=11, emission_cap=1)


def test_reallocation_preserves_order_and_separates_fit_from_gain():
    planes = [[[0, 1, 1]], [[0, 2, 1]]]
    x, y = np.array([[10, 5], [10, 5]]), [23, 14]
    fixed = qa.reallocate(planes, x, y, [1, 0], change_bounds=(0, 0))
    result = qa.reallocate(planes, x, y, [1, 0])
    assert fixed.objective == pytest.approx(3)
    assert result.objective - fixed.objective == pytest.approx(1)
    np.testing.assert_array_equal(result.groups, [1, 0])
    np.testing.assert_allclose(result.inputs[:, 0], [11, 9])
    np.testing.assert_allclose(result.inputs.sum(axis=0), x.sum(axis=0))
    assert result.outputs.sum() == pytest.approx(41)
    assert np.all(result.inputs >= x * 0.9 - 1e-8)
    assert np.all(result.inputs <= x * 1.3 + 1e-8)
    expanded = qa.reallocate(planes, x, y, [1, 0], resources=x.sum(axis=0) * 1.01)
    assert expanded.objective == pytest.approx(4.5)


def test_output_domain_and_zero_initial_inputs():
    planes = [[[-1, 1, 0]]]
    with pytest.raises(qa.OptimizationError):
        qa.reallocate(planes, [[0, 1]], [2], [0])
    assert LPnew(planes, (0, 1), {0: [[0, 1]]}, {0: [2]}) == pytest.approx(-3)


def test_legacy_objectives_against_original_pyomo_models():
    # Identical synthetic data and HiGHS solver for all three original scripts.
    rng = np.random.default_rng(9)
    planes = [rng.uniform(0.2, 2, (2 + i % 3, 3)) for i in range(10)]
    ep = [np.column_stack([p, rng.uniform(0.5, 1, len(p))]) for p in planes]
    x = {i: rng.uniform(1, 4, (i % 3, 2)).tolist() for i in range(10)}
    y = {i: rng.uniform(4, 8, i % 3).tolist() for i in range(10)}
    assert LP(planes, (12, 14, 23)) == pytest.approx(61.18679955491486, abs=1e-8)
    assert LPb(ep, (12, 14, 500, 110, 23)) == pytest.approx(51.7546483550363, abs=1e-8)
    assert LPnew(planes, (12, 14), x, y) == pytest.approx(3.6975445816327905, abs=1e-8)


@pytest.mark.parametrize("units", [0, -1, 1.5, [1, 2], [-1], [1.5], [0], True])
def test_invalid_counts(units):
    with pytest.raises(ValueError):
        qa.maximize_output([[[1, 1]]], [10], units)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="slope"):
        qa.maximize_output([[[1, 2]]], [10, 20], 2)
    with pytest.raises(ValueError, match="finite"):
        qa.maximize_output([[[np.nan, 2]]], [10], 1)
    with pytest.raises(ValueError, match="nonnegative"):
        qa.maximize_output([[[1, 2]]], [-1], 1)
    with pytest.raises(ValueError, match="zero-based"):
        qa.reallocate([[[1, 2]]], [1], [1], [1])
    with pytest.raises(ValueError, match="change_bounds"):
        qa.reallocate([[[1, 2]]], [1], [1], [0], change_bounds=(-2, 1))


@pytest.mark.parametrize("solver", ["highs", "appsi_highs"])
def test_tiny_marginal_product_under_large_input_supply(solver):
    result = qa.maximize_output([[[0, 1e-10]]], [1e9], 1, solver=solver)
    assert result.objective == pytest.approx(0.1)
    assert result.inputs.sum() == pytest.approx(1e9)


def test_explicit_persistent_solver_is_attached_before_solving(monkeypatch):
    from unittest.mock import Mock

    from pyqallocation import allocation

    engine = Mock(spec=allocation.PersistentSolver)
    monkeypatch.setattr(allocation, "local_solver", lambda *args, **kwargs: engine)

    def checked_solve(model, solver):
        assert solver is engine
        engine.set_instance.assert_called_once_with(model)
        allocation_solve(model, highs)

    highs = allocation.pyo.SolverFactory("highs")
    allocation_solve = allocation.solve
    monkeypatch.setattr(allocation, "solve", checked_solve)
    result = qa.maximize_output([[[-1, 1]]], [5], 2, allow_exit=True, solver="mosek_persistent")
    assert result.objective == pytest.approx(4)


def test_lpbnew_preserves_original_net_caps_and_ignores_b_y_placeholders():
    from pyqallocation.legacy import LPbnew

    planes = [[[0, 1, 1, 2]], [[0, 0, 0, 1]]]
    x = {0: [[10, 10, 50]], 1: []}
    y = {0: [32], 1: []}
    assert qa.LPbnew is LPbnew
    assert LPbnew(planes, (2, 0, 0, 999), x, y) == pytest.approx(5)
    assert LPbnew(planes, (0, 0, 100, 0), x, y) == pytest.approx(6)
    assert LPbnew(planes, (10, 10, 0, 0), x, y) == pytest.approx(3)
    with pytest.raises(ValueError, match="3 columns"):
        LPbnew(planes, (0, 0, 0, 0), {0: [[10, 10]], 1: []}, y)


def test_reallocate_emissions_observed_totals_cap_and_original_order():
    planes = [[[0, 1, 1]], [[0, 2, 2]]]
    args = (planes, [10, 10], [19, 18], [1, 0])
    result = qa.reallocate_emissions(*args)
    assert result.objective == pytest.approx(3)
    np.testing.assert_allclose(result.inputs[:, 0], [11, 9])
    np.testing.assert_allclose(result.emissions, [3, 0])
    np.testing.assert_allclose(result.outputs, [28, 9])
    with pytest.raises(qa.OptimizationError, match="infeasible"):
        qa.reallocate_emissions(*args, emission_cap=2)
    assert qa.reallocate_emissions(*args, output_target=30).objective == pytest.approx(0)
