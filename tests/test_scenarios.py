"""Small allocations with hand-computable optima for both papers."""

import numpy as np
import pytest

import pyqallocation as qa

PLANES = [[[-1, 1]], [[-2, 2]]]
OBSERVED = [[6], [4]]


@pytest.mark.parametrize(
    "allow_exit, budgets, optimum, survivors",
    [
        (False, None, 14, 4),  # 2025, (6)
        (True, None, 18, 1),  # (7)
        (False, OBSERVED, 8, 4),  # (8)
        (True, OBSERVED, 11, 2),  # (9)
        (True, "equal", 12, 2),  # 2026, (5) with (6)
    ],
)
def test_paper_scenarios(allow_exit, budgets, optimum, survivors):
    result = qa.maximize_output(
        PLANES,
        [10],
        [2, 2],
        allow_exit=allow_exit,
        group_resources=budgets,
        use_all=not allow_exit,
        allow_negative_output=True,
    )
    assert result.objective == pytest.approx(optimum)
    assert result.active.sum() == survivors
    np.testing.assert_array_equal(result.groups, [0, 0, 1, 1])
    assert np.all(result.inputs[~result.active] == 0)
    assert np.all(result.outputs[~result.active] == 0)
    if budgets is not None:
        used = np.bincount(result.groups, weights=result.inputs[:, 0])
        np.testing.assert_allclose(used, [5, 5] if budgets == "equal" else [6, 4])


def test_exact_exhaustion_even_for_flat_technology_and_empty_groups():
    result = qa.maximize_output(
        [[[1, 0]], [[2, 0]], [[3, 0]]],
        [7],
        [1, 0, 2],
        group_resources=[[2], [0], [5]],
        use_all=True,
    )
    np.testing.assert_allclose(result.inputs[:, 0], [2, 2.5, 2.5])
    assert result.active.all()
    with pytest.raises(qa.OptimizationError, match="empty group"):
        qa.maximize_output(PLANES, [2], [1, 0], group_resources="equal", use_all=True)


def test_negative_intercepts_and_exit_of_an_entire_group():
    planes = [[[-100, 1]], [[-1, 1], [4, 0]]]
    with pytest.raises(qa.OptimizationError):
        qa.maximize_output(planes, [10], [1, 3])
    result = qa.maximize_output(planes, [10], [1, 3], allow_exit=True)
    assert result.objective == pytest.approx(8)
    assert result.active.sum() == 2
    np.testing.assert_allclose(result.inputs[:, 0], [0, 5, 5, 0])
    np.testing.assert_allclose(result.outputs, [0, 4, 4, 0])
    all_exit = qa.maximize_output([[[-100, 1]]], [0], 3, allow_exit=True)
    assert not all_exit.active.any()
    assert all_exit.objective == 0


def test_observation_exit_releases_lower_bound_but_preserves_baseline_and_order():
    result = qa.reallocate(
        PLANES,
        [4, 0.2, 3],
        [4, 2, 1],
        [1, 0, 0],
        allow_exit=True,
        group_resources="observed",
    )
    np.testing.assert_array_equal(result.active, [True, False, True])
    np.testing.assert_allclose(result.inputs[:, 0], [4, 0, 3.2])
    np.testing.assert_allclose(result.outputs, [6, 0, 2.2])
    assert result.objective == pytest.approx(1.2)


def test_within_observed_groups_matches_pooled_budgets_without_adjustment_limits():
    result = qa.reallocate(
        PLANES,
        [2, 3, 2, 3],
        [1, 2, 1, 2],
        [1, 0, 1, 0],
        change_bounds=None,
        allow_exit=True,
        group_resources="observed",
    )
    assert result.outputs.sum() == pytest.approx(11)
    assert result.objective == pytest.approx(5)
    np.testing.assert_allclose(np.bincount(result.groups, result.inputs[:, 0]), [6, 4])


def test_imperfect_allocation_with_input_and_unit_specific_costs():
    result = qa.maximize_output(
        [[[0, 2, 1]]], [105, 55], 2, constraints=qa.AllocationConstraints(frictions=[0.05, 0.1])
    )
    np.testing.assert_allclose(result.inputs.sum(axis=0), [100, 50])
    assert result.objective == pytest.approx(250)
    individual = qa.maximize_output(
        [[[-1, 1]]],
        [10],
        2,
        constraints=qa.AllocationConstraints(frictions=[[0.25], [0]]),
        allow_exit=True,
    )
    np.testing.assert_allclose(individual.inputs[:, 0], [0, 10])
    np.testing.assert_array_equal(individual.active, [False, True])


def test_omitting_an_aggregate_constraint_and_fixing_an_input_are_distinct():
    result = qa.maximize_output(
        [[[0, 1, 0], [0, 0, 1]]],
        [1, 10],
        2,
        constraints=qa.AllocationConstraints(budgeted_inputs=[False, True]),
    )
    assert result.objective == pytest.approx(10)
    with pytest.raises(qa.OptimizationError, match="unbounded"):
        qa.maximize_output(
            [[[0, 1, 1]]],
            [1, 10],
            2,
            constraints=qa.AllocationConstraints(budgeted_inputs=[False, True]),
        )
    fixed = qa.reallocate(
        [[[0, 1, 1]], [[0, 2, 2]]],
        [[1, 2], [3, 4]],
        [0, 0],
        [0, 1],
        change_bounds=[(0, 0), (-1, 1)],
    )
    np.testing.assert_allclose(fixed.inputs, [[1, 0], [3, 6]])


def test_common_weights_on_total_activity_and_inputs():
    limits = qa.AllocationConstraints(
        weights=[[0.25], [0.75]], active_bounds=[[0.5, 1], [1.5, 3]], input_caps=[[2], [9]]
    )
    result = qa.maximize_output([[[-1, 1]]], [12], 4, allow_exit=True, constraints=limits)
    assert result.active.sum() == 2
    assert result.inputs.sum() == pytest.approx(8)
    assert result.objective == pytest.approx(6)


def test_per_unit_shares_and_input_ratios_with_exit():
    result = qa.maximize_output(
        [[[-1, 1, 0]]],
        [100, 6],
        3,
        allow_exit=True,
        constraints=qa.AllocationConstraints(max_shares=[0.04, 1], input_ratios=[(1, 0, 1, 2)]),
    )
    assert result.active.sum() == 2
    assert result.objective == pytest.approx(4)
    np.testing.assert_allclose(result.inputs.sum(axis=0), [6, 6])
    np.testing.assert_allclose(result.inputs[:, 1], result.inputs[:, 0])
    assert np.all(result.inputs[:, 0] <= 4 + 1e-8)


def test_emissions_exit_has_zero_emissions_and_preserves_output_floor():
    planes = [[[-1, 1, 1]]]
    pooled = qa.minimize_emissions(
        planes, [2], 2, output_target=4, emission_cap=6, allow_exit=True
    )
    observed = qa.reallocate_emissions(
        planes,
        [1, 1],
        [2, 2],
        [0, 0],
        change_bounds=None,
        emission_cap=6,
        group_resources="observed",
        allow_exit=True,
    )
    for result in (pooled, observed):
        assert result.objective == pytest.approx(3)
        assert result.active.sum() == 1
        assert result.outputs.sum() == pytest.approx(4)
        assert result.emissions[~result.active].sum() == 0


@pytest.mark.parametrize(
    "options",
    [
        {"constraints": qa.AllocationConstraints(frictions=-0.1)},
        {"constraints": qa.AllocationConstraints(frictions=[0.1, 0.2])},
        {"group_resources": [[10]]},
        {"group_resources": [[-1], [11]]},
        {"group_resources": [[2], [3]], "use_all": True},
        {"group_resources": "unknown"},
        {"constraints": qa.AllocationConstraints(max_shares=[1.1])},
        {"constraints": qa.AllocationConstraints(input_ratios=[(1, 0, 1, 2)])},
        {"constraints": qa.AllocationConstraints(budgeted_inputs=[False])},
        {"constraints": qa.AllocationConstraints(weights=[[1, 1]], active_bounds=[[1, 2]])},
    ],
)
def test_bad_scenario_parameters(options):
    with pytest.raises(ValueError):
        qa.maximize_output(PLANES, [10], 4, **options)


def test_arbitrary_input_columns_and_multiple_ratio_constraints():
    constraints = qa.AllocationConstraints(input_ratios=[(2, 0, 1, 2), (1, 2, 2, 3)])
    result = qa.maximize_output([[[0, 0, 0, 1]]], [3, 10, 15], 2, constraints=constraints)
    assert result.objective == pytest.approx(5)
    assert result.inputs[:, 0].sum() >= 2.5 - 1e-8
    np.testing.assert_allclose(result.inputs[:, 1:].sum(axis=0), [10, 5])


def test_subset_limits_cross_quantile_groups_and_keep_unit_order():
    constraints = qa.AllocationConstraints(
        weights=[[1, 0, 1, 0], [0, 1, 0, 1]],
        active_bounds=[[1, 1], [1, 1]],
        input_caps=[[2], [4]],
    )
    result = qa.maximize_output(PLANES, [10], [2, 2], allow_exit=True, constraints=constraints)
    assert result.objective == pytest.approx(8)
    np.testing.assert_array_equal(result.active, [False, False, True, True])
    np.testing.assert_allclose(result.inputs[:, 0], [0, 0, 2, 4])


def test_constraints_work_for_observed_units_and_emissions():
    constraints = qa.AllocationConstraints(
        weights=[[1, 0]], input_caps=[[2]], active_bounds=[[1, 1]]
    )
    result = qa.reallocate(
        [[[0, 1]]], [4, 4], [1, 1], [0, 0], change_bounds=(-1, 0), constraints=constraints
    )
    assert result.objective == pytest.approx(4)
    result = qa.reallocate_emissions(
        [[[0, 1, 1]]], [4, 4], [4, 4], [0, 0], change_bounds=(-1, 0), constraints=constraints
    )
    assert result.objective == pytest.approx(2)
    result = qa.minimize_emissions(
        [[[0, 1, 1]]],
        [8],
        2,
        output_target=8,
        emission_cap=5,
        constraints=qa.AllocationConstraints(input_caps=[[6]]),
    )
    assert result.objective == pytest.approx(2)
