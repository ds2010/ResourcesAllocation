from unittest.mock import patch

import numpy as np
import pytest

import pyqallocation as qa
from pyqallocation._cnlsg import initial_pairs, separate
from pyqallocation._core import local_solver
from pyqallocation.frontier import _select_method


def test_method_boundary_and_overrides():
    assert _select_method("auto", 800) == "cqr"
    assert _select_method("auto", 801) == "large"
    assert _select_method("large", 800) == "large"
    assert _select_method("cqr", 801) == "cqr"


def test_independent_entry_points():
    x = np.arange(8) + 1
    y = [5, 1, 6, 2, 3, 5, 9, 10]
    with patch("pyqallocation.large.separate", side_effect=AssertionError):
        conventional = qa.fit_quantiles_cqr(y, x, [0.25])
    assert conventional.method == "cqr"
    assert conventional.diagnostics[0].iterations == 1
    assert conventional.diagnostics[0].n_constraints == 56
    with patch("pyqallocation.cqr.solve", side_effect=AssertionError):
        accelerated = qa.fit_quantiles_large(y, x, [0.25])
    assert accelerated.method == "large"
    assert accelerated.diagnostics[0].iterations > 1


def test_persistent_solver_is_attached_once_across_cuts_and_quantiles():
    engine = local_solver("highs")
    x = np.arange(801)
    y = 1000.0 * (x > 400) + np.sqrt(x)
    with (
        patch("pyqallocation.large.local_solver", return_value=engine),
        patch.object(engine, "set_instance", wraps=engine.set_instance) as attach,
        patch.object(engine, "add_constraints", wraps=engine.add_constraints) as add,
    ):
        fit = qa.fit_quantiles(y, x, [0.25, 0.75])
    assert fit.method == "large"
    assert attach.call_count == 1
    assert sum(d.iterations for d in fit.diagnostics) > len(fit.quantiles)
    assert any(
        call.args[0] and all(c.parent_component().name == "support" for c in call.args[0])
        for call in add.call_args_list
    )


def test_large_rejects_nonpersistent_backend():
    with (
        patch("pyqallocation.large.local_solver", return_value=object()),
        pytest.raises(qa.OptimizationError, match="persistent"),
    ):
        qa.fit_quantiles_large([1, 2], [1, 2], 1)


def test_cyclic_and_joint_distance_initialization():
    x = np.array([[0], [1], [3], [7]])
    y = np.array([0, 100, 0, 1])
    pairs = set(initial_pairs(x, y, 40))
    assert {(0, 1), (1, 2), (2, 3), (3, 0)} <= pairs
    assert (0, 2) in pairs  # closer than the successor in joint input-output space
    assert all(i != h for i, h in pairs)


def test_blocked_scan_keeps_ties_and_checks_later_rows():
    x = np.arange(135)[:, None]
    fitted = np.ones(135)
    fitted[2] = fitted[7] = 0
    fitted[-1] = 3
    worst, cuts = separate(x, fitted, np.zeros_like(x), tol=1.5)
    assert worst == 3
    assert cuts == [(134, 2), (134, 7)]


@pytest.mark.parametrize("solver", ["highs", "appsi_highs"])
def test_iterative_fit_matches_full_loss_and_every_inequality(solver):
    rng = np.random.default_rng(125)
    x = rng.uniform(1, 10, (32, 2))
    y = np.sqrt(x[:, 0] * x[:, 1]) + rng.normal(size=len(x))
    levels = [0.25, 0.5, 0.75]
    full = qa.fit_quantiles(y, x, levels, method="cqr")
    fit = qa.fit_quantiles(y, x, levels, method="large", solver=solver, tol=1e-7)

    def loss(r):
        return np.maximum(r * np.array(levels), r * (np.array(levels) - 1)).sum(axis=0)

    np.testing.assert_allclose(loss(fit.residuals), loss(full.residuals), atol=1e-7)
    assert fit.diagnostics[0].iterations > 1
    assert fit.diagnostics[-1].n_constraints < len(x) * (len(x) - 1)
    for stats, planes, r in zip(fit.diagnostics, fit.planes, fit.residuals.T):
        assert stats.max_violation <= 1e-7
        ceilings = planes[:, 0] + x @ planes[:, 1:].T
        np.testing.assert_allclose(ceilings.min(axis=1), y - r, atol=1e-7, rtol=0)


def test_auto_method_and_single_observation():
    assert qa.fit_quantiles([1], [1], 1).method == "cqr"
    single = qa.fit_quantiles([1], [1], 1, method="large")
    assert single.diagnostics[0].n_constraints == 0
    fit = qa.fit_quantiles(np.ones(801), np.arange(801), 1)
    assert fit.method == "large"
    assert fit.diagnostics[0].n_constraints < 801 * 800


def test_iteration_limit_never_returns_unverified_fit():
    with pytest.raises(qa.OptimizationError, match="did not converge"):
        qa.fit_quantiles(
            [5, 1, 6, 2, 3, 5, 9, 10], np.arange(8) + 1, [0.25], method="large", max_iter=1
        )


@pytest.mark.parametrize(
    "options",
    [
        {"percentile": -1},
        {"percentile": 110},
        {"tol": 0},
        {"max_iter": 0},
        {"max_iter": 2.1},
        {"method": "invalid"},
    ],
)
def test_invalid_algorithm_settings(options):
    with pytest.raises(ValueError):
        qa.fit_quantiles([1, 2], [1, 2], **options)


def test_groups_use_the_returned_envelope_even_at_loose_cut_tolerance():
    x = np.arange(1, 4)[:, None]
    y = np.array([1, 3, 9]) * 1e-5
    fit = qa.fit_quantiles_large(y, x, [0.25, 0.5, 0.75], tol=1)
    residuals = np.column_stack(
        [y - (p[:, 0] + x @ p[:, 1:].T).min(axis=1) for p in fit.planes]
    )
    np.testing.assert_allclose(fit.residuals, residuals, atol=1e-15)
    np.testing.assert_array_equal(fit.groups, qa.assign_groups(residuals))


@pytest.mark.parametrize("method", ["cqr", "large"])
@pytest.mark.parametrize("scale", [1e-10, 1e9])
def test_check_loss_under_changes_of_units(method, scale):
    rng = np.random.default_rng(125)
    x = rng.uniform(1, 10, (30, 2))
    y = np.sqrt(x[:, 0] * x[:, 1]) + rng.normal(size=len(x))
    levels = np.array([0.05, 0.5, 0.95])
    fit = qa.fit_quantiles(y * scale, x * [1e9, 1e-7], levels, method=method)
    r = fit.residuals / scale
    losses = np.maximum(r * levels, (levels - 1) * r).sum(axis=0)
    np.testing.assert_allclose(losses, [1.40093780, 7.60463826, 1.17904214], atol=1e-7)
