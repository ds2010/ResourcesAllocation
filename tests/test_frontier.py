import numpy as np
import pytest

import pyqallocation as qa


def test_empirical_quantiles_and_groups():
    # The common input makes this an ordinary sample quantile problem.
    y = np.array([3, 1, 5, 2, 4])
    fit = qa.fit_quantiles(y[:, None], np.ones(5), [0.1, 0.5, 0.9])
    np.testing.assert_allclose(fit.residuals, y[:, None] - [1, 3, 5])
    np.testing.assert_array_equal(fit.groups, [1, 0, 2, 1, 2])


def test_planes_and_check_loss_match_reference():
    rng = np.random.default_rng(9)
    x = rng.integers(1, 10, (16, 2))
    y = rng.integers(1, 20, 16)
    fit = qa.fit_quantiles(y, x, [0.05, 0.35, 0.55, 0.95])
    for p, r in zip(fit.planes, fit.residuals.T):
        assert np.all(p[:, 1:] >= -1e-8)
        envelope = (p[:, 0] + x @ p[:, 1:].T).min(axis=1)
        np.testing.assert_allclose(envelope, y - r, atol=1e-8)
    # Reference optimal losses computed independently with pyStoNED CQR.
    r, tau = fit.residuals, fit.quantiles
    losses = np.maximum(tau * r, (tau - 1) * r).sum(axis=0)
    np.testing.assert_allclose(losses, [6.383333333333334, 36.95, 35.35, 4.35])


def test_default_grid_and_single_observation():
    fit = qa.fit_quantiles([7], [[1, 2]])
    np.testing.assert_allclose(fit.quantiles, np.arange(0.05, 1, 0.1))
    np.testing.assert_allclose(fit.residuals, np.zeros((1, 10)))
    assert all(np.isfinite(p).all() for p in fit.planes)


def test_residual_signs_ties_and_crossing():
    r = [[1, 1, 1], [-1, -1, -2], [2, 0, -1], [1e-10, 0, -1]]
    np.testing.assert_array_equal(qa.assign_groups(r), [2, 0, 1, 0])
    np.testing.assert_array_equal(qa.assign_groups(r, tol=0), [2, 0, 1, 1])
    with pytest.warns(UserWarning, match="cross"):
        np.testing.assert_array_equal(qa.assign_groups([[-1, 1, -2]]), [1])


@pytest.mark.parametrize("levels", [0, -1, [], [0], [1], [0.5, 0.5], [0.8, 0.2], [np.nan]])
def test_bad_grid(levels):
    with pytest.raises(ValueError):
        qa.fit_quantiles([1], [[2]], levels)


def test_invalid_observations():
    with pytest.raises(ValueError, match="same number"):
        qa.fit_quantiles([1, 2], [[1]])
    with pytest.raises(ValueError, match="nonnegative"):
        qa.fit_quantiles([1], [[-1]])
