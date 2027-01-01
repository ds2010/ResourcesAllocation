"""Additive convex quantile regression with variable returns to scale."""

from dataclasses import dataclass
from numbers import Integral
from warnings import warn

import numpy as np
import pyomo.environ as pyo

from ._core import OptimizationError, array, observations

DEFAULT_TOL = 1e-8


def assign_groups(residuals, *, tol=DEFAULT_TOL):
    """Count positive residuals per observation and cap at the last zero-based group."""
    r = array(residuals, "residuals", 2)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative.")
    if (np.diff(r, axis=1) > tol).any():
        warn(
            "Fitted quantiles cross. Check the residuals before interpreting groups.",
            UserWarning,
            stacklevel=2,
        )
    return np.minimum((r > tol).sum(axis=1), r.shape[1] - 1)


@dataclass(frozen=True)
class FitDiagnostics:
    """Number of LP solves, active support inequalities and worst gap in scaled output units."""

    iterations: int
    n_constraints: int
    max_violation: float


@dataclass(frozen=True)
class QuantileFit:
    """One matrix of supporting planes per quantile and signed residuals (n, Q)."""

    quantiles: np.ndarray
    planes: tuple[np.ndarray, ...]
    residuals: np.ndarray
    method: str
    diagnostics: tuple[FitDiagnostics, ...]

    @property
    def groups(self) -> np.ndarray:
        """Zero-based group of each observation, in the original input order."""
        return assign_groups(self.residuals)


def grid(quantiles):
    if isinstance(quantiles, Integral) and not isinstance(quantiles, bool):
        if quantiles < 1:
            raise ValueError("The number of quantiles must be positive.")
        return (np.arange(quantiles) + 0.5) / quantiles
    levels = array(quantiles, "quantiles", 1)
    if levels[0] <= 0 or levels[-1] >= 1 or (np.diff(levels) <= 0).any():
        raise ValueError("Quantiles must be strictly increasing and lie in (0, 1).")
    return levels


def regression(y, x, quantiles, tol):
    """Common regression variables and quantile loss, without support constraints."""
    levels = grid(quantiles)
    y, x = observations(y, x)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive.")
    rows, cols = map(range, x.shape)
    m = pyo.ConcreteModel(name="Convex quantile regression")
    # Preserve the original units for the neighborhood.
    # Rescale the LP to keep small differences visible to the solver.
    m.input_scale = np.ptp(x, axis=0)
    m.input_scale[m.input_scale == 0] = 1.0
    m.output_origin = float(y.min())
    m.output_scale = float(np.ptp(y)) or 1.0
    response = (y - m.output_origin) / m.output_scale
    m.f = pyo.Var(rows)
    m.beta = pyo.Var(rows, cols, domain=pyo.NonNegativeReals, initialize=0)
    m.pos = pyo.Var(rows, domain=pyo.NonNegativeReals)
    m.neg = pyo.Var(rows, domain=pyo.NonNegativeReals)
    m.balance = pyo.Constraint(
        rows, rule=lambda m, i: m.f[i] + m.pos[i] - m.neg[i] == response[i]
    )
    m.tau = pyo.Param(mutable=True, initialize=float(levels[0]))
    m.loss = pyo.Objective(expr=m.tau * sum(m.pos.values()) + (1 - m.tau) * sum(m.neg.values()))
    return m, y, x, levels


def support(m, x, i, h):
    delta = (x[i] - x[h]) / m.input_scale
    offset = sum(m.beta[h, j] * dx for j, dx in enumerate(delta))
    return m.f[i] <= m.f[h] + offset


def solution(m, x):
    fitted = np.array([v.value for v in m.f.values()])
    beta = np.array([v.value for v in m.beta.values()]).reshape(x.shape)
    return fitted, beta / m.input_scale


def fitted_frontier(m, x, y, fitted, beta):
    """Compute residuals from the exact same envelope used for allocation."""
    fitted = fitted * m.output_scale + m.output_origin
    beta = beta * m.output_scale
    alpha = fitted - (beta * x).sum(axis=1)
    planes = np.unique(np.column_stack((alpha, beta)), axis=0)
    residuals = np.empty_like(y)
    block = max(1, 1_000_000 // len(planes))
    for start in range(0, len(y), block):
        rows = slice(start, start + block)
        values = planes[:, 0] + x[rows] @ planes[:, 1:].T
        residuals[rows] = y[rows] - values.min(axis=1)
    if not np.isfinite(residuals).all():
        raise OptimizationError("Non-finite fitted values. Rescale the input and output data.")
    return planes, residuals


def gaps(x, fitted, beta):
    """Yield blocks of signed support violations for a feasibility check."""
    # Bound temporary arrays even when the number of observations is large.
    block = max(1, min(128, 1_000_000 // len(x)))
    for start in range(0, len(x), block):
        rows = slice(start, start + block)
        gap = fitted[rows, None] - fitted
        for j in range(x.shape[1]):
            gap -= (x[rows, j, None] - x[:, j]) * beta[:, j]
        yield start, gap
