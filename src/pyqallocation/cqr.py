"""Standard full-constraint convex quantile regression."""

import numpy as np
import pyomo.environ as pyo
from pyomo.solvers.plugins.solvers.persistent_solver import PersistentSolver

from ._core import OptimizationError, local_solver, solve
from ._quantile import (
    DEFAULT_TOL,
    FitDiagnostics,
    QuantileFit,
    fitted_frontier,
    gaps,
    regression,
    solution,
    support,
)


def fit_quantiles_cqr(y, x, quantiles=10, *, solver="highs", tol=DEFAULT_TOL) -> QuantileFit:
    """Fit conventional CQR with all n(n-1) inequalities and one solve per quantile."""
    m, y, x, levels = regression(y, x, quantiles, tol)
    rows = range(len(y))

    def rule(m, i, h):
        return pyo.Constraint.Skip if i == h else support(m, x, i, h)

    m.support = pyo.Constraint(rows, rows, rule=rule)
    engine = local_solver(solver)
    if isinstance(engine, PersistentSolver):
        engine.set_instance(m)

    planes, residuals, diagnostics = [], [], []
    for tau in levels:
        m.tau.set_value(float(tau))
        if isinstance(engine, PersistentSolver):
            engine.set_objective(m.loss)
        solve(m, engine)
        fitted, beta = solution(m, x)
        worst = max(float(block.max()) for _, block in gaps(x, fitted, beta))
        if worst > tol:
            raise OptimizationError(f"CQR at {tau:g} exceeds tol={tol:g} with gap {worst:g}.")
        p, r = fitted_frontier(m, x, y, fitted, beta)
        planes.append(p)
        residuals.append(r)
        diagnostics.append(FitDiagnostics(1, len(m.support), worst))
    return QuantileFit(
        levels, tuple(planes), np.column_stack(residuals), "cqr", tuple(diagnostics)
    )
