"""Persistent solver for large-sample convex quantile regression."""

from numbers import Integral

import numpy as np
import pyomo.environ as pyo
from pyomo.solvers.plugins.solvers.persistent_solver import PersistentSolver

from ._cnlsg import initial_pairs, separate
from ._core import OptimizationError, local_solver, solve
from ._quantile import (
    DEFAULT_TOL,
    FitDiagnostics,
    QuantileFit,
    fitted_frontier,
    regression,
    solution,
    support,
)


def _persistent_solver(name, model):
    if name in ("mosek", "gurobi", "cplex"):
        name += "_persistent"
    engine = local_solver(name)
    if (
        not isinstance(engine, PersistentSolver)
        and not getattr(engine, "is_persistent", lambda: False)()
    ):
        raise OptimizationError(
            f"Solver {name!r} is not persistent. Try solver='highs' for large samples."
        )
    engine.set_instance(model)
    # Only explicitly added cuts can change. Skip full constraint rescans.
    updates = getattr(getattr(engine, "config", None), "auto_updates", None)
    if updates is None:
        updates = getattr(engine, "update_config", None)
    if updates is not None:
        updates.check_for_new_or_removed_constraints = False
        updates.update_constraints = False
    return engine


def _add_cuts(m, x, pairs, engine):
    added = []
    for i, h in pairs:
        if (i, h) not in m.support:
            m.support[i, h] = support(m, x, i, h)
            added.append(m.support[i, h])
    if not added:
        return False
    if hasattr(engine, "add_constraints"):
        engine.add_constraints(added)
    else:
        for constraint in added:
            engine.add_constraint(constraint)
    return True


def check_large_options(max_iter, percentile):
    if not isinstance(max_iter, Integral) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be between 0 and 100.")


def fit_quantiles_large(
    y, x, quantiles=10, *, solver="highs", tol=DEFAULT_TOL, max_iter=200, percentile=3.0
) -> QuantileFit:
    """Fit CQR by generating supporting inequalities on one persistent solver.

    Seed cyclic successors and neighbors within the distance percentile.
    Retain valid cuts across levels. Each level allows at most max_iter solves.
    """
    check_large_options(max_iter, percentile)
    m, y, x, levels = regression(y, x, quantiles, tol)
    m.support = pyo.Constraint(pyo.Any)
    for i, h in initial_pairs(x, y, percentile):
        if (i, h) not in m.support:
            m.support[i, h] = support(m, x, i, h)
    engine = _persistent_solver(solver, m)

    planes, residuals, diagnostics = [], [], []
    for tau in levels:
        m.tau.set_value(float(tau))
        if isinstance(engine, PersistentSolver):
            engine.set_objective(m.loss)
        for iteration in range(1, max_iter + 1):
            solve(m, engine)
            fitted, beta = solution(m, x)
            worst, cuts = separate(x, fitted, beta, tol)
            if worst <= tol:
                break
            if iteration == max_iter or not _add_cuts(m, x, cuts, engine):
                raise OptimizationError(
                    f"Quantile {tau:g} did not converge after {iteration} solves. "
                    f"Maximum violation {worst:.6g} exceeds tol={tol:g}."
                )
        p, r = fitted_frontier(m, x, y, fitted, beta)
        planes.append(p)
        residuals.append(r)
        diagnostics.append(FitDiagnostics(iteration, len(m.support), worst))
    return QuantileFit(
        levels, tuple(planes), np.column_stack(residuals), "large", tuple(diagnostics)
    )
