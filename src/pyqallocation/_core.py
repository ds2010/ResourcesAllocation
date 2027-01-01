"""Shared data checks and local LP and MILP solvers."""

import numpy as np
import pyomo.environ as pyo


class OptimizationError(RuntimeError):
    """The solver was unavailable or did not report an optimal solution."""


def array(values, name, ndim, *, nonnegative=False):
    data = np.asarray(values, dtype=float)
    if data.ndim != ndim or not data.size or not np.isfinite(data).all():
        raise ValueError(f"{name} must be a nonempty, finite {ndim}D array.")
    if nonnegative and (data < 0).any():
        raise ValueError(f"{name} must be nonnegative.")
    return data


def observations(y, x):
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    x = array(x, "x", 2, nonnegative=True)
    y = array(y, "y", 1)
    if len(x) != len(y):
        raise ValueError("x and y must have the same number of observations.")
    return y, x


def local_solver(solver, *, integer=False):
    engine = pyo.SolverFactory(solver)
    if not engine.available(exception_flag=False):
        raise OptimizationError(f"Solver {solver!r} is unavailable. Try solver='highs'.")
    if solver in ("highs", "appsi_highs"):
        engine.options["primal_feasibility_tolerance"] = 1e-9
        engine.options["dual_feasibility_tolerance"] = 1e-9
        if integer:
            engine.options["mip_feasibility_tolerance"] = 1e-9
            engine.options["mip_rel_gap"] = 1e-8
            engine.options["mip_abs_gap"] = 1e-10
    if solver in ("mosek", "mosek_direct", "mosek_persistent"):
        if integer:
            engine.options["dparam.mio_tol_feas"] = 1e-9
            engine.options["dparam.mio_tol_abs_relax_int"] = 1e-9
            engine.options["dparam.mio_tol_rel_gap"] = 1e-8
        else:
            for key in ("basis_tol_x", "basis_tol_s"):
                engine.options[f"dparam.{key}"] = 1e-9
            for key in ("intpnt_tol_pfeas", "intpnt_tol_dfeas", "intpnt_tol_rel_gap"):
                engine.options[f"dparam.{key}"] = 1e-10
    return engine


def solve(model, engine):
    result = engine.solve(model, load_solutions=False)
    if not pyo.check_optimal_termination(result):
        raise OptimizationError(f"{model.name}: {result.solver.termination_condition}")
    model.solutions.load_from(result)
