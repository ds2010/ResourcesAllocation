"""Resource allocation under quantile-specific linear technology constraints."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pyomo.environ as pyo
from numpy.typing import ArrayLike
from pyomo.solvers.plugins.solvers.persistent_solver import PersistentSolver

from ._core import OptimizationError, array, local_solver, observations, solve


@dataclass(frozen=True)
class AllocationResult:
    """Optimal levels in group order for pooled models or input order for reallocation."""

    objective: float
    inputs: np.ndarray
    outputs: np.ndarray
    groups: np.ndarray
    emissions: np.ndarray | None = None
    active: np.ndarray | None = None

    def __post_init__(self):
        if self.active is None:
            object.__setattr__(self, "active", np.ones(len(self.groups), dtype=bool))


@dataclass(frozen=True, kw_only=True)
class AllocationConstraints:
    """Optional restrictions shared by all allocation models.

    Use frictions for the additional budget cost per unit of input and
    max_shares to cap individual shares of supply. Each input_ratios row
    gives (numerator column, denominator column, lower, upper).
    weights has one row per aggregate constraint and one column per unit.
    A single column applies the same coefficient to every unit. active_bounds
    and input_caps restrict weighted counts and inputs, respectively.
    """

    frictions: ArrayLike = 0.0
    budgeted_inputs: ArrayLike | None = None
    max_shares: ArrayLike | None = None
    input_ratios: ArrayLike | None = None
    weights: ArrayLike | None = None
    active_bounds: ArrayLike | None = None
    input_caps: ArrayLike | None = None


def _weighted_limits(m, count, scales, p, constraints):
    bounds, caps = constraints.active_bounds, constraints.input_caps
    if bounds is None and caps is None:
        if constraints.weights is not None:
            raise ValueError("Supply active_bounds or input_caps with weights.")
        return
    weights = constraints.weights if constraints.weights is not None else [[1]]
    weights = array(weights, "weights", 2, nonnegative=True)
    if weights.shape[1] not in (1, len(count)):
        raise ValueError("Supply one weight per unit or a single common column.")
    if bounds is not None:
        bounds = array(bounds, "active_bounds", 2, nonnegative=True)
        if bounds.shape != (len(weights), 2) or (bounds[:, 0] > bounds[:, 1]).any():
            raise ValueError("Supply an ordered pair of active_bounds per weight row.")
    if caps is not None:
        caps = array(caps, "input_caps", 2, nonnegative=True)
        if caps.shape != (len(weights), p):
            raise ValueError("Supply input_caps per weight row and input.")
    m.weighted = pyo.ConstraintList()
    for k, w in enumerate(np.broadcast_to(weights, (len(weights), len(count)))):
        rows = np.flatnonzero(w)
        if bounds is not None:
            lo, hi = bounds[k]
            total = sum(w[i] * count[i] for i in rows)
            if pyo.is_constant(total):
                if not lo - 1e-9 <= total <= hi + 1e-9:
                    raise OptimizationError("Fixed active counts violate active_bounds.")
            else:
                m.weighted.add(pyo.inequality(lo, total, hi))
        if caps is not None and len(rows):
            for j in range(p):
                used = sum(w[i] * m.x[i, j] for i in rows)
                m.weighted.add(used <= caps[k, j] / scales[j])


def _sizes(units, q):
    if isinstance(units, Integral) and not isinstance(units, bool):
        if units < 1:
            raise ValueError("units must be positive.")
        size, extra = divmod(int(units), q)
        return size + (np.arange(q) < extra)
    sizes = np.asarray(units)
    if (
        sizes.shape != (q,)
        or sizes.dtype.kind not in "iu"
        or (sizes < 0).any()
        or not sizes.any()
    ):
        raise ValueError(
            "Supply one nonnegative integer count per group and at least one unit."
        )
    return sizes.astype(int)


def _scales(planes, caps, target, emission_cap):
    """Normalize input columns and output so tiny slopes retain their effect."""
    # One unit in the internal LP represents a full resource budget.
    # Zero-cap inputs are fixed to zero by the budget constraints.
    scale = np.where(caps > 0, caps, 1.0)
    n = len(caps)
    potential = max(np.min(np.abs(p[:, 0]) + np.abs(p[:, 1 : n + 1]) @ caps) for p in planes)
    output_scale = float(target or potential or 1.0)
    if target is not None:
        # With no emissions cap, use the emissions needed to produce one
        # output unit at the largest marginal product as the reference.
        slope = max(np.max(np.abs(p[:, -1])) for p in planes)
        unit = output_scale / slope if slope else 1.0
        if emission_cap:
            unit = min(unit, emission_cap)
        scale = np.append(scale, unit)
    if not np.isfinite(output_scale) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Rescale the resources and production coefficients.")
    return scale, output_scale


def _rows(groups, units, q, p, constraints):
    """Collapse interchangeable units unless spending rates vary by unit."""
    costs = np.asarray(constraints.frictions, dtype=float)
    weights = np.asarray(constraints.weights)
    if groups is None:
        sizes = _sizes(units, q)
        groups = np.flatnonzero(sizes)
        capacity = sizes[groups]
        if costs.ndim == 2 or (weights.ndim == 2 and weights.shape[1] > 1):
            groups = np.repeat(groups, capacity)
            capacity = np.ones(len(groups), dtype=int)
    else:
        capacity = np.ones(len(groups), dtype=int)
    if (
        costs.shape not in ((), (p,), (len(groups), p))
        or not np.isfinite(costs).all()
        or (costs < 0).any()
    ):
        raise ValueError("frictions must be nonnegative rates per input or per unit and input.")
    return groups, capacity, np.broadcast_to(costs, (len(groups), p))


def _group_budgets(group_resources, caps, q, use_all):
    if group_resources is None:
        return None
    if isinstance(group_resources, str):
        if group_resources != "equal":
            raise ValueError("Supply group_resources as a matrix or 'equal'.")
        return np.tile(caps / q, (q, 1))
    budgets = array(group_resources, "group_resources", 2, nonnegative=True)
    if budgets.shape != (q, len(caps)):
        raise ValueError("Supply one row of group_resources per quantile and column per input.")
    if use_all and not np.allclose(budgets.sum(axis=0), caps, rtol=1e-10, atol=0):
        raise ValueError("With use_all, group_resources must sum to resources.")
    return budgets


def _add_budgets(m, groups, caps, budgets, scales, costs, mask, use_all):
    """Limit cost-inclusive spending globally and, optionally, by quantile."""
    m.resources = pyo.ConstraintList()

    def restrict(rows, limits):
        for j in np.flatnonzero(mask):
            total = sum((1 + costs[i, j]) * m.x[i, j] for i in rows)
            limit = limits[j] / scales[j]
            m.resources.add(total == limit if use_all else total <= limit)

    if budgets is None or not use_all:
        restrict(range(len(groups)), caps)
    if budgets is not None:
        for q, limits in enumerate(budgets):
            rows = np.flatnonzero(groups == q)
            if len(rows):
                restrict(rows, limits)
            elif use_all and limits[mask].any():
                raise OptimizationError("An empty group cannot exhaust a positive budget.")


def _add_flow_limits(m, count, caps, scales, constraints):
    """Constrain per-unit shares and ratios of any pair of inputs."""
    max_shares = constraints.max_shares
    m.flows = pyo.ConstraintList()
    if max_shares is not None:
        shares = array(max_shares, "max_shares", 1, nonnegative=True)
        if shares.shape != caps.shape or (shares > 1).any():
            raise ValueError("Supply one max_shares fraction in [0, 1] per input.")
        for i, n in enumerate(count):
            for j, limit in enumerate(shares * caps / scales[: len(caps)]):
                m.flows.add(m.x[i, j] <= limit * n)
    if constraints.input_ratios is not None:
        ratios = array(constraints.input_ratios, "input_ratios", 2, nonnegative=True)
        if ratios.shape[1] != 4:
            raise ValueError("Each input_ratios row requires two indices and two bounds.")
        for a, b, lo, hi in ratios:
            if not (
                a.is_integer()
                and b.is_integer()
                and a != b
                and max(a, b) < len(caps)
                and lo <= hi
            ):
                raise ValueError("Check input_ratios column indices and bounds.")
            a, b = int(a), int(b)
            for i in range(len(count)):
                base = (scales[b] / scales[a]) * m.x[i, b]
                m.flows.add(m.x[i, a] >= lo * base)
                m.flows.add(m.x[i, a] <= hi * base)


def _technology(
    m,
    groups,
    capacity,
    planes,
    caps,
    scales,
    y_scale,
    bounds,
    allow_exit,
    allow_negative_output,
    emission_cap,
):
    """One row holds totals for n active units, with Y <= n*alpha + beta @ X."""
    rows, cols = range(len(groups)), range(len(scales))
    if allow_exit:
        m.active_count = pyo.Var(
            rows, domain=pyo.NonNegativeIntegers, bounds=lambda m, i: (0, int(capacity[i]))
        )
        count = list(m.active_count.values())
    else:
        count = capacity.tolist()
    m.x = pyo.Var(rows, cols, domain=pyo.NonNegativeReals)
    m.y = pyo.Var(rows, domain=pyo.Reals if allow_negative_output else pyo.NonNegativeReals)
    m.technology = pyo.ConstraintList()
    factors = np.r_[1.0, scales] / y_scale
    technology = {q: (p * factors).tolist() for q, p in planes.items()}
    if allow_exit:
        limits = caps if emission_cap is None else np.append(caps, emission_cap)
        limits = limits / scales
    for i, q in enumerate(groups):
        n = count[i]
        for alpha, *beta in technology[q]:
            m.technology.add(m.y[i] <= alpha * n + sum(beta[j] * m.x[i, j] for j in cols))
        if allow_exit:
            for j in cols:
                m.technology.add(m.x[i, j] <= limits[j] * n)
            if allow_negative_output:
                # A valid lower bound on the entire envelope makes Y=0 at n=0.
                floor = min(a + np.minimum(b, 0) @ limits for a, *b in technology[q])
                m.technology.add(m.y[i] >= min(0.0, floor) * n)
        if bounds is not None:
            lower, upper = bounds
            for j in range(len(caps)):
                m.technology.add(m.x[i, j] >= lower[i, j] / scales[j] * n)
                m.technology.add(m.x[i, j] <= upper[i, j] / scales[j] * n)
    return count


def _levels(m, groups, capacity, count, scales, y_scale, baseline, emissions):
    """Split each row equally among its active units, retaining inactive slots."""
    n = np.array([round(pyo.value(v)) for v in count], dtype=int)
    row = np.repeat(np.arange(len(n)), capacity)
    first_slot = capacity.cumsum() - capacity
    active = np.arange(len(row)) - first_slot[row] < n[row]
    per_unit = active / np.maximum(n[row], 1)
    inputs = np.array([v.value for v in m.x.values()]).reshape(len(n), len(scales))
    x = inputs[row] * scales * per_unit[:, None]
    y = np.array([v.value for v in m.y.values()])[row] * y_scale * per_unit
    b = None
    objective = y.sum() - baseline
    if emissions:
        x, b = x[:, :-1], x[:, -1]
        objective = b.sum()
    return AllocationResult(float(objective), x, y, groups[row], emissions=b, active=active)


def _allocate(
    planes,
    caps,
    solver,
    *,
    units=None,
    target=None,
    emission_cap=None,
    groups=None,
    bounds=None,
    baseline=0.0,
    allow_negative_output=False,
    allow_exit=False,
    group_resources=None,
    use_all=False,
    constraints=None,
):
    if constraints is None:
        constraints = AllocationConstraints()
    if not isinstance(constraints, AllocationConstraints):
        raise TypeError("constraints must be an AllocationConstraints instance.")
    caps = array(caps, "resources", 1, nonnegative=True)
    if target is not None:
        if not np.isscalar(target) or not np.isfinite(target) or target < 0:
            raise ValueError("output_target must be finite and nonnegative.")
        if emission_cap is not None and (
            not np.isscalar(emission_cap) or not np.isfinite(emission_cap) or emission_cap < 0
        ):
            raise ValueError("emission_cap must be finite and nonnegative.")
        if allow_exit and emission_cap is None:
            raise ValueError("Supply emission_cap when allowing exit in an emissions model.")
    planes = [array(p, f"planes[{q}]", 2) for q, p in enumerate(planes)]
    ncols = len(caps) + int(target is not None)
    if not planes or any(p.shape[1] != ncols + 1 for p in planes):
        raise ValueError("Each group needs an intercept and one slope per input and emission.")
    mask = (
        np.ones(len(caps), dtype=bool)
        if constraints.budgeted_inputs is None
        else np.asarray(constraints.budgeted_inputs)
    )
    if mask.shape != caps.shape or mask.dtype.kind != "b" or not mask.any():
        raise ValueError("budgeted_inputs must select at least one input with a boolean mask.")
    if not mask.all() and (allow_exit or group_resources is not None):
        raise ValueError("Omitting input budgets requires global allocation without exit.")

    budgets = _group_budgets(group_resources, caps, len(planes), use_all)
    groups, capacity, costs = _rows(groups, units, len(planes), len(caps), constraints)
    technology = {q: planes[q] for q in np.unique(groups)}
    scales, y_scale = _scales(technology.values(), caps, target, emission_cap)
    m = pyo.ConcreteModel(name="Resource allocation")
    count = _technology(
        m,
        groups,
        capacity,
        technology,
        caps,
        scales,
        y_scale,
        bounds,
        allow_exit,
        allow_negative_output,
        emission_cap,
    )
    _add_budgets(m, groups, caps, budgets, scales, costs, mask, use_all)
    _add_flow_limits(m, count, caps, scales, constraints)
    _weighted_limits(m, count, scales, len(caps), constraints)

    output = sum(m.y.values())
    if target is None:
        m.objective = pyo.Objective(expr=output, sense=pyo.maximize)
    else:
        emissions = sum(m.x[i, len(caps)] for i in range(len(groups)))
        if emission_cap is not None:
            m.emission_limit = pyo.Constraint(expr=emissions <= emission_cap / scales[-1])
        m.requirement = pyo.Constraint(expr=output >= target / y_scale)
        m.objective = pyo.Objective(expr=emissions, sense=pyo.minimize)
    engine = local_solver(solver, integer=allow_exit)
    if isinstance(engine, PersistentSolver):
        engine.set_instance(m)
    solve(m, engine)
    return _levels(m, groups, capacity, count, scales, y_scale, baseline, target is not None)


def maximize_output(
    planes,
    resources,
    units,
    *,
    allow_exit=False,
    group_resources=None,
    use_all=False,
    allow_negative_output=False,
    constraints: AllocationConstraints | None = None,
    solver="highs",
) -> AllocationResult:
    """Maximize total output for a fixed supply of potential units per quantile.

    A total unit count is split evenly, or pass one count per quantile.
    Set allow_exit for integer active counts. group_resources can be a matrix
    of group budgets or "equal". Set use_all for exact budget exhaustion.
    Supply AllocationConstraints for optional input and activity restrictions.
    """
    return _allocate(
        planes,
        resources,
        solver,
        units=units,
        allow_exit=allow_exit,
        constraints=constraints,
        group_resources=group_resources,
        use_all=use_all,
        allow_negative_output=allow_negative_output,
    )


def minimize_emissions(
    planes,
    resources,
    units,
    *,
    output_target,
    emission_cap,
    allow_exit=False,
    group_resources=None,
    use_all=False,
    constraints: AllocationConstraints | None = None,
    solver="highs",
) -> AllocationResult:
    """Minimize emissions at a required output. The last slope multiplies emissions."""
    if output_target is None or emission_cap is None:
        raise ValueError("Supply both output_target and emission_cap.")
    return _allocate(
        planes,
        resources,
        solver,
        units=units,
        target=output_target,
        emission_cap=emission_cap,
        allow_exit=allow_exit,
        constraints=constraints,
        group_resources=group_resources,
        use_all=use_all,
    )


def _baseline(x, y, groups, resources, change_bounds, group_resources, q):
    y, x = observations(y, x)
    groups = np.asarray(groups)
    if groups.shape != y.shape or groups.dtype.kind not in "iu":
        raise ValueError("groups must contain one integer index per observation.")
    if groups.min() < 0 or groups.max() >= q:
        raise ValueError("Group index outside the zero-based range of planes.")
    if isinstance(group_resources, str) and group_resources == "observed":
        group_resources = np.zeros((q, x.shape[1]))
        np.add.at(group_resources, groups, x)
    bounds = None
    if change_bounds is not None:
        limits = np.asarray(change_bounds, dtype=float)
        if limits.shape == (2,):
            limits = np.tile(limits, (x.shape[1], 1))
        if limits.shape != (x.shape[1], 2) or not np.isfinite(limits).all():
            raise ValueError("Supply one pair of change_bounds or one pair per input.")
        lo, hi = limits.T
        if (lo < -1).any() or (lo > hi).any():
            raise ValueError("change_bounds must satisfy -1 <= lower <= upper.")
        bounds = ((1 + lo) * x, (1 + hi) * x)
    caps = x.sum(axis=0) if resources is None else resources
    if np.shape(caps) != (x.shape[1],):
        raise ValueError("Supply one resource cap per input column.")
    return float(y.sum()), groups, caps, bounds, group_resources


def reallocate(
    planes,
    x,
    y,
    groups,
    *,
    resources=None,
    change_bounds=(-0.1, 0.3),
    allow_negative_output=False,
    allow_exit=False,
    group_resources=None,
    use_all=False,
    constraints: AllocationConstraints | None = None,
    solver="highs",
) -> AllocationResult:
    """Maximize the change in total output from y, keeping each unit's group fixed.

    resources caps final inputs. Supply change_bounds for all inputs or per
    column, or None for free adjustment. Bounds apply to surviving units.
    group_resources="observed" keeps each group's initial resources local.
    Levels and activity follow the original row order, including exits.
    """
    baseline, groups, caps, bounds, budgets = _baseline(
        x, y, groups, resources, change_bounds, group_resources, len(planes)
    )
    return _allocate(
        planes,
        caps,
        solver,
        groups=groups,
        bounds=bounds,
        baseline=baseline,
        allow_negative_output=allow_negative_output,
        allow_exit=allow_exit,
        constraints=constraints,
        group_resources=budgets,
        use_all=use_all,
    )


def reallocate_emissions(
    planes,
    x,
    y,
    groups,
    *,
    resources=None,
    change_bounds=(-0.1, 0.3),
    output_target=None,
    emission_cap=None,
    allow_negative_output=False,
    allow_exit=False,
    group_resources=None,
    use_all=False,
    constraints: AllocationConstraints | None = None,
    solver="highs",
) -> AllocationResult:
    """Minimize total emissions with fixed groups and bounded changes to inputs.

    Supply ordinary inputs in x and one extra slope for emissions in each plane.
    Final input caps and the output floor default to the observed totals.
    Set emission_cap to bound total emissions, required with allow_exit.
    Group budgets and active-unit bounds work as in reallocate.
    """
    baseline, groups, caps, bounds, budgets = _baseline(
        x, y, groups, resources, change_bounds, group_resources, len(planes)
    )
    return _allocate(
        planes,
        caps,
        solver,
        groups=groups,
        bounds=bounds,
        target=baseline if output_target is None else output_target,
        emission_cap=emission_cap,
        allow_negative_output=allow_negative_output,
        allow_exit=allow_exit,
        constraints=constraints,
        group_resources=budgets,
        use_all=use_all,
    )
