# **pyqalloc**ation

*A Python Package for Quantile-Based Resource Allocation*

[中文说明](README.zh-CN.md) · [Model notes](docs/models.md) · [Examples](examples) · [References](#references)

**pyqalloc**ation allocates multiple inputs across decision-making units
with different production technologies. Fit monotone concave production
functions by convex quantile regression (CQR) or supply your own supporting
planes. Choose a global budget or separate quantile budgets and decide
whether units may exit.

| Function | Objective | Data |
| --- | --- | --- |
| `maximize_output` | Maximum total output | Resource totals and potential unit counts |
| `minimize_emissions` | Minimum total emissions | Totals, counts, output floor and emissions cap |
| `reallocate` | Maximum change from observed output | Initial inputs, outputs and group indices |
| `reallocate_emissions` | Minimum total emissions with input adjustment limits | Initial inputs, outputs and group indices |

## Installation

From the project root, using Python 3.10 or newer in a virtual environment, run

```bash
python -m pip install .
python examples/quickstart.py
python examples/paper_scenarios.py
```

NumPy, Pyomo and the HiGHS solver are installed as dependencies. All computation runs
locally. HiGHS handles linear programs and mixed-integer programs with exit.
For a separately installed solver, pass its Pyomo name such as `solver="mosek"`,
`solver="mosek_persistent"` or `solver="gurobi"`. Examples use synthetic data.

## Fit and allocate

Nine plants operate at three input levels. Fit three production quantiles, count
the plants in each group and allocate the same total input under two scenarios.

```python
import numpy as np
import pyqallocation as pyqalloc

x = np.repeat([1, 2, 3], 3)[:, None]
y = np.array([2, 4, 6, 3, 6, 9, 4, 8, 12])
fit = pyqalloc.fit_quantiles(y, x, quantiles=3)

groups = fit.groups
counts = np.bincount(groups, minlength=len(fit.quantiles))
pooled = pyqalloc.maximize_output(fit.planes, x.sum(axis=0), units=counts)
limited = pyqalloc.reallocate(fit.planes, x, y, groups)

print(pooled.objective)        # maximum total output
print(limited.objective)       # change from observed output
print(limited.inputs - x)      # plant-level input changes
```

For two inputs, pass `x = np.column_stack((capital, labor))`. The default
`quantiles=10` uses 0.05, 0.15, …, 0.95. An explicit increasing sequence such as
`[0.25, 0.5, 0.75]` also works. Each matrix in `fit.planes` contains rows of
`[intercept, slope_1, ..., slope_p]`. You can supply your own matrices directly.

`fit.residuals` has one row per plant and one column per quantile. Group indices
start at zero. The assignment counts residuals above `1e-8` and clips the count
to the final index. A warning flags crossing quantiles at observed inputs.

## Exit and resource mobility

By default all units remain active and inputs can move between quantile groups.
To let units exit while reserving each group's observed inputs for its own use,
continue the example above.

```python
budgets = np.zeros((len(counts), x.shape[1]))
np.add.at(budgets, groups, x)
plan = pyqalloc.maximize_output(
    fit.planes, x.sum(axis=0), units=counts,
    group_resources=budgets, allow_exit=True,
)
print(plan.objective)
print(np.bincount(plan.groups[plan.active], minlength=len(counts)))
```

All four functions accept `allow_exit`, `group_resources`, `use_all` and
`constraints`. Set `group_resources="equal"` to divide each budget equally
among quantiles. The two observation-based functions also accept
`group_resources="observed"` to compute the matrix from their input rows.
Set `use_all=True` to exhaust the budgets exactly.

For other constraints, specify the inputs by zero-based column number.
Here each unit can use up to 60% of each supply. Its third input must be
between half and twice its first input.

```python
limits = pyqalloc.AllocationConstraints(
    max_shares=[0.6, 0.6, 0.6],
    input_ratios=[(2, 0, 0.5, 2)],
)
result = pyqalloc.maximize_output(
    [[[-1, 2, 1, 1]], [[-2, 1, 2, 1]]],
    resources=[10, 8, 6], units=[2, 2], allow_exit=True, constraints=limits,
)
```

See [model notes](docs/models.md) for input costs, subset budgets and
activity limits. The [paper examples](examples/paper_scenarios.py) illustrate
how to combine constraints for specific applications.

## Choosing a fitting method

By default, `fit_quantiles` uses standard CQR for up to 800 observations
and the accelerated estimator for 801 or more. Set `method="cqr"` or
`method="large"` to choose explicitly. Check `fit.method` for the selected
method. Both estimators can also be called directly.

```python
standard = pyqalloc.fit_quantiles_cqr(y, x, quantiles=3)
accelerated = pyqalloc.fit_quantiles_large(y, x, quantiles=3)
```

## Minimize emissions

Suppose each plant can produce at most twice its capital plus labor plus twice
its emissions. With two units of capital and three of labor, an output target
of 11 requires at least two units of emissions.

```python
import pyqallocation as pyqalloc

result = pyqalloc.minimize_emissions(
    planes=[[[0, 2, 1, 2]]],  # intercept, capital, labor, emissions
    resources=[2, 3],
    units=4,
    output_target=11,
    emission_cap=5,
)
print(result.objective)  # 2.0
print(result.emissions)  # emissions by unit
```

To estimate these planes from data, append emissions as the final column of
`x` before fitting. Pass only the ordinary input totals in `resources`.
With observed units, use `reallocate_emissions(planes, x, y, groups)` with
ordinary inputs in `x`. The default output floor is `sum(y)`. An emissions
cap is optional in this model unless exit is allowed.

## Reading the results

- All models return an `AllocationResult` with `objective`, `inputs`, `outputs`,
  zero-based `groups` and a Boolean `active` mask. Inactive rows have zero
  inputs and outputs. Both emissions models also report `emissions` by unit.
- In pooled models, `units` accepts group counts or a positive total. A total is
  split evenly, with remaining units assigned to the first groups. Rows are in
  group order. Interchangeable active units receive equal shares. Exit counts
  for such units cannot identify particular establishments.
- `reallocate` and `reallocate_emissions` keep the original row order. By default, each input
  may change by −10% to +30%. Input totals cannot exceed observed totals, and
  final output is nonnegative. Set `resources` to change the final caps.
  Use `change_bounds=None` for free adjustment or pass a pair per input.
- To isolate the gain from moving resources, subtract the objective at
  `change_bounds=(0, 0)`. See [the worked example](examples/decompose_gain.py).
- Invalid data raise `ValueError`. Infeasible models raise
  `pyqallocation.OptimizationError`. An infeasible emissions target has no
  valid minimum.

## Migrating from the research scripts

The scalar interfaces are available via
`from pyqallocation.legacy import LP, LPb, LPnew, LPbnew`. They retain the original
rounding and adjustment rules. The [model notes](docs/models.md) explain
the differences and show how to reuse saved coefficient files.

## References

Dai et al. (2025) introduce the quantile allocation framework.
Dai et al. (2026) apply it to counterfactual resource reallocation across cities.
Please cite the papers relevant to your analysis. [Download BibTeX](docs/references.bib)

1. Dai, S., Kuosmanen, N., Kuosmanen, T., & Liesiö, J. (2025). [Optimal resource allocation: Convex quantile regression approach](https://doi.org/10.1016/j.ejor.2025.01.003). *European Journal of Operational Research, 324*(1), 221–230.
2. Dai, S., Kuosmanen, T., & Liao, Z. (2026). [Quantifying potential gains from efficient resource reallocation: A counterfactual analysis of economic growth in 284 Chinese cities](https://doi.org/10.1016/j.econmod.2026.107501). *Economic Modelling, 157*, 107501.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check src tests examples
python -m build
```

For a reproducible issue, include a small synthetic input, your Python and
solver versions, and the expected and observed objectives.

Released under the [MIT License](LICENSE).
