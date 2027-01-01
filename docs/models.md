# Models and assumptions

## Fitting a production function

For each level $0 < \tau < 1$, the model fits a monotone concave production
function with variable returns to scale. For observation $i$, let $x_i$ be
its input vector, $y_i$ its output and $f_i$ the fitted value. The additive
convex quantile regression (CQR) objective is

$$
\min \sum_i \big[ \tau r_i^+ + (1-\tau)r_i^- \big].
$$

The constraints are

$$
y_i=f_i+r_i^+-r_i^-, \qquad
f_i\le f_h+\beta_h^\top(x_i-x_h) \quad \text{for every } i,h,
\qquad r_i^+,r_i^-,\beta_h\ge 0.
$$

For group $q$, each supporting plane has intercept
$\alpha_{qh}=f_h-\beta_{qh}^\top x_h$ using the fit at that quantile.
The output ceiling at any input vector is

$$
F_q(x)=\min_h \{\alpha_{qh}+\beta_{qh}^\top x\}.
$$

The implementation removes duplicate rows at full precision. It changes
the loss weights for each quantile. An optimal CQR loss can correspond to
multiple slopes. Check sensitivity to the solver and to extrapolation beyond observed inputs.
In particular, a positive intercept can permit production at zero input.

Both estimators scale input differences by each column's range, center output
at its minimum and divide it by its range. A zero range uses scale one.
The support check uses this output scale for both `tol` and
`diagnostics[q].max_violation`. The returned planes and residuals are in
the original units. Residuals are evaluated directly on the returned
envelope, including when the iterative solver uses a loose tolerance.

## From residuals to groups

The residual is observed minus fitted output. For $Q$ ordered quantiles,
the original rule counts positive residuals and uses the next quantile,
capped at the highest one. In zero-based notation,

$$
g_i=\min\left(Q-1,\sum_{q=0}^{Q-1}\mathbf{1}\{r_{iq}>\epsilon\}\right).
$$

This uses the upper fitted quantile of an interval. It need not give equal
group sizes. The default tolerance is $10^{-8}$ in output units.
Use `assign_groups(fit.residuals, tol=0)` for the strict sign rule.
The fits are independent, so fitted quantiles may cross. Inspect any warning
before treating the count as an ordered position. The package leaves the
estimated curves unchanged.

## Allocation and exit

Fix a technology $g_i$ for every potential unit. The default model maximizes
$\sum_i y_i$ under global input budgets $R$ and nonnegative outputs.
With `allow_exit=True` the model chooses activity $z_i\in\{0,1\}$. Without
exit, $z_i=1$. For each unit and every plane $h$ the constraints are

$$
0 \le y_i \le \alpha_{g_i h} z_i + \beta_{g_i h}^\top x_i,\quad
0 \le x_{ij} \le R_j z_i,\quad \sum_i x_{ij} \le R_j.
$$

When $z_i=0$, all inputs and output vanish, including for a negative
intercept. Activity denotes permission to operate. A unit can be active
with zero inputs or zero output. There is no secondary objective to
minimize the number of active units. `allow_negative_output=True` relaxes
the output lower bound for active units in output maximization and the
observation-based emissions model.

A quantile budget matrix `group_resources` adds
$\sum_{i:g_i=q} x_{ij}\le R_{qj}$. Use `"equal"` for $R_{qj}=R_j/Q$
or supply any nonnegative matrix with shape $(Q,p)$. Both global and group
limits apply. `use_all=True` replaces the budget inequalities by equalities
and requires group budgets to sum to global resources.

### Interchangeable units

Within a set of $N$ interchangeable units, write $n=\sum_i z_i$ for the
number active, $X=\sum_i x_i$ and $Y=\sum_i y_i$. Summing the constraints
gives $Y\le n\alpha_h+\beta_h^\top X$ and $X_j\le nR_j$. For $n>0$ the
equal split $(X/n,Y/n)$ satisfies every original plane. This proves the
group formulation preserves the optimum. The model uses one integer
$n\in[0,N]$ per nonempty group with exit, or a fixed count otherwise.
Inactive slots follow active slots within each such group. The ordering
does not identify real units. Individual costs, individual weight columns
or observed inputs use one model row per unit.

### Optional constraints

Pass `constraints=AllocationConstraints(...)` to any of the four models.
The $p$ ordinary inputs exclude the emissions variable. Unit-specific
arrays follow the returned row order, including potential exits.

| Argument | Meaning |
| --- | --- |
| `frictions` | Nonnegative scalar, vector of length $p$ or $N\times p$ array. Budgets charge $(1+c_{ij})x_{ij}$ for each input. Returned levels are $x_{ij}$. |
| `max_shares` | Fractions $u_j\in[0,1]$ impose $x_{ij}\le u_j R_j$ on each unit. |
| `input_ratios` | Each row `(a, b, lo, hi)` imposes $\ell x_{ib}\le x_{ia}\le u x_{ib}$ using zero-based input columns. If the denominator is zero, the numerator must also be zero. |
| `budgeted_inputs` | Boolean mask selecting the aggregate input budgets in a global model without exit. Omitting a budget leaves that input adjustable and can make the problem unbounded. |
| `weights` | Nonnegative $m\times N$ matrix $W$. Each row can select a subset with zeros and ones or apply arbitrary weights. A single column repeats across all units. The default is one row of ones. |
| `active_bounds` | An $m\times 2$ matrix of lower and upper bounds on $Wz$. |
| `input_caps` | An $m\times p$ matrix of upper bounds on physical inputs $Wx$, before cost adjustments. |

For example, `AllocationConstraints(weights=[[1, 0, 1]], active_bounds=[[1, 2]], input_caps=[[4, 5]])`
requires at least one of units 0 and 2 to operate. Their combined use of the
two inputs cannot exceed 4 and 5. Unit 1 remains subject to the global budget.

### Emissions

The emissions models add $b_i\ge 0$ as the last input of $F_{g_i}(x_i,b_i)$.
They minimize $\sum_i b_i$ subject to an output floor $\sum_i y_i\ge Y$
and, when supplied, $\sum_i b_i\le B$. With exit the additional bound
$b_i\le Bz_i$ requires a finite `emission_cap`. A nonnegative emissions
slope lets higher emissions relax the production ceiling. This assumption
does not impose a physical emissions balance. An optimum of zero is
possible when the other inputs alone support the target.

## Reallocation around observed inputs

With baseline inputs $x_i^0$, outputs $y_i^0$ and fixed groups, maximize
$\sum_i(y_i-y_i^0)$ subject to the production ceilings, resource caps and

$$
(1+\ell)x_i^0\le x_i\le(1+u)x_i^0.
$$

The defaults are $\ell=-0.1$, $u=0.3$ and $R=\sum_i x_i^0$.
With these bounds an input initially equal to zero stays zero.
Use one pair of bounds for all inputs, one pair per column, or
`change_bounds=None` for unrestricted adjustment under the budgets.
The lower and upper bounds apply to surviving units. The baseline includes
all observations, including exits. With `group_resources="observed"`,
each group keeps its initial input totals as its budget.
`reallocate_emissions` defaults to the original total output as its floor. The model permits individual
output declines and requires nonnegative final output by default.
Changing the allocation can move inputs outside the estimation sample.

Let $Y_0$ denote observed total output, $Y_f$ fitted output at unchanged
inputs and $Y_a$ optimum output after moving resources. The reported change is

$$
Y_a-Y_0=(Y_f-Y_0)+(Y_a-Y_f).
$$

The second term isolates the modeled gain from reallocation under fixed
aggregate caps. Obtain $Y_f$ by running the same model with
`change_bounds=(0, 0)`. A separate run with larger caps measures the
additional effect of expanding resources.

## Reusing earlier results

The previous CSV files store one matrix per level without headers.
Use the same column order in every group. For example, from a directory
containing the original two-input matrices, run

```python
import numpy as np
from pyqallocation.legacy import LP

levels = (np.arange(10) + 0.5) / 10
planes = [np.loadtxt(f"res_{q:.2f}.csv", delimiter=",", ndmin=2) for q in levels]
objective = LP(planes, (100, 80, 400))
```

The capital and labor totals in this snippet are illustrative. Replace
them with totals in the units used to fit the planes. Convert the earlier
one-based group file with `np.loadtxt("loc.csv", ndmin=1).astype(int) - 1`.

| Adapter | Input after the planes | Original convention |
| --- | --- | --- |
| `LP` | `(K, L, N)` | Each group has $\lceil N/Q\rceil$ units. |
| `LPb` | `(K, L, B, Y, N)` | Same rounding, minimum emissions given output floor $Y$ and emissions cap $B$. |
| `LPnew` | `(K, L), x_init, y_init` | Dictionaries indexed from zero. Final resource caps equal the initial sums plus 1% of $(K,L)$. Final output is unrestricted in sign. |
| `LPbnew` | `(K, L, B, Y), x_init, y_init` | The input blocks contain three columns including emissions. $K$ and $L$ cap net additions. $B$ and $Y$ are placeholders. Output totals must reach the original sum, individual output is unrestricted in sign and emissions are nonnegative without a cap. |

All four return a scalar. Their default solver is HiGHS. Pass
`solver="mosek"` to use an existing MOSEK installation. Reuse the saved
planes and groups when reproducing a specific historical allocation.
Refitting can change the selected supporting planes even at equal loss.
