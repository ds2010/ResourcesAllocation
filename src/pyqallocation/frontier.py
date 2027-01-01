"""Choose a fitting method by sample size or by explicit request."""

from ._quantile import DEFAULT_TOL, QuantileFit
from .cqr import fit_quantiles_cqr
from .large import check_large_options, fit_quantiles_large


def _select_method(method, n):
    if method == "auto":
        return "large" if n > 800 else "cqr"
    if method not in ("large", "cqr"):
        raise ValueError("method must be 'auto', 'cqr' or 'large'.")
    return method


def fit_quantiles(
    y,
    x,
    quantiles=10,
    *,
    method="auto",
    solver="highs",
    tol=DEFAULT_TOL,
    max_iter=200,
    percentile=3.0,
) -> QuantileFit:
    """Fit monotone concave production functions at midpoint or explicit levels.

    Supply one output per row and one or more input columns. For the emissions
    model, append observed emissions to x as the last column. Each returned
    plane has columns [intercept, slope_1, ..., slope_p].

    method="auto" uses standard CQR through 800 observations and "large"
    otherwise. The latter starts with cyclic and percentile-neighbor pairs
    and adds the most violated supporting planes per observation. Both
    methods check all pairs against tol in units of the observed output
    range (one for constant output). Residuals retain the original units.
    max_iter limits LP solves per quantile. Inspect fit.diagnostics for
    counts and final gaps.
    """
    method = _select_method(method, len(y))
    if method == "cqr":
        # Validate explicit options consistently even if this batch is small.
        if max_iter != 200 or percentile != 3.0:
            check_large_options(max_iter, percentile)
        return fit_quantiles_cqr(y, x, quantiles, solver=solver, tol=tol)
    return fit_quantiles_large(
        y, x, quantiles, solver=solver, tol=tol, max_iter=max_iter, percentile=percentile
    )
