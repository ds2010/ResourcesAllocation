"""Quantile-based resource allocation."""

from ._core import OptimizationError
from ._quantile import FitDiagnostics, QuantileFit, assign_groups
from .allocation import (
    AllocationConstraints,
    AllocationResult,
    maximize_output,
    minimize_emissions,
    reallocate,
    reallocate_emissions,
)
from .cqr import fit_quantiles_cqr
from .frontier import fit_quantiles
from .large import fit_quantiles_large
from .legacy import LPbnew

__all__ = [
    "AllocationConstraints",
    "AllocationResult",
    "FitDiagnostics",
    "LPbnew",
    "OptimizationError",
    "QuantileFit",
    "assign_groups",
    "fit_quantiles",
    "fit_quantiles_cqr",
    "fit_quantiles_large",
    "maximize_output",
    "minimize_emissions",
    "reallocate",
    "reallocate_emissions",
]
