"""Scalar-returning adapters for the original resource allocation scripts."""

from math import ceil

import numpy as np

from ._core import array
from .allocation import maximize_output, minimize_emissions, reallocate, reallocate_emissions


def _counts(sp, n):
    if not len(sp) or n <= 0 or not float(n).is_integer():
        raise ValueError("Supply at least one group and a positive integer N.")
    return [ceil(n / len(sp))] * len(sp)


def LP(sp, resource, *, solver="highs"):
    """Original output maximum with ceil(N / Q) units in every group."""
    capital, labor, n = resource
    return maximize_output(sp, [capital, labor], _counts(sp, n), solver=solver).objective


def LPb(sp, resource, *, solver="highs"):
    """Original emissions minimum given capital, labor, emissions, output and N."""
    capital, labor, cap, target, n = resource
    return minimize_emissions(
        sp,
        [capital, labor],
        _counts(sp, n),
        emission_cap=cap,
        output_target=target,
        solver=solver,
    ).objective


def _grouped_data(sp, x_init, y_init, columns):
    x, y, groups = [], [], []
    if len(x_init) != len(sp) or len(y_init) != len(sp):
        raise ValueError(
            "Supply one input and one output block per group, including empty groups."
        )
    for q in range(len(sp)):
        if len(x_init[q]) != len(y_init[q]):
            raise ValueError(f"Mismatched numbers of inputs and outputs in group {q}.")
        x.extend(x_init[q])
        y.extend(y_init[q])
        groups.extend([q] * len(y_init[q]))
    x = array(x, "x_init", 2, nonnegative=True)
    if x.shape[1] != columns:
        raise ValueError(f"x_init must have {columns} columns.")
    return x, y, groups


def LPnew(sp, resource, x_init, y_init, *, solver="highs"):
    """Original grouped data, one percent extra resources and unrestricted final output."""
    x, y, groups = _grouped_data(sp, x_init, y_init, 2)
    capital, labor = array(resource, "resource", 1, nonnegative=True)
    caps = x.sum(axis=0) + 0.01 * np.array([capital, labor])
    return reallocate(
        sp, x, y, groups, resources=caps, allow_negative_output=True, solver=solver
    ).objective


def LPbnew(sp, resource, x_init, y_init, *, solver="highs"):
    """Reproduce the original bounded-input emissions LP and return total emissions.

    resource is (K, L, B, Y). K and L bound net increases. As in the research
    script, B and Y are placeholders. The floor is sum(y_init), individual
    outputs may be negative, and final emissions are nonnegative with no cap.
    """
    capital, labor, _, _ = array(resource, "resource", 1)
    initial, y, groups = _grouped_data(sp, x_init, y_init, 3)
    # The original unrestricted changes in emissions plus the initial levels
    # are equivalent to optimizing nonnegative final levels directly.
    x = initial[:, :2]
    caps = x.sum(axis=0) + [capital, labor]
    return reallocate_emissions(
        sp, x, y, groups, resources=caps, allow_negative_output=True, solver=solver
    ).objective
