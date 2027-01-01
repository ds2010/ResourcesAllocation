"""Fit production quantiles and solve allocation models on synthetic data."""

import numpy as np

import pyqallocation as pyqalloc


def main():
    # Three establishments at each input level.
    x = np.repeat([1, 2, 3], 3)[:, None]
    y = np.array([2, 4, 6, 3, 6, 9, 4, 8, 12])
    fit = pyqalloc.fit_quantiles(y, x, quantiles=3)
    counts = np.bincount(fit.groups, minlength=len(fit.quantiles))
    pooled = pyqalloc.maximize_output(fit.planes, x.sum(axis=0), units=counts)
    adjusted = pyqalloc.reallocate(fit.planes, x, y, fit.groups)
    print("Group sizes:", counts)
    print(f"Maximum pooled output: {pooled.objective:.2f}")
    print(f"Output change with adjustment limits: {adjusted.objective:.2f}")

    # One plane with columns [intercept, capital, labor, emissions].
    # With K <= 2 and L <= 3, producing 11 requires at least (11 - 7) / 2 = 2.
    clean = pyqalloc.minimize_emissions(
        [[[0, 2, 1, 2]]], [2, 3], units=4, output_target=11, emission_cap=5
    )
    print(f"Minimum emissions: {clean.objective:.2f}")
    bounded = pyqalloc.reallocate_emissions([[[0, 2, 1, 2]]], [[1, 1], [1, 2]], [5, 6], [0, 0])
    print(f"Minimum emissions with adjustment limits: {bounded.objective:.2f}")


if __name__ == "__main__":
    main()
