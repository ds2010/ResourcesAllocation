"""Distinguish the fitted baseline, reallocation and input expansion."""

import numpy as np

import pyqallocation as pyqalloc


def main():
    # Output ceilings are K + L and 2K + L for the two groups.
    planes = [[[0, 1, 1]], [[0, 2, 1]]]
    x = np.array([[10, 5], [10, 5]])
    y = np.array([14, 23])
    groups = [0, 1]
    fixed = pyqalloc.reallocate(planes, x, y, groups, change_bounds=(0, 0))
    shifted = pyqalloc.reallocate(planes, x, y, groups)
    expanded = pyqalloc.reallocate(planes, x, y, groups, resources=1.01 * x.sum(axis=0))

    print(f"Observed output: {y.sum():.1f}")
    print(f"Fitted output at unchanged inputs: {fixed.outputs.sum():.1f}")
    print(f"Output after reallocation: {shifted.outputs.sum():.1f}")
    print(f"Output with 1% more resources: {expanded.outputs.sum():.1f}")
    print(f"Baseline difference: {fixed.objective:.1f}")
    print(f"Gain from reallocation: {shifted.objective - fixed.objective:.1f}")
    print(f"Gain from extra resources: {expanded.objective - shifted.objective:.1f}")


if __name__ == "__main__":
    main()
