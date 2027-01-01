"""CNLS+G initialization and separation for large samples."""

import numpy as np

from ._quantile import gaps


def initial_pairs(x, y, percentile):
    """Cyclic successors and the row-wise distance neighborhood in (x, y)."""
    data = np.column_stack((x, y))
    for i, point in enumerate(data):
        if len(data) > 1:
            yield i, (i + 1) % len(data)
        # Squared Euclidean distance has the same ordering. Include the
        # diagonal in the percentile calculation, but omit self-constraints.
        diff = data - point
        distances = np.einsum("ij,ij->i", diff, diff)
        cutoff = np.percentile(distances, percentile)
        for h in np.flatnonzero(distances <= cutoff):
            if i != h:
                yield i, int(h)


def separate(x, fitted, beta, tol):
    """Check all pairs in blocks. Keep every tied worst violation per observation."""
    worst, cuts = 0.0, []
    for start, gap in gaps(x, fitted, beta):
        maxima = gap.max(axis=1)
        worst = max(worst, float(maxima.max()))
        for i in np.flatnonzero(maxima > tol):
            cuts.extend((start + int(i), int(h)) for h in np.flatnonzero(gap[i] == maxima[i]))
    return worst, cuts
