"""Fit CQR by constraint generation and optionally compare its loss with the full LP."""

import argparse
from time import perf_counter

import numpy as np

import pyqallocation as pyqalloc


def run(x, y, estimator):
    start = perf_counter()
    fit = estimator(y, x, [0.25, 0.5, 0.75], tol=1e-7)
    print(f"{fit.method} took {perf_counter() - start:.2f} seconds for {len(y)} observations")
    r, tau = fit.residuals, fit.quantiles
    losses = np.maximum(tau * r, (tau - 1) * r).sum(axis=0)
    for q, loss, d in zip(tau, losses, fit.diagnostics):
        print(
            f"  q={q:.2f}  loss={loss:.8f}  solves={d.iterations}  "
            f"constraints={d.n_constraints}  max_gap={d.max_violation:.3g}"
        )
    return losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--compare", action="store_true", help="also solve the full LP")
    args = parser.parse_args()
    rng = np.random.default_rng(2027)
    x = rng.uniform(1, 10, (args.size, 2))
    y = 2 * np.sqrt(x[:, 0] * x[:, 1]) + rng.normal(size=len(x))
    losses = run(x, y, pyqalloc.fit_quantiles_large)
    if args.compare:
        reference = run(x, y, pyqalloc.fit_quantiles_cqr)
        print(f"Largest absolute loss difference: {np.max(np.abs(losses - reference)):.3g}")
        np.testing.assert_allclose(losses, reference, rtol=1e-7, atol=1e-7)


if __name__ == "__main__":
    main()
