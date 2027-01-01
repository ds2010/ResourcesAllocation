"""Compare the paper specifications on synthetic inputs, without confidential data."""

import numpy as np

import pyqallocation as qa


def main():
    # Two quantile technologies F_0(x) = x - 1 and F_1(x) = min(2x - 2, 6).
    planes = [[[-1, 1]], [[-2, 2], [6, 0]]]
    budgets = np.array([[6.0], [4.0]])
    counts = [2, 2]
    print("Dai et al. (2025)     output    active by group    input by group")
    for eq, local, exit_allowed in [
        (6, False, False),
        (7, False, True),
        (8, True, False),
        (9, True, True),
    ]:
        plan = qa.maximize_output(
            planes,
            budgets.sum(axis=0),
            counts,
            group_resources=budgets if local else None,
            allow_exit=exit_allowed,
            use_all=not exit_allowed,
            allow_negative_output=True,
        )
        active = np.bincount(plan.groups[plan.active], minlength=len(counts))
        used = np.bincount(plan.groups, weights=plan.inputs[:, 0])
        print(f"Equation ({eq})          {plan.objective:6.2f}    {active}              {used}")

    # Two inputs ordered as [capital, labor]. For Q quantiles the local cap is R/Q.
    # To reproduce the 2026 rounding convention with 284 units at ten levels,
    # pass counts = [29] * 10. A scalar units=284 preserves exactly 284 slots.
    cities = [[[-1, 1, 0.5]], [[-2, 1.5, 1], [6, 0, 0]]]
    resources = [10, 8]
    scenarios = {
        "Nationwide (3)": {},
        "Imperfect allocation (4)": {
            "constraints": qa.AllocationConstraints(frictions=[0.05, 0.05])
        },
        "Mergers (5)": {"allow_exit": True},
        "Local budgets (5, 6)": {"allow_exit": True, "group_resources": "equal"},
        "Weighted cells (7–10)": {
            "allow_exit": True,
            "constraints": qa.AllocationConstraints(
                weights=[[0.25], [0.75]],
                active_bounds=[[0.75, 1], [2.25, 3]],
                input_caps=[[2, 2], [8, 6]],
            ),
        },
        "Factor flow (11, 12)": {
            "allow_exit": True,
            "constraints": qa.AllocationConstraints(
                max_shares=[0.4, 0.4], input_ratios=[(1, 0, 0.5, 1.5)]
            ),
        },
    }
    # With one aggregate budget omitted the remaining planes must still
    # bound output. This technology gives each input an independent ceiling.
    complements = [[[0, 1, 0], [0, 0, 1]]]
    for name, mask in [
        ("First input only", [True, False]),
        ("Second input only", [False, True]),
    ]:
        plan = qa.maximize_output(
            complements,
            resources,
            2,
            constraints=qa.AllocationConstraints(budgeted_inputs=mask),
        )
        print(f"{name}  {plan.objective:.2f}")

    print("Dai et al. (2026)             output    active")
    for name, options in scenarios.items():
        plan = qa.maximize_output(
            cities, resources, counts, allow_negative_output=True, **options
        )
        print(f"{name:28}  {plan.objective:6.2f}    {plan.active.sum()}")


if __name__ == "__main__":
    main()
