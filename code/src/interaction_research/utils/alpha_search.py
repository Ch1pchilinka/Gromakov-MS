"""Refine every observed feasibility transition without monotonicity assumptions.

Adapted from the old project's small, model-independent alpha search. No model,
CV splitter or dataset is created here. Narrow feasible islands between sampled
points can be missed; the selected alpha is a maximum among evaluated values.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd
from tqdm import tqdm

__all__ = ["AlphaSearchResult", "adaptive_alpha_search"]

OVERVIEW_ALPHAS = (
    0.0,
    0.01,
    0.025,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    0.99,
)


@dataclass
class AlphaSearchResult:
    table: pd.DataFrame
    selected_alpha: float | None
    brackets: list[dict]
    metadata: dict

    @property
    def precision(self):
        return {
            key: self.metadata[key]
            for key in (
                "alpha_tol",
                "max_transition_width",
                "transition_precision_met",
            )
        }


def adaptive_alpha_search(
    evaluate,
    initial_alphas,
    *,
    limit_rmse,
    alpha_tol=0.001,
    alpha_max=0.999,
    refine=True,
    positive_only=True,
    progress=True,
):
    """Select maximum checked eligible alpha with RMSE <= ``limit_rmse``.

    ``evaluate(alpha)`` returns a finite nonnegative error and is called once
    per distinct value, cached only within this call. With ``refine=True``, a
    small overview grid is added and *all observed* allowed/rejected transitions
    are bisected to ``alpha_tol``. No global maximum guarantee follows from that
    local precision. ``refine=False`` evaluates only the requested grid.

    Zero may be evaluated as a control, but by default it cannot be selected as
    a conservative model. ``positive_only=False`` restores the old zero-eligible
    behavior. No positive feasible alpha gives ``selected_alpha=None`` and an
    explicit metadata status; no fabricated candidate is returned.

    Two optional progress bars show overview and refinement evaluations. Their
    totals count calls of the supplied callback, not models or CV folds inside
    that callback. Progress is printed without requiring notebook widgets.
    """
    limit_rmse, alpha_tol, alpha_max = map(float, (limit_rmse, alpha_tol, alpha_max))
    if not np.isfinite(limit_rmse) or limit_rmse < 0:
        raise ValueError("limit_rmse must be finite and nonnegative")
    if not np.isfinite(alpha_tol) or alpha_tol <= 0:
        raise ValueError("alpha_tol must be finite and positive")
    if not np.isfinite(alpha_max) or not 0 < alpha_max < 1:
        raise ValueError("alpha_max must be strictly between zero and one")
    if not all(isinstance(value, bool) for value in (refine, positive_only, progress)):
        raise ValueError("refine, positive_only and progress must be boolean")
    requested = sorted({float(alpha) for alpha in initial_alphas})
    if not requested or any(not np.isfinite(a) or not 0 <= a < 1 for a in requested):
        raise ValueError("initial_alphas must be nonempty with 0 <= alpha < 1")
    scan = {a for a in requested if a <= alpha_max}
    if refine:
        scan.update(a for a in OVERVIEW_ALPHAS if a <= alpha_max)
        scan.add(alpha_max)
    if not scan:
        raise ValueError("No requested alpha is below alpha_max")
    values, phases = {}, {}

    def sample(alpha, phase, bar):
        if alpha not in values:
            error = float(evaluate(alpha))
            if not np.isfinite(error) or error < 0:
                raise ValueError(f"evaluate({alpha}) returned invalid RMSE {error}")
            values[alpha], phases[alpha] = error, phase
            bar.set_postfix(alpha=f"{alpha:.5g}", rmse=f"{error:.5g}")
            bar.update()

    with tqdm(total=len(scan), desc="Alpha: overview", disable=not progress) as bar:
        for alpha in sorted(scan):
            sample(alpha, "initial", bar)

    def transitions():
        ordered = sorted(values)
        return [
            {
                "lo": lo,
                "hi": hi,
                "lo_allowed": values[lo] <= limit_rmse,
                "hi_allowed": values[hi] <= limit_rmse,
                "width": hi - lo,
            }
            for lo, hi in pairwise(ordered)
            if (values[lo] <= limit_rmse) != (values[hi] <= limit_rmse)
        ]

    if refine:
        remaining = sum(
            max(0, int(np.ceil(np.log2(b["width"]) - np.log2(alpha_tol))))
            for b in transitions()
        )
        with tqdm(
            total=remaining, desc="Alpha: refinement", disable=not progress
        ) as bar:
            while True:
                unfinished = [b for b in transitions() if b["width"] > alpha_tol]
                if not unfinished:
                    break
                for bracket in unfinished:
                    mid = (bracket["lo"] + bracket["hi"]) / 2
                    if mid in (bracket["lo"], bracket["hi"]):
                        raise ValueError("alpha_tol is below floating-point resolution")
                    sample(mid, "refinement", bar)
    brackets = transitions()
    eligible = [
        a
        for a, error in values.items()
        if error <= limit_rmse and (a > 0 or not positive_only)
    ]
    chosen = max(eligible) if eligible else None
    zero_allowed = values.get(0.0, np.inf) <= limit_rmse
    status = (
        "only_zero_eligible"
        if chosen is None and zero_allowed
        else "no_eligible_alpha"
        if chosen is None
        else "zero_conservatism"
        if chosen == 0
        else "positive_selected"
    )
    width = max((b["width"] for b in brackets), default=0.0)
    metadata = {
        "status": status,
        "selected_alpha": chosen,
        "positive_only": positive_only,
        "alpha_tol": alpha_tol,
        "alpha_max": alpha_max,
        "refine": refine,
        "limit_rmse": limit_rmse,
        "initial_alphas": requested,
        "scan_alphas": sorted(scan),
        "ignored_initial_above_cap": [a for a in requested if a > alpha_max],
        "n_evaluations": len(values),
        "brackets": brackets,
        "max_transition_width": width,
        "transition_precision_met": width <= alpha_tol,
        "upper_cap_selected": chosen == alpha_max,
        "scope": "maximum_evaluated_alpha_with_local_transition_precision",
        "global_maximum_guaranteed": False,
    }
    table = pd.DataFrame(
        [
            {
                "alpha": a,
                "val_rmse": values[a],
                "phase": phases[a],
                "allowed": values[a] <= limit_rmse,
            }
            for a in sorted(values)
        ]
    )
    return AlphaSearchResult(table, chosen, brackets, metadata)
