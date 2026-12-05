"""Detection metrics on an explicit candidate universe, with honest ties.

Ranking follows signed scores. Only the concentration statistic converts them
to positive or absolute mass, as requested by ``score_mass``. AP uses sklearn's
threshold-grouped convention; Precision/Recall@K average over uniformly random
orders inside an equal-score group. Exact, strict-subset and strict-superset
recovery are separate evaluation modes.
"""

from collections.abc import Mapping
from numbers import Integral

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

__all__ = ["evaluate_interactions"]


def _candidate(value):
    supplied = tuple(value)
    if not supplied or any(
        isinstance(j, bool) or not isinstance(j, Integral) or j < 0 for j in supplied
    ):
        raise ValueError("Candidates must contain nonnegative integer feature indices")
    result = tuple(sorted(map(int, supplied)))
    if len(set(result)) != len(result):
        raise ValueError("A candidate cannot repeat a feature")
    return result


def evaluate_interactions(
    scores,
    truth,
    *,
    candidates=None,
    missing="raise",
    k=(1, 3, 5),
    match="exact",
    score_mass="positive",
):
    """Return ranking, retrieval and score-concentration metrics as a dictionary.

    Without ``candidates``, the universe is exactly the supplied score keys.
    With an explicit universe, keys outside it are reported and ignored; absent
    scores raise unless ``missing='zero'`` is explicitly selected. Exact mode
    requires all truth groups to belong to the universe, preventing silently
    inflated recall/AP from a detector's sparse output.

    ``match='subset'`` counts only *strict* subsets of a truth group; ``superset``
    counts only strict supersets. Thus an exact match is not mixed into either
    mode. Recall is over positive candidate labels under the selected mode.
    ``true_ranks`` likewise describes these positive candidate groups.

    All ranks are one based. Rank ranges include every member of a tie; the
    first-positive expected rank uses random ordering within its tie group.
    K above the number of candidates is capped, recorded in ``effective_k``.
    Undefined AP, AUC, recall, margins and zero-total score fractions are NaN.
    ``score_mass='positive'`` clips negative scores for concentration only;
    ``'absolute'`` uses magnitudes and ``'nonnegative'`` rejects negative scores.
    Concentration is not a probability of scientific correctness.
    """
    if not isinstance(scores, Mapping):
        raise TypeError("scores must be a mapping from feature groups to scores")
    if missing not in {"raise", "zero"}:
        raise ValueError("missing must be 'raise' or 'zero'")
    if match not in {"exact", "subset", "superset"}:
        raise ValueError("match must be 'exact', 'subset' or 'superset'")
    if score_mass not in {"positive", "absolute", "nonnegative"}:
        raise ValueError("Unknown score_mass policy")
    supplied = {}
    for group, value in scores.items():
        group = _candidate(group)
        if group in supplied:
            raise ValueError("Duplicate score keys after canonicalizing feature order")
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("Scores must be finite")
        supplied[group] = value
    truth = tuple(sorted({_candidate(group) for group in truth}))
    if candidates is None:
        universe = tuple(sorted(supplied))
    else:
        groups = [_candidate(group) for group in candidates]
        if len(set(groups)) != len(groups):
            raise ValueError("Duplicate candidates")
        universe = tuple(sorted(groups))
    if not universe:
        raise ValueError("Provide a nonempty candidate universe")
    outside_truth = tuple(group for group in truth if group not in universe)
    if match == "exact" and outside_truth:
        raise ValueError(
            "Exact truth contains groups outside the candidate universe. Include them "
            "in candidates and explicitly use missing='zero' for absent scores."
        )
    absent = tuple(group for group in universe if group not in supplied)
    if absent and missing == "raise":
        raise ValueError(
            "Candidates lack scores; explicitly set missing='zero' to fill"
        )
    values = np.asarray([supplied.get(group, 0.0) for group in universe])
    if score_mass == "nonnegative" and np.any(values < 0):
        raise ValueError("score_mass='nonnegative' cannot accept negative scores")
    if isinstance(k, Integral) and not isinstance(k, bool):
        k = (k,)
    else:
        k = tuple(k)
    if not k or any(
        isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in k
    ):
        raise ValueError("k must contain positive integers")
    k = tuple(dict.fromkeys(map(int, k)))
    truth_sets = [set(group) for group in truth]
    matches = {}
    for group in universe:
        current = set(group)
        matches[group] = tuple(
            target
            for target, target_set in zip(truth, truth_sets)
            if (
                current == target_set
                if match == "exact"
                else current < target_set
                if match == "subset"
                else current > target_set
            )
        )
    positive = np.asarray([bool(matches[group]) for group in universe])
    n_positive, n = int(positive.sum()), len(universe)
    precision, recall, effective = {}, {}, {}
    descending = np.sort(values)[::-1]
    for requested in k:
        actual = min(requested, n)
        boundary = descending[actual - 1]
        above, tied = values > boundary, values == boundary
        expected_hits = (
            positive[above].sum() + (actual - above.sum()) * positive[tied].mean()
        )
        precision[requested] = float(expected_hits / actual)
        recall[requested] = float(expected_hits / n_positive) if n_positive else np.nan
        effective[requested] = actual
    ranks = {}
    for group, value, is_true in zip(universe, values, positive):
        if is_true:
            greater, ties = int(np.sum(values > value)), int(np.sum(values == value))
            ranks[group] = {
                "min": greater + 1,
                "max": greater + ties,
                "mid": greater + (ties + 1) / 2,
                "n_greater": greater,
                "n_tied": ties,
            }
    if n_positive:
        top_true = values[positive].max()
        greater = int(np.sum(values > top_true))
        tied = values == top_true
        size, positives = int(tied.sum()), int(positive[tied].sum())
        first = {
            "min": greater + 1,
            "max": greater + size - positives + 1,
            "expected": greater + (size + 1) / (positives + 1),
        }
    else:
        first = {"min": np.nan, "max": np.nan, "expected": np.nan}
    mass = np.abs(values) if score_mass == "absolute" else np.maximum(values, 0)
    # Scaling protects concentration against overflow of many large scores.
    scale = mass.max()
    scaled = mass / scale if scale else mass
    share = float(scaled[positive].sum() / scaled.sum()) if scale else np.nan
    margin, normalized_margin = np.nan, np.nan
    if 0 < n_positive < n:
        weakest_true = float(values[positive].min())
        strongest_false = float(values[~positive].max())
        margin = weakest_true - strongest_false
        margin_scale = max(abs(weakest_true), abs(strongest_false))
        if margin_scale:
            low, high = weakest_true / margin_scale, strongest_false / margin_scale
            normalized_margin = (low - high) / (abs(low) + abs(high))
    # AP/AUC depend only on order and ties. Integer score levels preserve both
    # without overflowing sklearn's score differences or merging tiny values.
    ranking_scores = np.unique(values, return_inverse=True)[1]
    return {
        "average_precision": float(average_precision_score(positive, ranking_scores))
        if n_positive
        else np.nan,
        "roc_auc": float(roc_auc_score(positive, ranking_scores))
        if 0 < n_positive < n
        else np.nan,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "effective_k": effective,
        "true_ranks": ranks,
        "first_true_rank": first,
        "true_score_fraction": share,
        "score_margin": margin,
        "normalized_margin": normalized_margin,
        "n_candidates": n,
        "n_positive": n_positive,
        "n_negative": n - n_positive,
        "match": match,
        "score_mass": score_mass,
        "candidates": universe,
        "positive_candidates": tuple(
            group for group, flag in zip(universe, positive) if flag
        ),
        "matched_truth": {
            group: targets for group, targets in matches.items() if targets
        },
        "filled_candidates": absent,
        "ignored_score_candidates": tuple(
            group for group in supplied if group not in universe
        ),
        "truth": truth,
    }
