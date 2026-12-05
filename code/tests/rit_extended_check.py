"""Extended old/new compatibility checks for Lange's original RIT.

Checks NaNs, sample_weight, OOB, nonzero ccp_alpha and multioutput on
identical data. Every scenario runs in an isolated subprocess, so even a
Cython/C++ segmentation fault cannot prevent the remaining tests.

Commands (run the same file with each environment):
    uv run python tests/rit_extended_check.py data
    PYTHONPATH=src env/bin/python ../Gromakov-MS/code/tests/rit_extended_check.py old
    uv run python tests/rit_extended_check.py new
    uv run python tests/rit_extended_check.py compare

Only small numeric .npz snapshots and .json reports are written, never models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

CASES = (
    "missing_regression",
    "missing_classification",
    "sample_weight_regression",
    "sample_weight_classification",
    "oob_regression",
    "oob_classification",
    "pruning_regression",
    "pruning_classification",
    "multioutput_regression",
    "multioutput_classification",
)
DEFAULT_DIR = Path("/tmp/rit-extended-parity")
FLOAT_ATOL = 1e-12
FLOAT_RTOL = 1e-10


def data_file(root: Path) -> Path:
    return root / "data.npz"


def dataset(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261201)
    X = rng.normal(size=(500, 5)).astype(np.float64)
    y_reg = X[:, 0] * X[:, 1] + 0.5 * X[:, 2]
    y_cls = np.logical_xor(X[:, 0] > 0, X[:, 1] > 0).astype(np.int64)
    y_multi_reg = np.column_stack((y_reg, 1.5 * X[:, 3] - 0.8 * X[:, 4]))
    y_multi_cls = np.column_stack((y_cls, (X[:, 2] + 0.5 * X[:, 3] > 0).astype(np.int64)))

    X_missing = X.copy()
    X_missing[::13, 0] = np.nan
    X_missing[::19, 2] = np.nan

    sample_weight = np.where(np.abs(X[:, 0]) > 0.8, 7.0, 0.3)
    sample_weight[::29] = 0.0

    np.savez_compressed(
        data_file(root),
        X=X,
        X_missing=X_missing,
        y_reg=y_reg,
        y_cls=y_cls,
        y_multi_reg=y_multi_reg,
        y_multi_cls=y_multi_cls,
        sample_weight=sample_weight,
    )
    print("Common dataset:", data_file(root))
    print("Train: first 350 rows; test: remaining 150 rows")
    print("Features: 5; NaNs in features 0 and 2; 2 regression/classification outputs")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def model_factory(task: str, mode: str, **updates):
    kwargs = dict(
        n_estimators=12,
        max_depth=6,
        min_samples_leaf=3,
        max_features=1.0,
        random_state=42,
        n_jobs=1,                  # easy traceback, deterministic, no nested parallelism
        rit_alpha=0.5,
        bootstrap=True,
    )
    kwargs.update(updates)
    if mode == "old":
        from interaction_research.utils import make_rit_forest
        return make_rit_forest(
            task="regression" if task == "regression" else "classification",
            backend="cpu",
            report_backend=False,
            **kwargs,
        )
    from rit.ensemble import RandomForestRegressor, RandomForestClassifier
    cls = RandomForestRegressor if task == "regression" else RandomForestClassifier
    return cls(**kwargs)


def numerical_tree_snapshot(model, key: str, arrays: dict) -> None:
    trees = [est.tree_ for est in model.estimators_]
    arrays[f"{key}_tree_lengths"] = np.asarray([t.node_count for t in trees], dtype=np.int64)
    for attr in (
        "feature", "threshold", "children_left", "children_right",
        "impurity", "n_node_samples", "weighted_n_node_samples",
    ):
        arrays[f"{key}_{attr}"] = np.concatenate([np.asarray(getattr(t, attr)) for t in trees])
    arrays[f"{key}_importance"] = np.asarray(model.feature_importances_)


def predictions_snapshot(model, X_test, task: str, key: str, arrays: dict) -> None:
    arrays[f"{key}_predict"] = np.asarray(model.predict(X_test))
    if task == "classification":
        probabilities = model.predict_proba(X_test)
        probs = probabilities if isinstance(probabilities, list) else [probabilities]
        for i, p in enumerate(probs):
            arrays[f"{key}_proba_{i}"] = np.asarray(p)
            if not np.allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-8):
                raise AssertionError(f"{key}: predicted class probabilities do not sum to 1")


def run_one_case(case: str, mode: str, root: Path):
    from sklearn.metrics import accuracy_score, r2_score

    if mode == "old":
        from interaction_research.utils import configure_rit_warnings
        configure_rit_warnings()

    with np.load(data_file(root), allow_pickle=False) as d:
        X = np.asarray(d["X"])
        X_nan = np.asarray(d["X_missing"])
        y_reg = np.asarray(d["y_reg"])
        y_cls = np.asarray(d["y_cls"])
        y_multi_reg = np.asarray(d["y_multi_reg"])
        y_multi_cls = np.asarray(d["y_multi_cls"])
        weights = np.asarray(d["sample_weight"])

    task = "classification" if case.endswith("classification") else "regression"
    arrays: dict[str, np.ndarray] = {}
    metrics = {}
    if case.startswith("multioutput"):
        y = y_multi_cls if task == "classification" else y_multi_reg
    else:
        y = y_cls if task == "classification" else y_reg
    Xt = X_nan if case.startswith("missing") else X
    Xtr, Xte = Xt[:350], Xt[350:]
    ytr, yte = y[:350], y[350:]

    overrides = {}
    if case.startswith("oob"):
        overrides.update(n_estimators=60, oob_score=True)
    if case.startswith("pruning"):
        overrides.update(n_estimators=8, ccp_alpha=0.02)

    model = model_factory(task, mode, **overrides)
    if case.startswith("sample_weight"):
        # Nonuniform and zero weights, plus an unweighted baseline to verify effect.
        baseline = model_factory(task, mode)
        baseline.fit(Xtr, ytr)
        predictions_snapshot(baseline, Xte, task, "baseline", arrays)
        numerical_tree_snapshot(baseline, "baseline", arrays)
        model.fit(Xtr, ytr, sample_weight=weights[:350])
        predictions_snapshot(model, Xte, task, "weighted", arrays)
        numerical_tree_snapshot(model, "weighted", arrays)
        metrics["prediction_changed_from_unweighted"] = bool(
            np.any(np.asarray(arrays["baseline_predict"]) != np.asarray(arrays["weighted_predict"]))
        )
        metrics["training_weight_sum"] = float(weights[:350].sum())
    elif case.startswith("pruning"):
        # Nonzero ccp_alpha invokes sklearn's native pruning on a RIT Cython Tree.
        # This is isolated intentionally in case it segfaults.
        baseline = model_factory(task, mode, n_estimators=8, ccp_alpha=0.0)
        baseline.fit(Xtr, ytr)
        predictions_snapshot(baseline, Xte, task, "unpruned", arrays)
        numerical_tree_snapshot(baseline, "unpruned", arrays)
        model.fit(Xtr, ytr)
        predictions_snapshot(model, Xte, task, "pruned", arrays)
        numerical_tree_snapshot(model, "pruned", arrays)
        metrics["unpruned_total_nodes"] = int(sum(est.tree_.node_count for est in baseline.estimators_))
        metrics["pruned_total_nodes"] = int(sum(est.tree_.node_count for est in model.estimators_))
        metrics["pruned_not_larger"] = metrics["pruned_total_nodes"] <= metrics["unpruned_total_nodes"]
        if not metrics["pruned_not_larger"]:
            raise AssertionError("ccp_alpha increased total node count")
        metrics["pruning_reduced_nodes"] = metrics["pruned_total_nodes"] < metrics["unpruned_total_nodes"]
    else:
        model.fit(Xtr, ytr)
        predictions_snapshot(model, Xte, task, "model", arrays)
        numerical_tree_snapshot(model, "model", arrays)

    prediction = np.asarray(model.predict(Xte))
    if not np.isfinite(prediction).all():
        raise AssertionError("Non-finite predictions")
    if task == "classification":
        metrics["accuracy"] = float(accuracy_score(yte, prediction))
    else:
        metrics["r2"] = float(r2_score(yte, prediction))

    metrics["prediction_shape"] = list(prediction.shape)
    if case.startswith("oob"):
        metrics["oob_score"] = float(model.oob_score_)
        oob_name = "oob_decision_function_" if task == "classification" else "oob_prediction_"
        oob = getattr(model, oob_name)
        if isinstance(oob, list):
            for i, part in enumerate(oob):
                arrays[f"oob_{i}"] = np.asarray(part)
        else:
            arrays["oob_values"] = np.asarray(oob)
        metrics["oob_shape"] = list(np.shape(oob))
        metrics["oob_finite"] = bool(np.isfinite(np.asarray(oob)).all())
        if not metrics["oob_finite"]:
            raise AssertionError("Non-finite OOB predictions; increase trees or investigate OOB")
    if case.startswith("missing"):
        metrics["n_nan_train"] = int(np.isnan(Xtr).sum())
        metrics["n_nan_test"] = int(np.isnan(Xte).sum())
    if case.startswith("multioutput"):
        metrics["n_outputs"] = int(model.n_outputs_)
        if prediction.shape != (len(Xte), 2) or metrics["n_outputs"] != 2:
            raise AssertionError("Incorrect multioutput prediction shape")
    return arrays, metrics


def worker(case: str, mode: str, root: Path) -> None:
    import faulthandler
    faulthandler.enable()
    import sklearn
    import rit

    destination = root / mode
    destination.mkdir(parents=True, exist_ok=True)
    report = {
        "case": case,
        "mode": mode,
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "rit_file": str(Path(rit.__file__).resolve()),
        "data_sha256": sha256(data_file(root)),
    }
    started = time.monotonic()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("default")
            arrays, metrics = run_one_case(case, mode, root)
        np.savez_compressed(destination / f"{case}.npz", **arrays)
        report.update(status="ok", metrics=metrics, n_arrays=len(arrays))
        report["warnings"] = sorted(set(f"{w.category.__name__}: {w.message}" for w in caught))[:10]
    except Exception as exc:
        report.update(status="error", error_type=type(exc).__name__, error=str(exc),
                      traceback=traceback.format_exc(limit=7))
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    json_write(destination / f"{case}.json", report)
    print(f"{case}: {report['status']}", flush=True)


def run_suite(mode: str, root: Path, timeout: int) -> None:
    if not data_file(root).exists():
        raise SystemExit(f"Data absent: run ... rit_extended_check.py data first")
    destination = root / mode
    destination.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": mode,
        "python": platform.python_version(),
        "data_sha256": sha256(data_file(root)),
        "cases": {},
    }
    for case in CASES:
        # Clear prior outputs, so an earlier PASS cannot hide a new crash.
        for suffix in (".json", ".npz"):
            (destination / f"{case}{suffix}").unlink(missing_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "worker", mode,
               "--case", case, "--dir", str(root)]
        env = os.environ.copy()
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            env[key] = "1"
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
            path = destination / f"{case}.json"
            if path.exists():
                report = json.loads(path.read_text(encoding="utf-8"))
                if result.returncode != 0:
                    report.update(status="crash", returncode=result.returncode)
            else:
                report = {"case": case, "mode": mode, "status": "crash",
                          "returncode": result.returncode,
                          "stderr_tail": result.stderr[-2500:]}
        except subprocess.TimeoutExpired:
            report = {"case": case, "mode": mode, "status": "timeout",
                      "timeout_seconds": timeout}
        json_write(destination / f"{case}.json", report)
        summary["cases"][case] = report["status"]
        extra = ""
        if report["status"] == "error":
            extra = f" ({report['error_type']}: {report['error'][:110]})"
        elif report["status"] == "crash":
            extra = f" (exit {report.get('returncode')}; {report.get('stderr_tail', '')[-100:]})"
        elif report["status"] == "timeout":
            extra = f" (>{timeout}s)"
        print(f"{case:29} {report['status'].upper()}{extra}", flush=True)
    json_write(destination / "summary.json", summary)
    print("Saved only numeric snapshots/JSON under:", destination)


def arrays_match(old_path: Path, new_path: Path):
    mismatches = []
    count = 0
    with np.load(old_path, allow_pickle=False) as old, np.load(new_path, allow_pickle=False) as new:
        keys_old, keys_new = set(old.files), set(new.files)
        for key in sorted(keys_old ^ keys_new):
            mismatches.append(f"{key}: only present in one version")
        for key in sorted(keys_old & keys_new):
            count += 1
            a, b = old[key], new[key]
            if a.shape != b.shape:
                mismatches.append(f"{key}: shapes {a.shape} vs {b.shape}")
                continue
            if np.issubdtype(a.dtype, np.integer) and np.issubdtype(b.dtype, np.integer):
                if not np.array_equal(a, b):
                    mismatches.append(f"{key}: integer values differ")
                continue
            if np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number):
                identical = bool(np.allclose(a, b, atol=FLOAT_ATOL, rtol=FLOAT_RTOL, equal_nan=True))
                if not identical:
                    if a.size:
                        delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
                        amount = float(np.nanmax(delta)) if np.isfinite(delta).any() else float("inf")
                        detail = f"max difference {amount:.3e}"
                    else:
                        detail = "empty"
                    mismatches.append(f"{key}: {detail}")
            elif not np.array_equal(a, b):
                mismatches.append(f"{key}: values differ")
    return count, mismatches


def compare(root: Path) -> None:
    old_dir, new_dir = root / "old", root / "new"
    rows = []
    bad = 0
    both_unsupported = 0
    both_ok = 0
    for case in CASES:
        try:
            old = json.loads((old_dir / f"{case}.json").read_text(encoding="utf-8"))
            new = json.loads((new_dir / f"{case}.json").read_text(encoding="utf-8"))
        except FileNotFoundError as e:
            print("Missing result:", e, "\nRun the old and new stages first.")
            return
        if old.get("data_sha256") != new.get("data_sha256") or (old.get("data_sha256") is None):
            print(f"{case:29} FAIL: inputs missing / differ")
            bad += 1
            continue
        s_old, s_new = old["status"], new["status"]
        if s_old == s_new == "ok":
            n, diff = arrays_match(old_dir / f"{case}.npz", new_dir / f"{case}.npz")
            if diff:
                bad += 1
                status = "DIFFERENCE"
                print(f"{case:29} {status} ({n} arrays; {len(diff)} mismatches)")
                for detail in diff[:7]:
                    print("    ", detail)
            else:
                status = "MATCH"
                both_ok += 1
                print(f"{case:29} MATCH ({n} numeric arrays)")
            o, z = old.get("metrics", {}), new.get("metrics", {})
            for metric in ("r2", "accuracy", "oob_score", "unpruned_total_nodes", "pruned_total_nodes", "n_outputs", "prediction_changed_from_unweighted", "pruned_not_larger", "pruning_reduced_nodes"):
                if metric in o or metric in z:
                    a, b = o.get(metric), z.get(metric)
                    eq = a == b if isinstance(a, (bool, str, type(None))) else (
                        a is not None and b is not None and np.isclose(a, b, rtol=FLOAT_RTOL, atol=FLOAT_ATOL))
                    print(f"    {metric}: old={a!r}, new={b!r}" + ("" if eq else "  <-- DIFFERENCE"))
                    if not eq:
                        bad += 1
        elif s_old == s_new == "error":
            both_unsupported += 1
            status = "ERROR_IN_BOTH"
            print(f"{case:29} {status}")
            print(f"    old: {old.get('error_type')}: {old.get('error', '')[:180]}")
            print(f"    new: {new.get('error_type')}: {new.get('error', '')[:180]}")
        else:
            bad += 1
            status = "REGRESSION_OR_CRASH"
            print(f"{case:29} {status}")
            print(f"    old: {s_old} {old.get('error_type', '')} {old.get('error', '')[:180]}")
            print(f"    new: {s_new} {new.get('error_type', '')} {new.get('error', '')[:180]}")
        rows.append((case, status))
    print(f"\nSummary: {both_ok} matched, {both_unsupported} failed in both, {bad} differences/crashes")
    if bad:
        print("RESULT: INVESTIGATE differences (send this output)")
    elif both_unsupported:
        print("RESULT: NUMERICAL PARITY FOR SUPPORTED CASES; some features failed in both builds")
    else:
        print("RESULT: PASS (all extended cases matched)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("data", "old", "new", "compare", "worker"))
    parser.add_argument("mode", nargs="?", choices=("old", "new"))
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    if args.stage == "data":
        dataset(args.dir)
    elif args.stage in ("old", "new"):
        run_suite(args.stage, args.dir, args.timeout)
    elif args.stage == "worker":
        if args.mode is None or args.case is None:
            parser.error("worker requires mode and --case")
        worker(args.case, args.mode, args.dir)
    else:
        compare(args.dir)


if __name__ == "__main__":
    main()
