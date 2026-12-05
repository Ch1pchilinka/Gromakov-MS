"""Compare legacy and modern builds of Lange's RIT on *identical saved data*.

No fitted models are saved. The script writes numeric .npz snapshots and JSON metadata.

Run from the root of the relevant project (see instructions in ChatGPT).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np


REGRESSION_ALPHAS = (
    ("none", None, 30),
    ("zero", 0.0, 30),
    ("mid", 0.5, 100),
    ("high", 0.9, 30),
    ("very_high", 0.99, 30),
)


def make_data(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    X = rng.normal(size=(5000, 5))
    y_reg = X[:, 0] * X[:, 1] + 0.5 * X[:, 2]
    y_cls = np.logical_xor(X[:, 0] > 0, X[:, 1] > 0).astype(np.int64)
    np.savez_compressed(directory / "data.npz", X=X, y_reg=y_reg, y_cls=y_cls)
    print("Created identical datasets:", directory / "data.npz")
    print("Regression: first 4000 train / last 1000 test")
    print("Classification: same split and same X")


def make_forest(task: str, alpha: float | None, count: int, legacy: bool):
    kwargs = dict(
        rit_alpha=alpha,
        n_estimators=count,
        max_depth=8,
        min_samples_leaf=5,
        max_features=1.0,
        n_jobs=8,
        random_state=42,
    )
    if legacy:
        # Original repository's sklearn-1.6 constructor compatibility shim.
        from interaction_research.utils import make_rit_forest
        return make_rit_forest(
            task="regression" if task == "regression" else "classification",
            backend="cpu",
            report_backend=False,
            **kwargs,
        )

    from rit.ensemble import RandomForestClassifier, RandomForestRegressor

    cls = RandomForestRegressor if task == "regression" else RandomForestClassifier
    return cls(**kwargs)


def save_tree_arrays(snapshot: dict, prefix: str, forest) -> None:
    """Store structure of *every* tree, not the fitted forest objects."""
    trees = [est.tree_ for est in forest.estimators_]
    snapshot[prefix + "_n_nodes"] = np.asarray([t.node_count for t in trees], dtype=np.int64)
    for key in (
        "feature", "threshold", "children_left", "children_right",
        "impurity", "n_node_samples", "weighted_n_node_samples",
    ):
        snapshot[prefix + "_" + key] = np.concatenate(
            [np.asarray(getattr(t, key)) for t in trees]
        )
    snapshot[prefix + "_feature_importances"] = np.asarray(forest.feature_importances_)


def run_models(directory: Path, legacy: bool) -> None:
    from sklearn.metrics import accuracy_score, r2_score
    import sklearn
    import rit

    if legacy:
        from interaction_research.utils import configure_rit_warnings
        configure_rit_warnings()

    with np.load(directory / "data.npz", allow_pickle=False) as data:
        X = data["X"]
        y_reg = data["y_reg"]
        y_cls = data["y_cls"]

    X_train, X_test = X[:4000], X[4000:]
    snapshot: dict[str, np.ndarray] = {}
    summary: dict = {
        "mode": "legacy" if legacy else "modern",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "rit_file": str(Path(rit.__file__).resolve()),
        "data_sha256": hashlib.sha256((directory / "data.npz").read_bytes()).hexdigest(),
        "models": {},
    }

    for label, alpha, count in REGRESSION_ALPHAS:
        prefix = "reg_" + label
        model = make_forest("regression", alpha, count, legacy)
        start = time.perf_counter()
        model.fit(X_train, y_reg[:4000])
        elapsed = time.perf_counter() - start
        pred = np.asarray(model.predict(X_test))
        score = float(r2_score(y_reg[4000:], pred))
        snapshot[prefix + "_prediction"] = pred
        save_tree_arrays(snapshot, prefix, model)
        summary["models"][prefix] = {
            "rit_alpha": alpha,
            "n_estimators": count,
            "r2": score,
            "fit_seconds": round(elapsed, 2),
            "total_nodes": int(np.sum(snapshot[prefix + "_n_nodes"])),
        }
        print(f"{prefix:16} R2={score:.15f}  trees={count}  fit={elapsed:.1f}s", flush=True)

    # Classification checks the updated __sklearn_tags__ and predict_proba APIs.
    prefix = "classifier"
    model = make_forest("classification", 0.5, 40, legacy)
    start = time.perf_counter()
    model.fit(X_train, y_cls[:4000])
    elapsed = time.perf_counter() - start
    prediction = np.asarray(model.predict(X_test))
    probability = np.asarray(model.predict_proba(X_test))
    accuracy = float(accuracy_score(y_cls[4000:], prediction))
    snapshot[prefix + "_prediction"] = prediction
    snapshot[prefix + "_proba"] = probability
    snapshot[prefix + "_classes"] = np.asarray(model.classes_)
    save_tree_arrays(snapshot, prefix, model)
    summary["models"][prefix] = {
        "rit_alpha": 0.5,
        "n_estimators": 40,
        "accuracy": accuracy,
        "fit_seconds": round(elapsed, 2),
        "total_nodes": int(np.sum(snapshot[prefix + "_n_nodes"])),
        "proba_rows_sum_to_one": bool(np.allclose(probability.sum(axis=1), 1.0)),
    }
    print(f"{prefix:16} accuracy={accuracy:.15f}  trees=40  fit={elapsed:.1f}s", flush=True)

    try:
        from sklearn.utils import get_tags
        tags = get_tags(model)
        summary["classifier_tags"] = {
            "estimator_type": tags.estimator_type,
            "multi_label": tags.classifier_tags.multi_label,
            "allow_nan": tags.input_tags.allow_nan,
        }
        print("classifier_tags:", summary["classifier_tags"])
    except Exception as exc:
        summary["classifier_tags_error"] = f"{type(exc).__name__}: {exc}"
        print("classifier_tags ERROR:", summary["classifier_tags_error"])

    name = "old" if legacy else "new"
    np.savez_compressed(directory / f"{name}.npz", **snapshot)
    (directory / f"{name}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Saved numeric snapshots:", directory / f"{name}.npz")
    print("Saved run metadata:", directory / f"{name}.json")


def compare(directory: Path) -> None:
    old_meta = json.loads((directory / "old.json").read_text(encoding="utf-8"))
    new_meta = json.loads((directory / "new.json").read_text(encoding="utf-8"))
    if old_meta["data_sha256"] != new_meta["data_sha256"]:
        raise SystemExit("FAIL: old and new used different data.npz files!")

    print("Old environment:", old_meta["python"], old_meta["sklearn"], old_meta["rit_file"])
    print("New environment:", new_meta["python"], new_meta["sklearn"], new_meta["rit_file"])
    print("Identical data SHA256: YES")
    print("\nQuality metrics (old -> new):")
    for name in old_meta["models"]:
        old = old_meta["models"][name]
        new = new_meta["models"][name]
        metric = "accuracy" if name == "classifier" else "r2"
        print(
            f"  {name:16} {old[metric]:.15f} -> {new[metric]:.15f} "
            f"delta={new[metric] - old[metric]:+.3e}"
        )
    print("\nComparison of numerical snapshots:")
    mismatches = []
    with np.load(directory / "old.npz", allow_pickle=False) as old, np.load(
        directory / "new.npz", allow_pickle=False
    ) as new:
        keys_old, keys_new = set(old.files), set(new.files)
        if keys_old != keys_new:
            print("FAIL: arrays missing:", sorted(keys_old ^ keys_new))
            mismatches.extend(sorted(keys_old ^ keys_new))
        for key in sorted(keys_old & keys_new):
            a, b = old[key], new[key]
            if a.shape != b.shape:
                print(f"  FAIL {key}: shapes {a.shape} vs {b.shape}")
                mismatches.append(key)
                continue
            if np.issubdtype(a.dtype, np.integer) and np.issubdtype(b.dtype, np.integer):
                same = bool(np.array_equal(a, b))
                diff = int(np.count_nonzero(a != b))
                suffix = f"different items={diff}" if not same else ""
            else:
                same = bool(np.allclose(a, b, atol=1e-12, rtol=1e-10, equal_nan=True))
                diff = float(np.max(np.abs(a - b))) if a.size else 0.0
                suffix = f"max_abs_diff={diff:.3e}" if not same else ""
            if not same:
                print(f"  FAIL {key}: {suffix}")
                mismatches.append(key)
        print(f"\nArrays compared: {len(keys_old & keys_new)}; mismatches: {len(mismatches)}")
    for name, metadata in (("old", old_meta), ("new", new_meta)):
        if "classifier_tags_error" in metadata:
            print(f"WARNING: {name} get_tags() error: {metadata['classifier_tags_error']}")
        else:
            print(f"{name} classifier_tags: {metadata['classifier_tags']}")
    print("RESULT:", "PASS - identical numerical behavior at given tolerance" if not mismatches else
          "DIFFERENCES - send the output so we can diagnose them")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("data", "old", "new", "compare"))
    parser.add_argument("--dir", type=Path, default=Path("/tmp/rit-parity"))
    args = parser.parse_args()
    if args.stage == "data":
        make_data(args.dir)
    elif args.stage in ("old", "new"):
        args.dir.mkdir(parents=True, exist_ok=True)
        run_models(args.dir, legacy=args.stage == "old")
    else:
        compare(args.dir)


if __name__ == "__main__":
    main()
