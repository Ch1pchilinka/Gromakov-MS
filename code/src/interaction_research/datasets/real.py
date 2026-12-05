from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.datasets import load_diabetes as _sklearn_diabetes


_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "real"
_CALIFORNIA_FEATURES = (
    "MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup",
    "Latitude", "Longitude",
)
_CREDIT_FEATURES = (
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", "PAY_0", "PAY_2",
    "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    *(f"BILL_AMT{i}" for i in range(1, 7)),
    *(f"PAY_AMT{i}" for i in range(1, 7)),
)


def _raw_path(name, data_dir):
    directory = _DATA_DIR if data_dir is None else Path(data_dir)
    return directory / name / "raw.csv"


def _missing_file(path):
    return FileNotFoundError(
        f"Dataset file not found: {path}. Use download=True to fetch it."
    )


def _arrays(frame, features, target, shape, name):
    required = [*features, target]
    if not set(required).issubset(frame.columns):
        raise ValueError(f"{name}: expected source columns {required}")
    X = frame.loc[:, list(features)].to_numpy(dtype=np.float64)
    y = frame[target].to_numpy(dtype=np.float64)
    if X.shape != shape or y.shape != (shape[0],):
        raise ValueError(f"{name}: expected X shape {shape}, got {X.shape}")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f"{name}: source contains missing or nonfinite values")
    return X, y


def _load_csv(name, url, features, target, shape, data_dir, download, *,
              sep=",", aliases=None):
    path = _raw_path(name, data_dir)
    payload = None
    if path.is_file():
        source = path
    else:
        if not download:
            raise _missing_file(path)
        request = Request(url, headers={"User-Agent": "interaction-research"})
        try:
            with urlopen(request, timeout=60) as response:
                payload = response.read()
        except OSError as error:
            raise RuntimeError(
                f"Could not download {name} from {url}. "
                f"Place the source CSV at {path} or retry the download."
            ) from error
        source = BytesIO(payload)
    frame = pd.read_csv(source, sep=sep, float_precision="round_trip")
    if aliases:
        frame = frame.rename(columns=aliases)
    X, y = _arrays(frame, features, target, shape, name)
    if name == "credit_default":
        if not np.isin(y, (0, 1)).all():
            raise ValueError("credit_default: target must contain binary labels 0/1")
        y = y.astype(np.int64)
    if payload is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return X, y


def load_airfoil(data_dir=None, *, download=True):
    """UCI 291 Airfoil Self-Noise: 1503 rows, five inputs, sound pressure target.

    Feature order: frequency, attack angle, chord length, free-stream velocity,
    suction-side displacement thickness. Values retain the UCI units.
    """
    return _load_csv(
        "airfoil", "https://archive.ics.uci.edu/static/public/291/data.csv",
        ("frequency", "attack-angle", "chord-length", "free-stream-velocity",
         "suction-side-displacement-thickness"),
        "scaled-sound-pressure", (1503, 5), data_dir, download,
    )


def load_california(data_dir=None, *, download=True):
    """California Housing: 20640 rows, eight sklearn inputs and MedHouseVal.

    Feature order: MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup,
    Latitude, Longitude. The target uses sklearn's units of $100,000. Missing
    data is obtained with sklearn's official California Housing fetcher.
    """
    path = _raw_path("california", data_dir)
    if path.is_file():
        frame = pd.read_csv(path, float_precision="round_trip")
        return _arrays(
            frame, _CALIFORNIA_FEATURES, "MedHouseVal", (20640, 8), "california"
        )
    if not download:
        raise _missing_file(path)
    try:
        with TemporaryDirectory() as upstream:
            X, y = fetch_california_housing(data_home=upstream, return_X_y=True)
    except OSError as error:
        raise RuntimeError(
            f"Could not download California Housing. Place its source CSV at "
            f"{path} or retry the download."
        ) from error
    frame = pd.DataFrame(X, columns=_CALIFORNIA_FEATURES)
    frame["MedHouseVal"] = y
    X, y = _arrays(
        frame, _CALIFORNIA_FEATURES, "MedHouseVal", (20640, 8), "california"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return X, y


def load_concrete(data_dir=None, *, download=True):
    """UCI 165: 1030 mixtures, eight inputs, compressive strength in MPa.

    Feature order: Cement, Blast Furnace Slag, Fly Ash, Water,
    Superplasticizer, Coarse Aggregate, Fine Aggregate, Age.
    """
    return _load_csv(
        "concrete", "https://archive.ics.uci.edu/static/public/165/data.csv",
        ("Cement", "Blast Furnace Slag", "Fly Ash", "Water", "Superplasticizer",
         "Coarse Aggregate", "Fine Aggregate", "Age"),
        "Concrete compressive strength", (1030, 8), data_dir, download,
    )


def load_diabetes():
    """Sklearn's 442 patients, ten original unscaled inputs and disease target.

    Feature order: age, sex, bmi, bp, s1, s2, s3, s4, s5, s6.
    """
    return _sklearn_diabetes(return_X_y=True, scaled=False)


def load_wine(data_dir=None, *, download=True):
    """UCI 186 red Wine Quality: 1599 samples, eleven inputs, quality score.

    Feature order: fixed acidity, volatile acidity, citric acid, residual sugar,
    chlorides, free sulfur dioxide, total sulfur dioxide, density, pH,
    sulphates, alcohol. Only the original red-wine table is loaded.
    """
    return _load_csv(
        "wine",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
        ("fixed acidity", "volatile acidity", "citric acid", "residual sugar",
         "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
         "pH", "sulphates", "alcohol"),
        "quality", (1599, 11), data_dir, download, sep=";",
    )


def load_powerplant(data_dir=None, *, download=True):
    """UCI 294: one 9568-row table, inputs AT, V, AP, RH and PE target in MW.

    The repeated permutations from the five-sheet Excel workbook are not
    concatenated. Source observations, including duplicate rows, are retained.
    """
    return _load_csv(
        "powerplant", "https://archive.ics.uci.edu/static/public/294/data.csv",
        ("AT", "V", "AP", "RH"), "PE", (9568, 4), data_dir, download,
    )


def load_credit_default(data_dir=None, *, download=True):
    """UCI 350: 30000 clients, 23 inputs and next-month default labels (0/1).

    Excludes ID. Feature order: LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE,
    PAY_0, PAY_2 through PAY_6, BILL_AMT1 through BILL_AMT6, PAY_AMT1 through
    PAY_AMT6. Original category codes are retained. The official CSV names
    these inputs X1 through X23 and the target Y; named original CSV columns
    are also accepted.
    """
    aliases = {f"X{i}": name for i, name in enumerate(_CREDIT_FEATURES, 1)}
    aliases.update({"Y": "default payment next month",
                    "default.payment.next.month": "default payment next month"})
    return _load_csv(
        "credit_default", "https://archive.ics.uci.edu/static/public/350/data.csv",
        _CREDIT_FEATURES, "default payment next month", (30000, 23),
        data_dir, download, aliases=aliases,
    )
