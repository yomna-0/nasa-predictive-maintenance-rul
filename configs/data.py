"""Data loading and leak-free preparation for the NASA C-MAPSS FD001 RUL task.

Every fitting decision (the train/validation split, constant-feature removal and
the scaler) is made on the training engines only, then applied to validation and
test. Nothing about the validation or test data influences the transformation,
so there is no data leakage.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

COLUMNS = (
    ["id", "cycle", "setting1", "setting2", "setting3"]
    + [f"s{i}" for i in range(1, 22)]
)


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(REPO_ROOT, "configs", "default.json")


def load_config(path=None):
    """Load the project configuration (seeds, window size, model settings).

    Defaults to configs/default.json in the repository, resolved from this
    file's location, so it works from any working directory.
    """
    with open(path or DEFAULT_CONFIG_PATH) as f:
        return json.load(f)


def default_data_dir():
    """The repository's data/ folder, resolved from this file's location."""
    return os.path.join(REPO_ROOT, "data")


def load_raw_data(data_dir):
    """Read PM_train.csv, PM_test.csv and PM_truth.csv from data_dir."""
    train_df = pd.read_csv(os.path.join(data_dir, "PM_train.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "PM_test.csv"))
    truth_df = pd.read_csv(os.path.join(data_dir, "PM_truth.csv"))
    return train_df, test_df, truth_df


def add_rul(train_df, cap=None):
    """Add the RUL target: last cycle of the engine minus the current cycle.

    Parameters
    ----------
    cap : int or None
        If given, the target is clipped at `cap` (``RUL = min(RUL, cap)``).
        The project uses ``cap = config["rul_cap"] = 125``: after the first
        ~125 cycles the sensors of a healthy engine carry almost no signal
        about the exact remaining life (the EDA shows this), so an uncapped
        target asks the model to predict a number the input does not contain
        and inflates the loss on the healthy part of every trajectory.
        The SAME capped target must be used by the baselines and by every
        neural model, otherwise their numbers are not comparable.
    """
    train_df = train_df.copy()
    train_df["RUL"] = (
        train_df.groupby("id")["cycle"].transform("max") - train_df["cycle"]
    )
    if cap is not None:
        train_df["RUL"] = train_df["RUL"].clip(upper=int(cap))
    return train_df


def split_by_engine(train_df, val_size=0.2, seed=42):
    """Split row indices into train/validation by engine (no engine overlap)."""
    X = train_df.drop(columns=["RUL", "id"])
    y = train_df["RUL"]
    groups = train_df["id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(splitter.split(X, y, groups=groups))
    return train_idx, val_idx


def find_constant_features(X_train):
    """Columns with a single value on the training engines (removed everywhere)."""
    return [col for col in X_train.columns if X_train[col].nunique() <= 1]


def fit_scaler(X_train):
    """Fit a StandardScaler on the training rows only."""
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


def create_sequences(df, feature_cols, window_size):
    """Sliding windows over each engine; target = RUL at the window's last cycle."""
    sequences = []
    targets = []

    for engine_id, engine_data in df.groupby("id"):
        engine_data = engine_data.sort_values("cycle")
        features = engine_data[feature_cols].values
        rul = engine_data["RUL"].values

        for i in range(len(features) - window_size + 1):
            sequences.append(features[i:i + window_size])
            targets.append(rul[i + window_size - 1])

    return np.array(sequences), np.array(targets)


def create_test_sequences(df, feature_cols, window_size):
    """One window per test engine: its last `window_size` cycles."""
    sequences = []

    for engine_id, engine_data in df.groupby("id"):
        engine_data = engine_data.sort_values("cycle")
        features = engine_data[feature_cols].values

        if len(features) < window_size:
            raise ValueError(f"Engine {engine_id} has insufficient cycles.")

        sequences.append(features[-window_size:])

    return np.array(sequences)


def create_validation_cutoffs(df, feature_cols, window_size, n_cutoffs=5,
                             random_state=42):
    """Several simulated pre-failure cutoffs per validation engine.

    Each cutoff is one window that ends before the engine's failure, with the
    target being the remaining life at that cutoff. This mirrors the censored
    test setup (one window per engine, positive remaining life) without
    depending on a single random draw per engine.

    The cutoffs are spread evenly between the first full window and the last
    row before failure, so every validation engine is represented from early
    life to just-before-failure. `random_state` is kept for backwards
    compatibility; the cutoffs are deterministic.

    Returns (X, y, engine_ids).
    """
    sequences, targets, engine_ids = [], [], []

    for engine_id, engine_data in df.groupby("id"):
        engine_data = engine_data.sort_values("cycle")
        features = engine_data[feature_cols].values
        rul = engine_data["RUL"].values

        if len(features) < window_size:
            raise ValueError(
                f"Validation engine {engine_id} has fewer than {window_size} cycles."
            )

        first, last = window_size - 1, len(features) - 1   # last row is RUL = 0
        if last <= first:
            ends = [first]
        else:
            ends = sorted({int(round(e)) for e in
                           np.linspace(first, last, num=n_cutoffs)})

        for end_idx in ends:
            sequences.append(features[end_idx - window_size + 1:end_idx + 1])
            targets.append(rul[end_idx])
            engine_ids.append(engine_id)

    return np.asarray(sequences), np.asarray(targets), np.asarray(engine_ids)


def create_validation_sequences(df, feature_cols, window_size, random_state=42):
    """Deprecated: one random cutoff per validation engine (20 samples).

    Kept so the earlier notebooks still run. Use `create_validation_cutoffs`
    instead: 20 samples are too few to select a model on.
    """
    rng = np.random.default_rng(random_state)
    sequences, targets = [], []

    for engine_id, engine_data in df.groupby("id"):
        engine_data = engine_data.sort_values("cycle")
        features = engine_data[feature_cols].values
        rul = engine_data["RUL"].values

        if len(features) < window_size:
            raise ValueError(
                f"Validation engine {engine_id} has fewer than {window_size} cycles."
            )

        end_idx = int(rng.integers(window_size - 1, len(features) - 1))
        sequences.append(features[end_idx - window_size + 1:end_idx + 1])
        targets.append(rul[end_idx])

    return np.asarray(sequences), np.asarray(targets)


def prepare_dataset(cfg=None, data_dir=None, verbose=True):
    """Build every array the models need, from the raw CSVs, in one call.

    This is the single source of truth for the data: the capped target, the
    engine-level split, the constant features, the scaler and the windows are
    all produced here, so the baselines and the neural models are guaranteed
    to train and be scored on exactly the same data.

    Returns a dict with:
        X_train_seq, y_train_seq     training windows (capped target)
        X_val_seq, y_val_seq         ALL sliding windows of the 20 validation engines
        X_val_cut_seq, y_val_cut     validation cutoffs (5 per engine, test-like)
        X_test_seq, y_test           one window per test engine + true RUL
        feature_cols, window_size, rul_cap, train_engine_ids, val_engine_ids
    """
    cfg = cfg or load_config()
    data_dir = data_dir or default_data_dir()
    window_size = int(cfg["window_size"])
    cap = cfg.get("rul_cap")

    train_df, test_df, truth_df = load_raw_data(data_dir)
    train_df = add_rul(train_df, cap=cap)

    train_idx, val_idx = split_by_engine(
        train_df, val_size=cfg["val_size"], seed=cfg["seed"]
    )

    feature_cols = [c for c in train_df.columns if c not in ("id", "RUL")]
    feature_cols = [c for c in feature_cols
                    if c not in find_constant_features(train_df.iloc[train_idx][feature_cols])]

    train_part = train_df.iloc[train_idx].copy()
    val_part = train_df.iloc[val_idx].copy()

    scaler = fit_scaler(train_part[feature_cols])
    train_part[feature_cols] = scaler.transform(train_part[feature_cols])
    val_part[feature_cols] = scaler.transform(val_part[feature_cols])

    test_part = test_df.drop(columns=["id"]).copy()
    test_part = test_part[feature_cols]
    test_part[feature_cols] = scaler.transform(test_part[feature_cols])
    test_part["id"] = test_df["id"].values

    X_train_seq, y_train_seq = create_sequences(train_part, feature_cols, window_size)
    X_val_seq, y_val_seq = create_sequences(val_part, feature_cols, window_size)
    X_val_cut_seq, y_val_cut, _ = create_validation_cutoffs(
        val_part, feature_cols, window_size,
        n_cutoffs=cfg.get("val_cutoffs_per_engine", 5), random_state=cfg["seed"],
    )
    X_test_seq = create_test_sequences(test_part, feature_cols, window_size)
    y_test = build_test_targets(test_part, truth_df)

    out = dict(
        X_train_seq=X_train_seq, y_train_seq=y_train_seq,
        X_val_seq=X_val_seq, y_val_seq=y_val_seq,
        X_val_cut_seq=X_val_cut_seq, y_val_cut=y_val_cut,
        X_test_seq=X_test_seq, y_test=y_test,
        feature_cols=np.array(feature_cols), window_size=window_size,
        rul_cap=(-1 if cap is None else int(cap)),
        train_engine_ids=np.sort(train_part["id"].unique()),
        val_engine_ids=np.sort(val_part["id"].unique()),
    )

    if verbose:
        print(f"RUL cap: {cap} | features: {len(feature_cols)} | window: {window_size}")
        print(f"train windows {X_train_seq.shape} | val windows {X_val_seq.shape} "
              f"| val cutoffs {X_val_cut_seq.shape} | test {X_test_seq.shape}")
        print(f"train RUL range {y_train_seq.min():.0f}-{y_train_seq.max():.0f} "
              f"| val RUL range {y_val_seq.min():.0f}-{y_val_seq.max():.0f}")
    return out


def build_test_targets(test_part, truth_df):
    """True RUL of each test engine, in the same order as create_test_sequences."""
    truth_lookup = dict(zip(truth_df["id"], truth_df["cycle"]))
    engine_ids = sorted(test_part["id"].unique())
    return np.array([truth_lookup[i] for i in engine_ids], dtype=float)


def save_dataset(path, arrays):
    """Save a dict returned by prepare_dataset (path comes from paths.py)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_dataset(path):
    """Load prepared arrays and restore the Python types."""
    d = np.load(path, allow_pickle=True)
    out = {k: d[k] for k in d.files}
    out["feature_cols"] = [str(c) for c in out["feature_cols"]]
    out["window_size"] = int(out["window_size"])
    out["rul_cap"] = int(out["rul_cap"])
    return out


def save_prepared_data(path, **arrays):
    """Save the prepared arrays so every model starts from exactly the same data."""
    np.savez_compressed(path, **arrays)


def save_scaler(scaler, path):
    """Persist the fitted scaler (needed later by src/predict.py)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(scaler, path)
