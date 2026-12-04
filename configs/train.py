"""Training utilities: Keras fit with Early Stopping, a manual GradientTape
training loop, run artefacts and the shared experiment log.

Nothing here is notebook-specific: the notebooks import these functions, and
`python -m src.train --model simplernn` runs the same code from the terminal.
"""

import datetime
import json
import os
import time

import numpy as np
import pandas as pd

from .data import REPO_ROOT, load_config

RUNS_DIR = os.path.join(REPO_ROOT, "experiments", "runs")
LOG_PATH = os.path.join(REPO_ROOT, "experiments", "experiment_log.csv")
MODELS_DIR = os.path.join(REPO_ROOT, "models")

LOG_COLUMNS = [
    "run_id", "date", "author", "model", "hyperparameters", "seed",
    "train_time_s", "parameters", "epochs_run", "train_rmse",
    "val_rmse", "val_mae", "val_r2", "val_nasa",
    "val_cut_rmse", "val_cut_mae", "val_cut_r2", "val_cut_nasa",
    "test_rmse", "test_mae", "test_r2", "test_nasa",
]


# ---------------------------------------------------------------------------
# Keras fit
# ---------------------------------------------------------------------------

def train_model(model, X_train, y_train, X_val, y_val, train_cfg, seed=42,
                verbose=2):
    """Fit with Early Stopping on validation loss. Returns (history_df, seconds).

    The validation set used for Early Stopping is ALL sliding windows of the
    held-out validation engines (thousands of windows), not the 20 simulated
    cutoffs, so the stopping signal is stable. The cutoff set is only used to
    report model-selection metrics that are comparable with the test setup.
    """
    from tensorflow import keras

    keras.utils.set_random_seed(seed)
    callbacks = [keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=int(train_cfg.get("patience", 10)),
        restore_best_weights=True, verbose=1)]

    start = time.time()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=int(train_cfg.get("max_epochs", 100)),
        batch_size=int(train_cfg.get("batch_size", 256)),
        callbacks=callbacks, shuffle=True, verbose=verbose,
    )
    return pd.DataFrame(history.history), time.time() - start


def fit_with_gradient_tape(model, X_train, y_train, X_val, y_val, epochs=3,
                           batch_size=256, learning_rate=1e-3, patience=3,
                           clipnorm=1.0, seed=42, verbose=2):
    """Manual training loop with `tf.GradientTape` (no `model.fit`).

    Required by the project spec: it shows what `model.fit` does for us -
    forward pass, loss, gradients, clipping and one optimizer update per batch.
    Early stopping on the validation loss is implemented by hand as well, and
    the best weights are restored at the end.

    Returns (history_df, seconds) with the same columns as `train_model`, so the
    two training paths can be compared directly.
    """
    import tensorflow as tf
    from tensorflow import keras

    keras.utils.set_random_seed(seed)
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=clipnorm)
    loss_fn = keras.losses.MeanSquaredError()

    X_train = tf.convert_to_tensor(X_train, dtype=tf.float32)
    y_train = tf.convert_to_tensor(np.asarray(y_train, dtype="float32").reshape(-1, 1))
    X_val = tf.convert_to_tensor(X_val, dtype=tf.float32)
    y_val = tf.convert_to_tensor(np.asarray(y_val, dtype="float32").reshape(-1, 1))

    n = int(X_train.shape[0])

    @tf.function
    def train_step(xb, yb):
        with tf.GradientTape() as tape:
            pred = model(xb, training=True)
            loss = loss_fn(yb, pred)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    @tf.function
    def val_step(xb, yb):
        return loss_fn(yb, model(xb, training=False))

    history = {"loss": [], "val_loss": []}
    best, best_weights, wait = np.inf, None, 0
    start = time.time()

    for epoch in range(1, int(epochs) + 1):
        order = np.random.default_rng(seed + epoch).permutation(n)
        batch_losses = []
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size]
            batch_losses.append(float(train_step(tf.gather(X_train, idx),
                                                 tf.gather(y_train, idx))))
        val_losses = [float(val_step(X_val[i:i + batch_size], y_val[i:i + batch_size]))
                      for i in range(0, int(X_val.shape[0]), batch_size)]

        history["loss"].append(float(np.mean(batch_losses)))
        history["val_loss"].append(float(np.mean(val_losses)))
        if verbose:
            print(f"epoch {epoch}/{epochs} - loss: {history['loss'][-1]:.4f} "
                  f"- val_loss: {history['val_loss'][-1]:.4f}")

        if history["val_loss"][-1] < best - 1e-6:
            best = history["val_loss"][-1]
            best_weights = [w.numpy() for w in model.trainable_variables]
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                if verbose:
                    print(f"early stopping at epoch {epoch}")
                break

    if best_weights is not None:
        for w, b in zip(model.trainable_variables, best_weights):
            w.assign(b)
    return pd.DataFrame(history), time.time() - start


# ---------------------------------------------------------------------------
# Run artefacts and the shared experiment log
# ---------------------------------------------------------------------------

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2)))


def save_run(name, history_df, extra=None):
    """Save a run's history (and optional extra dict) under experiments/runs/."""
    os.makedirs(RUNS_DIR, exist_ok=True)
    history_df.to_csv(os.path.join(RUNS_DIR, f"history_{name}.csv"), index=False)
    if extra is not None:
        with open(os.path.join(RUNS_DIR, f"run_{name}.json"), "w") as f:
            json.dump(extra, f, indent=2, default=float)
    return os.path.join(RUNS_DIR, f"history_{name}.csv")


def load_run(name):
    """Load a saved run: (history_df, extra dict or {}). None if not found."""
    hist_path = os.path.join(RUNS_DIR, f"history_{name}.csv")
    meta_path = os.path.join(RUNS_DIR, f"run_{name}.json")
    if not os.path.exists(hist_path):
        return None, {}
    extra = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            extra = json.load(f)
    return pd.read_csv(hist_path), extra


def append_experiment_log(rows, path=None):
    """Append (or replace by run_id) rows in experiments/experiment_log.csv.

    Every member writes to the same file with the same columns, so the whole
    project's runs can be compared in one table.
    """
    path = path or LOG_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = pd.DataFrame(rows if isinstance(rows, list) else [rows])
    new = new.reindex(columns=LOG_COLUMNS)
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old[~old["run_id"].isin(new["run_id"])]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values("run_id").reset_index(drop=True)
    new.to_csv(path, index=False)
    return new


def metric_row(name, split, metrics, train_time, parameters, epochs,
               seed=42, author="", hyperparameters=None, run_id=None):
    """One experiment-log row from an evaluate() dict."""
    return {
        "run_id": run_id or f"{name}-s{seed}",
        "date": datetime.date.today().isoformat(),
        "author": author,
        "model": name,
        "hyperparameters": json.dumps(hyperparameters or {}, default=float),
        "seed": seed,
        "train_time_s": round(float(train_time), 1),
        "parameters": int(parameters),
        "epochs_run": int(epochs),
        "train_rmse": metrics.get("train_rmse"),
        "val_rmse": metrics.get("val_rmse"), "val_mae": metrics.get("val_mae"),
        "val_r2": metrics.get("val_r2"), "val_nasa": metrics.get("val_nasa"),
        "val_cut_rmse": metrics.get("val_cut_rmse"),
        "val_cut_mae": metrics.get("val_cut_mae"),
        "val_cut_r2": metrics.get("val_cut_r2"),
        "val_cut_nasa": metrics.get("val_cut_nasa"),
        "test_rmse": metrics.get("test_rmse"), "test_mae": metrics.get("test_mae"),
        "test_r2": metrics.get("test_r2"), "test_nasa": metrics.get("test_nasa"),
    }


# ---------------------------------------------------------------------------
# Command line: python -m src.train --model simplernn
# ---------------------------------------------------------------------------

def run_experiment(arch, cfg=None, seed=None, max_epochs=None, verbose=2):
    """Build, train, evaluate and log one recurrent model. Returns a summary dict."""
    import sys
    from .data import load_dataset, save_dataset, prepare_dataset
    from .models import build_sequence_model, hand_param_table
    from .evaluate import evaluate_model, predict_rul

    cfg = cfg or load_config()
    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    seed = int(seed if seed is not None else cfg["seed"])
    train_cfg = dict(cfg["train"])
    if max_epochs is not None:
        train_cfg["max_epochs"] = int(max_epochs)

    data_path = os.path.join(REPO_ROOT, "artifacts", "prepared_data.npz")
    if not os.path.exists(data_path):
        data = prepare_dataset(cfg)
        save_dataset(data_path, data)
    data = load_dataset(data_path)

    rul_scale = float(data["y_train_seq"].max())
    model = build_sequence_model(arch, len(data["feature_cols"]),
                                 cfg["models"][arch], train_cfg,
                                 data["window_size"])
    params = hand_param_table(model)
    history, seconds = train_model(
        model, data["X_train_seq"], data["y_train_seq"] / rul_scale,
        data["X_val_seq"], data["y_val_seq"] / rul_scale, train_cfg, seed=seed,
        verbose=verbose)

    metrics = evaluate_model(
        model, rul_scale, data, name=arch, author="Instinct (branch)",
        train_rmse=rmse(data["y_train_seq"], predict_rul(model, data["X_train_seq"], rul_scale)))
    row = metric_row(arch, "all", metrics, seconds, model.count_params(),
                     len(history), seed=seed, author="Instinct (branch)",
                     hyperparameters={**cfg["models"][arch], **train_cfg},
                     run_id=f"{arch}-s{seed}")
    append_experiment_log(row)

    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(os.path.join(MODELS_DIR, f"model_{arch}.keras"))
    params.to_csv(os.path.join(RUNS_DIR, f"param_counts_{arch}.csv"), index=False)
    save_run(f"{arch}_s{seed}", history, {
        "arch": arch, "seed": seed, "rul_scale": rul_scale,
        "parameters": int(model.count_params()),
        "train_time_s": round(seconds, 1), "epochs_run": len(history),
        "train_cfg": train_cfg, "model_cfg": cfg["models"][arch],
        "metrics": metrics,
    })
    return {"arch": arch, "metrics": metrics, "seconds": seconds,
            "parameters": int(model.count_params()), "epochs": len(history),
            "history_path": os.path.join(RUNS_DIR, f"history_{arch}_s{seed}.csv")}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Train a recurrent RUL model.")
    parser.add_argument("--model", default="simplernn",
                        choices=["simplernn", "lstm", "gru", "all"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_config()
    archs = ["simplernn", "lstm", "gru"] if args.model == "all" else [args.model]
    for arch in archs:
        out = run_experiment(arch, cfg, seed=args.seed, max_epochs=args.max_epochs)
        print(f"\n{arch}: params={out['parameters']} epochs={out['epochs']} "
              f"time={out['seconds']:.0f}s")
        print({k: round(v, 3) if isinstance(v, float) else v
               for k, v in out["metrics"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
