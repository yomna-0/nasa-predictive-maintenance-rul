"""Evaluation: metrics (RMSE, MAE, R2, NASA asymmetric score), plots, and the
error analysis helpers used by the report.

Every reported number is in cycles, on the same capped RUL target as the
training data.
"""

import os

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

METRIC_KEYS = ("RMSE", "MAE", "R2", "NASA Score")


def nasa_score(y_true, y_pred):
    """NASA asymmetric scoring function: late predictions (d > 0) cost more."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def metrics(y_true, y_pred):
    """RMSE, MAE, R2 and NASA score as a dict."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "NASA Score": nasa_score(y_true, y_pred),
    }


def evaluate(model, X, y_true, name="", split=""):
    """Predict with a sklearn-style `model` and return (metrics dict, predictions)."""
    y_pred = model.predict(X)
    return {"Model": name, "Split": split, **metrics(y_true, y_pred)}, y_pred


def predict_rul(model, X, rul_scale):
    """Predict RUL in cycles: the model is trained on RUL / rul_scale."""
    return model.predict(X, verbose=0).ravel() * rul_scale


def evaluate_model(model, rul_scale, data, name="", author="", train_rmse=None):
    """All metrics for one trained model, in the flat form the log uses.

    Three evaluation sets, all with the same capped target:
      val_*      all sliding windows of the 20 validation engines (the set
                 Early Stopping watches and the stable selection signal)
      val_cut_*  5 simulated pre-failure cutoffs per validation engine, the
                 test-like set
      test_*     the 100 test engines, reported once
    """
    out = {}
    if train_rmse is not None:
        out["train_rmse"] = float(train_rmse)

    pred_val = predict_rul(model, data["X_val_seq"], rul_scale)
    pred_cut = predict_rul(model, data["X_val_cut_seq"], rul_scale)
    pred_test = predict_rul(model, data["X_test_seq"], rul_scale)

    for prefix, y_true, y_pred in (
        ("val", data["y_val_seq"], pred_val),
        ("val_cut", data["y_val_cut"], pred_cut),
        ("test", data["y_test"], pred_test),
    ):
        m = metrics(y_true, y_pred)
        for key in METRIC_KEYS:
            out[f"{prefix}_{'nasa' if key == 'NASA Score' else key.lower()}"] = m[key]
    out["model"] = name
    out["author"] = author
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plt():
    """Import pyplot without forcing a backend, so notebooks render inline.

    Headless scripts fall back to Agg by themselves; forcing it here would
    silently stop figures from appearing in a notebook.
    """
    import matplotlib.pyplot as plt
    return plt


def plot_learning_curves(history, rul_scale, title, ax=None, path=None):
    """Train/validation RMSE per epoch, with the best epoch marked.

    Returns (axis, best_epoch_index).
    """
    plt = _plt()
    tr = np.sqrt(np.asarray(history["loss"])) * rul_scale
    va = np.sqrt(np.asarray(history["val_loss"])) * rul_scale
    best = int(np.argmin(va))

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(tr, label="Train")
    ax.plot(va, label="Validation")
    ax.axvline(best, color="gray", linestyle="--", label=f"Best epoch ({best + 1})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("RMSE (cycles)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        ax.figure.savefig(path, dpi=110, bbox_inches="tight")
    return ax, best


def plot_pred_vs_actual(y_true, y_pred, title, ax=None, path=None):
    """Scatter of predicted against actual RUL, with the perfect-prediction line."""
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(y_true, y_pred, alpha=0.7, s=18)
    lims = [0, max(np.max(y_true), np.max(y_pred)) + 5]
    ax.plot(lims, lims, "r--", label="Perfect prediction")
    ax.set_xlabel("Actual RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        ax.figure.savefig(path, dpi=110, bbox_inches="tight")
    return ax


def worst_engines(y_true, y_pred, engine_ids, n=20):
    """The n engines with the largest absolute error, worst first."""
    import pandas as pd

    df = pd.DataFrame({"engine_id": engine_ids, "actual_rul": np.asarray(y_true),
                       "predicted_rul": np.asarray(y_pred)})
    df["error"] = df["predicted_rul"] - df["actual_rul"]
    df["abs_error"] = df["error"].abs()
    return df.sort_values("abs_error", ascending=False).head(n).reset_index(drop=True)
