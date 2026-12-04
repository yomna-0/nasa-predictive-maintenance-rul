"""Model builders: baselines (Member 2) and the three recurrent models.

The recurrent builders are shared by every member (Models A, B and C), so the
only difference between two models is their configuration, never their code.
TensorFlow is imported inside the builder so that the baseline models still
work on a machine without TensorFlow installed.
"""

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error


def flatten_windows(X):
    """Flatten (samples, window, features) into (samples, window * features)."""
    return X.reshape(X.shape[0], -1)


def build_trivial_model():
    """Always predicts the mean training RUL."""
    return DummyRegressor(strategy="mean")


def build_ridge(alpha):
    """Ridge regression with the given L2 strength."""
    return Ridge(alpha=alpha)


def select_ridge_alpha(alphas, X_train, y_train, X_val, y_val):
    """Pick the alpha with the lowest validation RMSE (test is never used).

    Returns (best_alpha, [(alpha, validation_rmse), ...]).
    """
    results = []
    for a in alphas:
        m = Ridge(alpha=a)
        m.fit(X_train, y_train)
        rmse = float(np.sqrt(mean_squared_error(y_val, m.predict(X_val))))
        results.append((a, rmse))
    best_alpha = min(results, key=lambda t: t[1])[0]
    return best_alpha, results


def build_random_forest(seed, n_estimators=100, max_features="sqrt",
                        min_samples_leaf=3):
    """Random forest regressor with the project settings."""
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_leaf=min_samples_leaf,
        n_jobs=-1,
        random_state=seed,
    )


# ---------------------------------------------------------------------------
# Recurrent models (Models A, B and C)
# ---------------------------------------------------------------------------

# Registered for milestone 3: Member 3's SimpleRNN (Model A).
# Member 4's LSTM/GRU (Models B and C) are NOT on this branch: when their
# notebook lands, add "lstm" / "gru" here and one entry under "models" in
# configs/default.json - the builder below already supports the three cells.
ARCHITECTURES = ("simplernn", "lstm", "gru")


def _recurrent_layer(arch, units, return_sequences, name):
    from tensorflow.keras import layers

    classes = {"simplernn": layers.SimpleRNN, "lstm": layers.LSTM, "gru": layers.GRU}
    if arch not in classes:
        raise ValueError(f"Unknown architecture {arch!r}. Choose from {ARCHITECTURES}.")
    return classes[arch](units, return_sequences=return_sequences, name=name)


def build_sequence_model(arch, n_features, model_cfg, train_cfg, window_size):
    """Build a recurrent regressor from the config.

    Input (window_size, n_features) -> one or more recurrent layers (Dropout
    after each) -> Dense(relu) -> Dense(1, linear). Compiled with the loss and
    the optimizer from `train_cfg` (gradient-norm clipping included).
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    units = list(model_cfg["units"])
    dropout = float(model_cfg["dropout"])

    inputs = keras.Input(shape=(window_size, n_features), name="input")
    x = inputs
    for i, u in enumerate(units, start=1):
        last = i == len(units)
        x = _recurrent_layer(arch, u, return_sequences=not last, name=f"{arch}_{i}")(x)
        x = layers.Dropout(dropout, name=f"dropout_{i}")(x)
    x = layers.Dense(int(model_cfg["dense_units"]), activation="relu", name="dense_1")(x)
    outputs = layers.Dense(1, activation="linear", name="output")(x)

    model = keras.Model(inputs, outputs, name=f"model_{arch}")
    model.compile(
        optimizer=make_optimizer(train_cfg),
        loss=train_cfg.get("loss", "mse"),
        metrics=[keras.metrics.RootMeanSquaredError(name="rmse"), "mae"],
    )
    return model


def make_optimizer(train_cfg):
    """Optimizer from the config: "adam", "sgd" or "momentum" (SGD + momentum).

    `clipnorm` clips the gradient norm, which keeps a recurrent model from
    blowing up on a bad batch.
    """
    from tensorflow import keras

    name = train_cfg.get("optimizer", "adam").lower()
    lr = float(train_cfg.get("learning_rate", 1e-3))
    clipnorm = train_cfg.get("clipnorm")
    if name == "adam":
        return keras.optimizers.Adam(learning_rate=lr, clipnorm=clipnorm)
    if name == "sgd":
        return keras.optimizers.SGD(learning_rate=lr, clipnorm=clipnorm)
    if name == "momentum":
        return keras.optimizers.SGD(learning_rate=lr,
                                    momentum=float(train_cfg.get("momentum", 0.9)),
                                    clipnorm=clipnorm)
    raise ValueError(f"Unknown optimizer {name!r}. Use adam, sgd or momentum.")


def hand_layer_params(layer, n_in):
    """Hand-computed parameter count of one layer, and the next layer's input size.

    Formulas (f = input features of the layer, u = units), from the project spec:
        SimpleRNN = u x (f + u + 1)
        LSTM      = 4 x u x (f + u + 1)          four gates
        GRU       = 3 x u x (f + u + 2)          three gates, two bias vectors
        Dense     = f x u + u
        Dropout   = 0
    """
    from tensorflow.keras import layers

    if isinstance(layer, layers.SimpleRNN):
        u = layer.units
        return u * (n_in + u + 1), f"{u} x ({n_in} + {u} + 1)", u
    if isinstance(layer, layers.LSTM):
        u = layer.units
        return 4 * u * (n_in + u + 1), f"4 x {u} x ({n_in} + {u} + 1)", u
    if isinstance(layer, layers.GRU):
        u = layer.units
        return 3 * u * (n_in + u + 2), f"3 x {u} x ({n_in} + {u} + 2)", u
    if isinstance(layer, layers.Dense):
        u = layer.units
        return n_in * u + u, f"{n_in} x {u} + {u}", u
    return 0, "no weights", n_in


def hand_param_table(model):
    """Per-layer output shape, hand count and Keras count, with an assert.

    The assert fails if any layer's hand count disagrees with
    `model.summary()`, so a wrong formula cannot slip into the report.
    """
    import pandas as pd

    rows, n_in = [], model.input_shape[-1]
    for layer in model.layers:
        hand, formula, n_out = hand_layer_params(layer, n_in)
        rows.append({
            "Layer": layer.name,
            "Output shape": str(tuple(layer.output.shape)),
            "Formula": formula,
            "Hand count": int(hand),
            "Keras count": int(layer.count_params()),
            "Match": int(hand) == int(layer.count_params()),
        })
        n_in = n_out
    df = pd.DataFrame(rows)
    total = {"Layer": "TOTAL", "Output shape": "", "Formula": "",
             "Hand count": int(df["Hand count"].sum()),
             "Keras count": int(model.count_params()),
             "Match": int(df["Hand count"].sum()) == int(model.count_params())}
    df = pd.concat([df, pd.DataFrame([total])], ignore_index=True)
    assert df["Match"].all(), "Hand count does not match model.summary()!"
    return df
