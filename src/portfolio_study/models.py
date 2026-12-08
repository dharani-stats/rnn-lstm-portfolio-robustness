"""Recurrent models (same architecture as the coursework: 64 hidden units, Dense(m))."""
from __future__ import annotations

import numpy as np


def build_model(kind: str, lookback: int, n_features: int, n_assets: int, hidden: int = 64,
                learning_rate: float = 1e-3):
    from tensorflow import keras

    inp = keras.Input(shape=(lookback, n_features))
    if kind == "rnn":
        h = keras.layers.SimpleRNN(hidden, activation="tanh")(inp)
    elif kind == "lstm":
        h = keras.layers.LSTM(hidden)(inp)
    else:
        raise ValueError(kind)
    out = keras.layers.Dense(n_assets)(h)
    model = keras.Model(inp, out, name=kind)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="mse")
    return model


def fit_model(kind: str, train, val, seed: int, epochs: int = 50, batch_size: int = 64, patience: int = 10):
    """Train with early stopping on validation loss; restore the best epoch."""
    import tensorflow as tf
    from tensorflow import keras

    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    model = build_model(kind, train.X.shape[1], train.X.shape[2], train.y.shape[1])
    hist = model.fit(train.X, train.y, validation_data=(val.X, val.y), epochs=epochs,
                     batch_size=batch_size, shuffle=False, verbose=0,
                     callbacks=[keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True)])
    return model, hist.history


def predict(model, X: np.ndarray) -> np.ndarray:
    return model.predict(X, verbose=0, batch_size=512)
