"""
training/models/deep_mlp.py
────────────────────────────
Model 4: Deep MLP (TensorFlow / Keras)
  - build_mlp_binary()   → kiến trúc binary classification
  - build_mlp_multi()    → kiến trúc multi-class classification
  - train_deep_mlp()     → train, evaluate, lưu .h5
"""

import numpy as np

from ..config    import log, warn, section, TF_AVAILABLE, MODELS_DIR
from ..evaluator import evaluate, plot_confusion, plot_training_history

if TF_AVAILABLE:
    from tensorflow import keras
    from keras import layers, callbacks


def build_mlp_binary(input_dim: int):
    """Mạng MLP cho binary classification."""
    inp = keras.Input(shape=(input_dim,), name="input")
    x   = layers.Dense(256, activation="relu")(inp)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.3)(x)
    x   = layers.Dense(128, activation="relu")(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.25)(x)
    x   = layers.Dense(64, activation="relu")(x)
    x   = layers.Dropout(0.2)(x)
    out = layers.Dense(1, activation="sigmoid", name="output")(x)
    model = keras.Model(inp, out)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_mlp_multi(input_dim: int, n_classes: int):
    """Mạng MLP cho multi-class classification."""
    inp = keras.Input(shape=(input_dim,), name="input")
    x   = layers.Dense(512, activation="relu")(inp)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.3)(x)
    x   = layers.Dense(256, activation="relu")(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.25)(x)
    x   = layers.Dense(128, activation="relu")(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.2)(x)
    x   = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(n_classes, activation="softmax", name="output")(x)
    model = keras.Model(inp, out)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def _get_callbacks(model_name, suffix=""):
    return [
        callbacks.EarlyStopping(
            monitor="val_loss", patience=8,
            restore_best_weights=True, verbose=0
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=4, min_lr=1e-6, verbose=0
        ),
        callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / f"{model_name}{suffix}.h5"),
            save_best_only=True, monitor="val_loss", verbose=0
        )
    ]


def train_deep_mlp(X_train, X_test, y_bin_train, y_bin_test,
                   y_mul_train, y_mul_test, feat_names, class_names,
                   top_features=None, suffix=""):
    """
    Train Deep MLP (binary + multi-class).
    Bỏ qua nếu TensorFlow không được cài.
    Trả về results_dict.
    """
    section(f"Deep MLP — TensorFlow/Keras{suffix}")

    if not TF_AVAILABLE:
        warn("TensorFlow không khả dụng. Bỏ qua Deep MLP.")
        return {}

    feats    = top_features if top_features else feat_names
    idx      = [feat_names.index(f) for f in feats] if top_features else None
    Xi_train = X_train[:, idx] if idx else X_train
    Xi_test  = X_test[:, idx]  if idx else X_test
    input_dim = Xi_train.shape[1]

    results = {}

    # ── Binary
    log("  MLP — binary classification ...")
    mlp_bin  = build_mlp_binary(input_dim)
    hist_bin = mlp_bin.fit(
        Xi_train, y_bin_train.astype(np.float32),
        validation_data=(Xi_test, y_bin_test.astype(np.float32)),
        epochs=60,
        batch_size=2048,
        class_weight={0: 1.0, 1: float(np.sum(y_bin_train == 0)) / np.sum(y_bin_train == 1)},
        callbacks=_get_callbacks("mlp_binary", suffix),
        verbose=0
    )
    y_prob_bin = mlp_bin.predict(Xi_test, verbose=0).ravel()
    y_pred_bin = (y_prob_bin >= 0.5).astype(int)
    acc, f1 = evaluate("Deep_MLP_binary", y_bin_test, y_pred_bin,
                       y_prob_bin, ["BENIGN", "ATTACK"], suffix)
    plot_confusion("Deep_MLP_binary", y_bin_test, y_pred_bin,
                   ["BENIGN", "ATTACK"], suffix)
    plot_training_history(hist_bin, "MLP_binary", suffix)
    results["DeepMLP_binary"] = {"acc": acc, "f1": f1}

    # ── Multi-class
    log("  MLP — multi-class classification ...")
    n_classes = len(class_names)
    mlp_mul   = build_mlp_multi(input_dim, n_classes)
    hist_mul  = mlp_mul.fit(
        Xi_train, y_mul_train,
        validation_data=(Xi_test, y_mul_test),
        epochs=60,
        batch_size=2048,
        callbacks=_get_callbacks("mlp_multi", suffix),
        verbose=0
    )
    y_pred_mul = np.argmax(mlp_mul.predict(Xi_test, verbose=0), axis=1)
    cnames = [class_names[i] for i in sorted(class_names)]
    acc, f1 = evaluate("Deep_MLP_multi", y_mul_test, y_pred_mul, None, cnames, suffix)
    plot_confusion("Deep_MLP_multi", y_mul_test, y_pred_mul, None, suffix)
    plot_training_history(hist_mul, "MLP_multi", suffix)
    results["DeepMLP_multi"] = {"acc": acc, "f1": f1}

    return results
