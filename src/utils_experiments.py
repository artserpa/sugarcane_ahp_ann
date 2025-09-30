# utils_experiments.py  (copie/cole no notebook)
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow import keras
from tensorflow.keras import layers, regularizers
import matplotlib.pyplot as plt
import json
import os
import random

# Reproducibilidade (define seed)
def set_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except Exception:
        pass

set_seed(42)

# Build MLP factory
def build_mlp(input_dim, hidden_units, activation, optimizer, l2_reg=1e-4):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(hidden_units, activation=activation,
                     kernel_regularizer=regularizers.l2(l2_reg)),
        layers.Dense(1, activation="linear")
    ])
    model.compile(optimizer=optimizer, loss="mse")
    return model

# Função genérica de CV para qualquer modelo (sklearn-like or keras)
def evaluate_with_repeated_kfold(X, y, model_type="mlp", mlp_params=None,
                                 sklearn_model=None,
                                 n_splits=5, n_repeats=5, epochs=300, batch_size=2, patience=15,
                                 return_fold_predictions=False, plot=False):
    """
    model_type: "mlp" or "sklearn"
    mlp_params: dict for build_mlp (hidden_units, activation, optimizer, l2_reg, lr)
    sklearn_model: an instantiated sklearn regressor (used when model_type=="sklearn")
    Returns: dict with metrics and optionally fold predictions
    """
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
    fold_metrics = []
    fold_preds = []  # optional

    for fold_idx, (train_idx, test_idx) in enumerate(rkf.split(X)):
        # Split
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Scale X and y — fit only on train
        scaler_X = StandardScaler().fit(X_train)
        X_tr = scaler_X.transform(X_train)
        X_te = scaler_X.transform(X_test)

        scaler_y = StandardScaler().fit(y_train.reshape(-1,1))
        y_tr = scaler_y.transform(y_train.reshape(-1,1)).ravel()   # shape (n,)
        # y_te we'll keep original to compute metrics in original units

        if model_type == "sklearn":
            # sklearn regressor expects y as 1d
            model = sklearn_model
            model.fit(X_tr, y_tr)
            y_pred_scaled = model.predict(X_te)
        else:
            # MLP: build new model each fold
            params = mlp_params.copy() if mlp_params else {}
            input_dim = X_tr.shape[1]
            model = build_mlp(input_dim, **params)
            early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                                       restore_best_weights=True, verbose=0)
            # y_tr must be 2D for keras.fit
            model.fit(X_tr, y_tr.reshape(-1,1),
                      validation_split=0.2, epochs=epochs, batch_size=batch_size,
                      callbacks=[early_stop], verbose=0)
            y_pred_scaled = model.predict(X_te, verbose=0).ravel()

        # inverse transform preds to original y units
        y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1,1)).ravel()
        y_true = y_test.ravel()

        mse = mean_squared_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        # also compute train metrics (to estimate gap)
        if model_type == "sklearn":
            y_tr_pred_scaled = model.predict(X_tr)
        else:
            y_tr_pred_scaled = model.predict(X_tr, verbose=0).ravel()
        y_tr_pred = scaler_y.inverse_transform(y_tr_pred_scaled.reshape(-1,1)).ravel()
        train_mse = mean_squared_error(y_train.ravel(), y_tr_pred)
        train_r2 = r2_score(y_train.ravel(), y_tr_pred)

        fold_metrics.append({
            "fold": fold_idx,
            "mse_test": mse, "r2_test": r2,
            "mse_train": train_mse, "r2_train": train_r2
        })
        if return_fold_predictions:
            fold_preds.append({"y_true": y_true, "y_pred": y_pred, "fold": fold_idx})

    # aggregate
    df = pd.DataFrame(fold_metrics)
    summary = {
        "n_folds": len(df),
        "mse_test_mean": df["mse_test"].mean(),
        "mse_test_std": df["mse_test"].std(),
        "r2_test_mean": df["r2_test"].mean(),
        "r2_test_std": df["r2_test"].std(),
        "mse_train_mean": df["mse_train"].mean(),
        "r2_train_mean": df["r2_train"].mean(),
        "folds_df": df
    }
    if return_fold_predictions:
        summary["fold_preds"] = fold_preds
        if plot:
            # junta todos os folds
            y_all = np.concatenate([fp["y_true"] for fp in fold_preds])
            y_all_pred = np.concatenate([fp["y_pred"] for fp in fold_preds])

            # scatter
            plt.figure(figsize=(5,5))
            plt.scatter(y_all, y_all_pred, alpha=0.7)
            mx = max(y_all.max(), y_all_pred.max())
            mn = min(y_all.min(), y_all_pred.min())
            plt.plot([mn,mx],[mn,mx],'k--')
            r2 = r2_score(y_all, y_all_pred)
            plt.xlabel("Experimental")
            plt.ylabel("Predito")
            plt.title(f"OOF Scatter - R²={r2:.3f}")
            plt.show()

            # sorted
            order = np.argsort(y_all)
            plt.figure(figsize=(8,4))
            plt.plot(y_all[order], 'o', label="Experimental")
            plt.plot(y_all_pred[order], '-', label="Predito")
            plt.xlabel("Amostra (ordenada)")
            plt.ylabel("Target")
            plt.legend()
            plt.title("OOF Sorted plot")
            plt.show()

    return summary

# helper plot for final evaluation (sorted + scatter)
def plot_final_eval(y_true, y_pred, title=None):
    # sorted plot
    order = np.argsort(y_true)
    y_t_s = y_true[order]
    y_p_s = y_pred[order]

    plt.figure(figsize=(8,4))
    plt.plot(range(len(y_t_s)), y_t_s, 'o', label='Experimental')
    plt.plot(range(len(y_p_s)), y_p_s, '-', label='Predito')
    plt.xlabel('Amostra (ordenada)')
    plt.ylabel('Target')
    plt.legend()
    if title: plt.title(title + " - sorted")
    plt.show()

    # scatter + y=x
    plt.figure(figsize=(5,5))
    plt.scatter(y_true, y_pred)
    mx = max(y_true.max(), y_pred.max())
    plt.plot([0,mx],[0,mx],'k--')
    r2 = r2_score(y_true, y_pred)
    plt.xlabel('Experimental')
    plt.ylabel('Predito')
    if title: plt.title(f"{title} - R²={r2:.3f}")
    plt.show()
    return r2

# save results to csv/json
def save_results_summary(outpath, summary_dict):
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    if outpath.endswith('.json'):
        with open(outpath, 'w') as f:
            json.dump(summary_dict, f, indent=4)
    else:
        pd.DataFrame([summary_dict]).to_csv(outpath, index=False)

