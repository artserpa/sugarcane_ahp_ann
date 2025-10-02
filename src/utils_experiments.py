import numpy as np
import pandas as pd
from sklearn.model_selection import (
    RepeatedKFold,
    GridSearchCV)
from sklearn.linear_model import(
    Ridge,
    RidgeCV
)
from sklearn.preprocessing import (
    StandardScaler, 
    PolynomialFeatures
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error, 
    r2_score
)
from tensorflow import keras
from tensorflow.keras import (
    layers, 
    regularizers
)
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

def evaluate_mlp_kfold(X, y, mlp_params,
                       n_splits=5, n_repeats=5, epochs=300,
                       batch_size=2, patience=15):
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
    fold_metrics = []
    fold_preds = []
    for fold_idx, (train_idx, test_idx) in enumerate(rkf.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler_X = StandardScaler().fit(X_train)
        X_tr = scaler_X.transform(X_train)
        X_ts = scaler_X.transform(X_test)

        scaler_y = StandardScaler().fit(y_train.reshape(-1, 1))
        y_tr = scaler_y.transform(y_train.reshape(-1, 1)).ravel()

        input_dim = X_tr.shape[1]
        model = build_mlp(input_dim, **mlp_params)
        early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                                       restore_best_weights=True, verbose=0)
        model.fit(X_tr, y_tr.reshape(-1, 1),
                  validation_split=0.2, epochs=epochs,
                  batch_size=batch_size, callbacks=[early_stop], verbose=0)
        y_pred_scaled = model.predict(X_ts, verbose=0).ravel()

        y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        y_true = y_test.ravel()

        test_mse = mean_squared_error(y_true, y_pred)
        test_r2 = r2_score(y_true, y_pred)

        y_tr_pred_scaled = model.predict(X_tr, verbose=0).ravel()
        y_tr_pred = scaler_y.inverse_transform(y_tr_pred_scaled.reshape(-1,1)).ravel()
        train_mse = mean_squared_error(y_train.ravel(), y_tr_pred)
        train_r2 = r2_score(y_train.ravel(), y_tr_pred)

        fold_metrics.append({
            'fold': fold_idx,
            'train_mse': train_mse,
            'train_r2': train_r2,
            'test_mse': test_mse,
            'test_r2': test_r2            
        })
        fold_preds.append({
            'fold': fold_idx,
            'y_true': y_true,
            'y_pred': y_pred
        })
    df = pd.DataFrame(fold_metrics)
    summary = {
        'n_folds': len(df),
        'mse_train_mean': df['train_mse'].mean(),
        'mse_train_std': df['train_mse'].std(),
        'r2_train_mean': df['train_r2'].mean(),
        'r2_train_std': df['train_r2'].std(),
        'mse_test_mean': df['test_mse'].mean(),
        'mse_test_std': df['test_mse'].std(),
        'r2_test_mean': df['test_r2'].mean(),
        'r2_test_std': df['test_r2'].std()
    }
    plot_kfold_results(fold_preds)
    return summary

def evaluate_mlp_kfold_aug(X, X_aug, y, y_aug, mlp_params,
                       n_splits=5, n_repeats=5, epochs=300,
                       batch_size=2, patience=15):
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
    fold_metrics = []
    fold_preds = []
    for fold_idx, (train_idx, test_idx) in enumerate(rkf.split(X)):
        X_train, X_test = np.vstack((X[train_idx], X_aug)), X[test_idx]
        y_train, y_test = np.hstack((y[train_idx], y_aug)), y[test_idx]

        scaler_X = StandardScaler().fit(X_train)
        X_tr = scaler_X.transform(X_train)
        X_ts = scaler_X.transform(X_test)

        scaler_y = StandardScaler().fit(y_train.reshape(-1, 1))
        y_tr = scaler_y.transform(y_train.reshape(-1, 1)).ravel()

        input_dim = X_tr.shape[1]
        model = build_mlp(input_dim, **mlp_params)
        early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                                       restore_best_weights=True, verbose=0)
        model.fit(X_tr, y_tr.reshape(-1, 1),
                  validation_split=0.2, epochs=epochs,
                  batch_size=batch_size, callbacks=[early_stop], verbose=0)
        y_pred_scaled = model.predict(X_ts, verbose=0).ravel()

        y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        y_true = y_test.ravel()

        test_mse = mean_squared_error(y_true, y_pred)
        test_r2 = r2_score(y_true, y_pred)

        y_tr_pred_scaled = model.predict(X_tr, verbose=0).ravel()
        y_tr_pred = scaler_y.inverse_transform(y_tr_pred_scaled.reshape(-1,1)).ravel()
        train_mse = mean_squared_error(y_train.ravel(), y_tr_pred)
        train_r2 = r2_score(y_train.ravel(), y_tr_pred)

        fold_metrics.append({
            'fold': fold_idx,
            'train_mse': train_mse,
            'train_r2': train_r2,
            'test_mse': test_mse,
            'test_r2': test_r2            
        })
        fold_preds.append({
            'fold': fold_idx,
            'y_true': y_true,
            'y_pred': y_pred
        })
    df = pd.DataFrame(fold_metrics)
    summary = {
        'n_folds': len(df),
        'mse_train_mean': df['train_mse'].mean(),
        'mse_train_std': df['train_mse'].std(),
        'r2_train_mean': df['train_r2'].mean(),
        'r2_train_std': df['train_r2'].std(),
        'mse_test_mean': df['test_mse'].mean(),
        'mse_test_std': df['test_mse'].std(),
        'r2_test_mean': df['test_r2'].mean(),
        'r2_test_std': df['test_r2'].std()
    }
    plot_kfold_results(fold_preds)
    return summary

def evaluate_ridge_kfold(X, y, n_splits=5, n_repeats=5, alphas=[0.1], plot_result=None):
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats,
                        random_state=42)

    fold_preds = []
    fold_metrics = []
    for alpha in alphas:
        ridge = Ridge(alpha=alpha)

        for train_idx, test_idx in rkf.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            scaler_X = StandardScaler().fit(X_train)
            X_tr = scaler_X.transform(X_train)
            X_ts = scaler_X.transform(X_test)

            scaler_y = StandardScaler().fit(y_train.reshape(-1, 1))
            y_tr = scaler_y.transform(y_train.reshape(-1, 1)).ravel()

            ridge.fit(X_tr, y_tr)

            y_pred_scaled = ridge.predict(X_ts)
            y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
            y_true = y_test.ravel()

            test_mse = mean_squared_error(y_true, y_pred)
            test_r2 = r2_score(y_true, y_pred)

            y_tr_pred_scaled = ridge.predict(X_tr).ravel()
            y_tr_pred = scaler_y.inverse_transform(y_tr_pred_scaled.reshape(-1,1)).ravel()
            train_mse = mean_squared_error(y_train.ravel(), y_tr_pred)
            train_r2 = r2_score(y_train.ravel(), y_tr_pred)

            fold_metrics.append({
            'alpha': alpha,
            'train_mse': train_mse,
            'train_r2': train_r2,
            'test_mse': test_mse,
            'test_r2': test_r2            
            })

            fold_preds.append({
            'alpha': alpha,
            'y_true': y_true,
            'y_pred': y_pred
            })

        # Agregando estatísticas por alpha
        df = pd.DataFrame(fold_metrics)
        summary = {
        'alpha': alpha,
        'mse_train_mean': df['train_mse'].mean(),
        'mse_train_std': df['train_mse'].std(),
        'r2_train_mean': df['train_r2'].mean(),
        'r2_train_std': df['train_r2'].std(),
        'mse_test_mean': df['test_mse'].mean(),
        'mse_test_std': df['test_mse'].std(),
        'r2_test_mean': df['test_r2'].mean(),
        'r2_test_std': df['test_r2'].std()
        }
        if plot_result:
            plot_kfold_results(fold_preds)
    return summary

def evaluate_rf_kfold(X, y, n_splits=5, n_repeats=5, rf_params=None, plot_result=None):
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats,
                        random_state=42)

    fold_preds = []
    fold_metrics = []

    for train_idx, test_idx in rkf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler_X = StandardScaler().fit(X_train)
        X_tr = scaler_X.transform(X_train)
        X_ts = scaler_X.transform(X_test)

        scaler_y = StandardScaler().fit(y_train.reshape(-1, 1))
        y_tr = scaler_y.transform(y_train.reshape(-1, 1)).ravel()

        model = RandomForestRegressor(**rf_params)
        model.fit(X_tr, y_tr)

        y_pred_scaled = model.predict(X_ts)
        y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        y_true = y_test.ravel()

        test_mse = mean_squared_error(y_true, y_pred)
        test_r2 = r2_score(y_true, y_pred)

        y_tr_pred_scaled = model.predict(X_tr).ravel()
        y_tr_pred = scaler_y.inverse_transform(y_tr_pred_scaled.reshape(-1,1)).ravel()
        train_mse = mean_squared_error(y_train.ravel(), y_tr_pred)
        train_r2 = r2_score(y_train.ravel(), y_tr_pred)

        fold_metrics.append({
        'rf_params': rf_params,
        'train_mse': train_mse,
        'train_r2': train_r2,
        'test_mse': test_mse,
        'test_r2': test_r2            
        })

        fold_preds.append({
        'rf_params': rf_params,
        'y_true': y_true,
        'y_pred': y_pred
        })

    # Agregando estatísticas por alpha
    df = pd.DataFrame(fold_metrics)
    summary = {
    'rf_params': rf_params,
    'mse_train_mean': df['train_mse'].mean(),
    'mse_train_std': df['train_mse'].std(),
    'r2_train_mean': df['train_r2'].mean(),
    'r2_train_std': df['train_r2'].std(),
    'mse_test_mean': df['test_mse'].mean(),
    'mse_test_std': df['test_mse'].std(),
    'r2_test_mean': df['test_r2'].mean(),
    'r2_test_std': df['test_r2'].std()
    }
    if plot_result:
        plot_kfold_results(fold_preds)
    return summary

def plot_kfold_results(fold_preds):

    slope_list = []
    intercepet_list = []
    y_all_true = np.concatenate([fp["y_true"] for fp in fold_preds])
    y_all_pred = np.concatenate([fp["y_pred"] for fp in fold_preds])
    mx = 1.1 * max(y_all_true.max(), y_all_pred.max())
    mn = 0.9 * min(y_all_true.min(), y_all_pred.min())
    plt.figure(figsize=(6.4, 4.8))
    for fp in fold_preds:
        plt.scatter(fp['y_true'], fp['y_pred'], alpha=0.7)
        slope, intercept = np.polyfit(fp['y_true'], fp['y_pred'], 1)
        slope_list.append(slope)
        intercepet_list.append(intercept)
    slope_mean = np.mean(slope_list)
    intercept_mean = np.mean(intercepet_list)
    plt.plot([mn, mx], [mn, mx], 'k--')
    plt.plot([mn, mx], [slope_mean*mn+intercept_mean, slope_mean*mx+intercept_mean], 'k-')
    plt.xlabel('Experimental')
    plt.ylabel('Model')
    plt.show()

# save results to csv/json
def save_results_summary(outpath, summary_dict):
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    if outpath.endswith('.json'):
        with open(outpath, 'w') as f:
            json.dump(summary_dict, f, indent=4)
    else:
        pd.DataFrame([summary_dict]).to_csv(outpath, index=False)

