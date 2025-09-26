import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split, RepeatedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow import keras
from tensorflow.keras import layers, regularizers, callbacks
from scipy.stats import pearsonr
import seaborn as sns

def build_model(hidden_units, activation, optimizer, l2=0.0):
    model = keras.Sequential([
        layers.Dense(hidden_units, activation=activation,
                     kernel_regularizer=regularizers.l2(l2),
                     input_shape=(2,)),
        layers.Dense(1, activation='linear')
    ])
    model.compile(optimizer=optimizer, loss='mse')
    return model

def train_and_evaluate(X, y, hidden_units, activation, optimizer,
                       runs=5, epochs=200, batch_size=2, test_size=0.3):
    mse_scores, r2_scores, models = [], [], []

    for i in range(runs):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=True
        )
        
        es = callbacks.EarlyStopping(monitor='loss', patience=20, restore_best_weights=True)
        model = build_model(hidden_units, activation, optimizer)
        model.fit(X_train, 
                  y_train, 
                  epochs=epochs,
                  batch_size=batch_size,
                  callbacks=[es], 
                  verbose=0)
        
        y_pred = model.predict(X_test, verbose=0)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        #r2 = pearsonr(y_test.flatten(), y_pred.flatten())[0] ** 2

        mse_scores.append(mse)
        r2_scores.append(r2)
        models.append(model)
        best_model = models[np.argmin(mse_scores)]

    return {
       'hidden_units': hidden_units,
       'activation': activation,
       'optimizer': optimizer,
       'avg_mse': np.mean(mse_scores),
       'std_mse': np.std(mse_scores),
       'avg_r2': np.mean(r2_scores),
       'model': best_model
    }

def plot_top_10(df, target_name):
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(df)), df['avg_mse'], yerr=df['std_mse'], capsize=5)

    plt.xticks(
        range(len(df)),
        [f"{a}-{o}-{h}" for a,o,h in zip(df["activation"], df["optimizer"], df["hidden_units"])],
        rotation=45, ha="right"
    )
    plt.ylabel('MSE')
    plt.title(f'Top 10 configurations - {target_name}')
    plt.show()

def plot_sorted(y_true, y_pred, split, target_name):
    order = np.argsort(y_true.flatten())
    y_true_sorted = y_true[order]
    y_pred_sorted = y_pred[order]

    plt.figure(figsize=(6.4, 4.8))
    plt.plot(range(len(y_true_sorted)), y_true_sorted, 'o', label='Experimental')
    plt.plot(range(len(y_pred_sorted)), y_pred_sorted, '-', label='Model')
    plt.xlabel('Sample')
    plt.ylabel(target_name)
    plt.legend()
    plt.title(f'{target_name} ({split}) - Experimental vs. Model')
    plt.show()

def plot_scatter(y_true, y_pred, split, target_name):
    plt.figure(figsize=(6.4, 4.8))
    plt.scatter(y_true, y_pred, label='Data')
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val*0.9, max_val*1.1], [min_val*0.9, max_val*1.1], 'k--', label='y=x')
    #r2 = r2_score(y_true, y_pred)
    r2 = pearsonr(y_true.flatten(), y_pred.flatten())[0] ** 2
    plt.xlabel('Experimental')
    plt.ylabel('Model')
    plt.title(f'{target_name} ({split}) - R2={r2:.3f}')
    plt.legend()
    plt.show()

def evaluate_best_model(X, y, scaler_y, best_config, target_name,
                         epochs=200, batch_size=4, test_size=0.3):
    X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=True
        )
    
    model = build_model(
        best_config['hidden_units'],
        best_config['activation'],
        best_config['optimizer']
    )
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    y_train_true = scaler_y.inverse_transform(y_train)
    y_test_true = scaler_y.inverse_transform(y_test)
    y_train_pred = scaler_y.inverse_transform(y_train_pred)
    y_test_pred = scaler_y.inverse_transform(y_test_pred)

    plot_sorted(y_train_true, y_train_pred, 'Train', target_name)
    r2_train = plot_scatter(y_train_true, y_train_pred, 'Train', target_name)
    
    plot_sorted(y_test_true, y_test_pred, 'Test', target_name)
    r2_test = plot_scatter(y_test_true, y_test_pred, 'Test', target_name)

    return {'r2_train': r2_train, 'r2_test': r2_test, 'model': model}

def analyze_hyperparams(df, target):
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    sns.boxplot(x="hidden_units", y="avg_mse", data=df)
    plt.title(f"{target} - Hidden Units")

    plt.subplot(1,3,2)
    sns.boxplot(x="activation", y="avg_mse", data=df)
    plt.title(f"{target} - Activation")

    plt.subplot(1,3,3)
    sns.boxplot(x="optimizer", y="avg_mse", data=df)
    plt.title(f"{target} - Optimizer")

    plt.tight_layout()
    plt.show()

def build_mlp(hidden_units, activation, optimizer, l2_reg=1e-3):
    model = keras.Sequential([
        layers.Dense(
            hidden_units, activation=activation, input_shape=(2,),
            kernel_regularizer=regularizers.l2(l2_reg)
        ),
        layers.Dense(1, activation='linear')
    ])
    model.compile(optimizer=optimizer, loss='mse')
    return model

def evaluate_model_cv(X, y, model_type='mlp', hidden_units=3, activation='tanh',
                      optimizer='adam', l2_reg=1e-3, runs=5, folds=5, epochs=300, batch_size=2):
    
    rkf = RepeatedKFold(n_splits=folds, n_repeats=runs)

    mse_scores, r2_scores = [], []

    for train_idx, test_idx in rkf.split(X):

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler_X = MinMaxScaler().fit(X_train)
        X_train_scaled = scaler_X.transform(X_train)
        X_test_scaled = scaler_X.transform(X_test)

        scaler_y = MinMaxScaler().fit(y_train.reshape(-1, 1))
        y_train_scaled = scaler_y.transform(y_train.reshape(-1, 1))
        y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1))

        if model_type == 'ridge':
            model = Ridge(alpha=l2_reg)
            model.fit(X_train_scaled, y_train_scaled)
            y_pred_scaled = model.predict(X_test_scaled)
        else:
            model = build_mlp(hidden_units, activation, optimizer, l2_reg)
            early_stop = keras.callbacks.EarlyStopping(
                patience=20, restore_best_weights=True, verbose=0
            )
            model.fit(X_train_scaled, y_train_scaled,
                      epochs=epochs, batch_size=batch_size,
                      verbose=0, validation_split=0.2,
                      callbacks=[early_stop])
            y_pred_scaled = model.predict(X_test_scaled)

        y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        y_true = y_test.flatten()

        mse_scores.append(mean_squared_error(y_true, y_pred))
        #r2_scores.append(r2_score(y_true, y_pred))
        r2_scores.append(pearsonr(y_true.flatten(), y_pred.flatten())[0] ** 2)

    return {
        'model_type': model_type,
        'hidden_units': hidden_units if model_type == 'mlp' else None,
        'activation': activation if model_type == 'mlp' else None,
        'optimizer': optimizer if model_type == 'mlp' else None,
        'l2_reg': l2_reg,
        'avg_mse': np.mean(mse_scores),
        'std_mse': np.std(mse_scores),
        'avg_r2': np.mean(r2_scores),
        'std_r2': np.std(r2_scores)
    }

def plot_comparison(results_df, target_name):
    plt.figure(figsize=(10, 5))
    bars = plt.bar(range(len(results_df)), results_df["avg_mse"], yerr=results_df["std_mse"], capsize=5)
    plt.xticks(range(len(results_df)), results_df["label"], rotation=45, ha="right")
    plt.ylabel("Average MSE (± STD)")
    plt.title(f"Model comparison - {target_name}")
    plt.show()

def retrain_and_plot(X, y, best_config, target_name, epochs=300, batch_size=2):
    """Refaz o treinamento com a melhor config e plota os resultados"""
    scaler_X = MinMaxScaler().fit(X)
    scaler_y = MinMaxScaler().fit(y.reshape(-1, 1))
    X_scaled = scaler_X.transform(X)
    y_scaled = scaler_y.transform(y.reshape(-1, 1))
    
    X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_scaled, test_size=0.3, shuffle=True
        )

    # Reconstrói o modelo
    if best_config["model_type"] == "ridge":
        model = Ridge(alpha=best_config["l2_reg"])
        model.fit(X_train, y_train)
        y_pred_scaled = model.predict(X_test)
    else:
        model = build_mlp(
            hidden_units=best_config["hidden_units"],
            activation=best_config["activation"],
            optimizer=best_config["optimizer"],
            l2_reg=best_config["l2_reg"]
        )
        early_stop = keras.callbacks.EarlyStopping(
            patience=20, restore_best_weights=True, verbose=0
        )
        model.fit(X_train, y_train,
                  epochs=epochs, batch_size=batch_size,
                  verbose=0, validation_split=0.2,
                  callbacks=[early_stop])
        y_pred_scaled = model.predict(X_test)

    # Inversão da escala
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_true = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

    # Gráficos
    plot_sorted(y_true, y_pred, 'Test', target_name)
    r2 = plot_scatter(y_true, y_pred, 'Test', target_name)

    return model, r2