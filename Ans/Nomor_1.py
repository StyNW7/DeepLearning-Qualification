import os
import re
import math
import json
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple

# Sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

# Keras / TensorFlow
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, callbacks

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# --------------- (a) LOAD & PREPROCESS ---------------

CSV_PATH = "../Dataset/Case-01/automobile.csv"  # ganti path jika perlu

df = pd.read_csv(CSV_PATH)

# Drop kolom identifier yang tidak informatif untuk prediksi
if "ID" in df.columns:
    df = df.drop(columns=["ID"])

# Target
TARGET_COL = "Price"
assert TARGET_COL in df.columns, f"Kolom target '{TARGET_COL}' tidak ditemukan."

# ---- Clean Levy: '-' -> NaN -> imputasi median
def clean_levy(x):
    x = str(x).strip()
    if x == "-" or x == "" or x.lower() == "nan":
        return np.nan
    # hapus koma/pemisah jika ada
    x = re.sub(r"[^\d.]", "", x)
    try:
        return float(x)
    except:
        return np.nan

df["Levy"] = df["Levy"].apply(clean_levy)
levy_median = df["Levy"].median()
df["Levy"] = df["Levy"].fillna(levy_median)

# ---- Clean Mileage: '123456 km' -> 123456 (int)
def clean_mileage(x):
    s = str(x)
    s = re.sub(r"[^\d]", "", s)
    return int(s) if s.isdigit() else np.nan

df["Mileage"] = df["Mileage"].apply(clean_mileage)

# Imputasi mileage jika ada NaN (harusnya tidak banyak)
if df["Mileage"].isna().any():
    df["Mileage"] = df["Mileage"].fillna(df["Mileage"].median())

# ---- Clean Engine volume: '2.0' atau '2' -> float 2.0
def parse_engine_volume(x):
    s = str(x)
    m = re.search(r"\d+(\.\d+)?", s)
    if m:
        return float(m.group(0))
    return np.nan

df["Engine volume"] = df["Engine volume"].apply(parse_engine_volume)
if df["Engine volume"].isna().any():
    df["Engine volume"] = df["Engine volume"].fillna(df["Engine volume"].median())

# ---- Doors: nilai seperti '2-Mar', '4-May', '>5'
def normalize_doors(x):
    s = str(x).strip()
    if s.startswith(">"):
        # treat '>5' as 6
        return 6
    # ambil digit pertama sebagai jumlah pintu (konservatif)
    m = re.search(r"\d+", s)
    if m:
        return int(m.group(0))
    return np.nan

df["Doors"] = df["Doors"].apply(normalize_doors)
if df["Doors"].isna().any():
    # fallback: mode
    df["Doors"] = df["Doors"].fillna(df["Doors"].mode().iloc[0])

# ---- Leather interior: 'Yes'/'No' -> category (OneHot nanti)
# ---- Pastikan kolom numerik sesuai tipe
numeric_cols_initial = ["Levy", "Prod. year", "Engine volume", "Mileage", "Cylinders", "Doors", "Airbags"]
for c in numeric_cols_initial:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Imputasi numerik yang mungkin NaN
for c in numeric_cols_initial:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].median())

# ---- Batasi cardinality Model (Top-N)
TOP_N_MODELS = 50
if "Model" in df.columns:
    top_models = df["Model"].value_counts().nlargest(TOP_N_MODELS).index
    df["Model"] = df["Model"].where(df["Model"].isin(top_models), other="__OTHER__")

# --------------- (b) SPLIT DATA ---------------

y = df[TARGET_COL].values.astype("float32")
X = df.drop(columns=[TARGET_COL])

# Tipe kolom
numeric_cols = ["Levy", "Prod. year", "Engine volume", "Mileage", "Cylinders", "Doors", "Airbags"]
categorical_cols = [c for c in X.columns if c not in numeric_cols]

# Preprocessor: Standardize numerik + OneHot kategorikal (handle_unknown='ignore')
numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols),
    ],
    remainder="drop",
    verbose_feature_names_out=False
)

# Split 70/15/15 (train/val/test)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.15, random_state=RANDOM_STATE
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.1765, random_state=RANDOM_STATE
)
# 0.1765 ≈ 15% dari total (0.85 * 0.1765 ≈ 0.15) → hasil total 70/15/15

# Fit preprocessor di train, transform semuanya
X_train_prep = preprocessor.fit_transform(X_train)
X_val_prep   = preprocessor.transform(X_val)
X_test_prep  = preprocessor.transform(X_test)
X_train_full_prep = preprocessor.fit_transform(X_train_full)  # untuk retrain best model (train+val)

input_dim = X_train_prep.shape[1]
print(f"Input dim (after preprocessing): {input_dim}")

# --------------- (c) BASELINE MLP ---------------

def build_mlp(
    input_dim: int,
    hidden_layers: int = 2,
    units: int = 128,
    activation: str = "relu",
    dropout_rate: float = 0.2,
    l2_reg: float = 1e-6,
    learning_rate: float = 1e-3,
):
    model = keras.Sequential()
    model.add(layers.Input(shape=(input_dim,)))
    for _ in range(hidden_layers):
        model.add(layers.Dense(units, activation=None,
                               kernel_regularizer=regularizers.l2(l2_reg)))
        model.add(layers.BatchNormalization())
        model.add(layers.Activation(activation))
        model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(1, activation="linear"))
    opt = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=opt, loss="mse", metrics=["mae"])
    return model

baseline_model = build_mlp(
    input_dim=input_dim,
    hidden_layers=2,
    units=128,
    activation="relu",
    dropout_rate=0.2,
    l2_reg=1e-6,
    learning_rate=1e-3,
)

es = callbacks.EarlyStopping(
    monitor="val_loss", patience=20, restore_best_weights=True
)

history = baseline_model.fit(
    X_train_prep, y_train,
    validation_data=(X_val_prep, y_val),
    epochs=300,
    batch_size=256,
    callbacks=[es],
    verbose=0
)

# --------------- (d) EVALUASI BASELINE ---------------

def evaluate_regression(y_true, y_pred, prefix=""):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = math.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"{prefix}MAE : {mae:,.4f}")
    print(f"{prefix}MSE : {mse:,.4f}")
    print(f"{prefix}RMSE: {rmse:,.4f}")
    print(f"{prefix}R^2 : {r2:,.4f}")
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}

print("\n=== Baseline MLP evaluation on Validation ===")
val_pred = baseline_model.predict(X_val_prep, verbose=0).ravel()
baseline_val_metrics = evaluate_regression(y_val, val_pred, prefix="[VAL] ")

print("\n=== Baseline MLP evaluation on Test ===")
test_pred = baseline_model.predict(X_test_prep, verbose=0).ravel()
baseline_test_metrics = evaluate_regression(y_test, test_pred, prefix="[TEST] ")

# --------------- (e) HYPERPARAMETER TUNING (≥5 PARAM) ---------------

search_space = {
    "hidden_layers": [1, 2, 3],
    "units": [64, 128, 256],
    "activation": ["relu", "gelu"],
    "dropout_rate": [0.1, 0.2, 0.3],
    "l2_reg": [1e-6, 1e-5, 1e-4],
    "learning_rate": [1e-3, 5e-4],
    "batch_size": [128, 256, 512],
}

from itertools import product

# Kita batasi jumlah kombinasi agar runtimes wajar; pilih subset acak dari kartesian product
all_keys = list(search_space.keys())
all_values = [search_space[k] for k in all_keys]
all_combos = list(product(*all_values))

# Agar tidak berlebihan, sampling 20 konfigurasi acak unik
rng = np.random.default_rng(RANDOM_STATE)
idxs = rng.choice(len(all_combos), size=min(20, len(all_combos)), replace=False)
picked_combos = [all_combos[i] for i in idxs]

results = []
for combo in picked_combos:
    params = dict(zip(all_keys, combo))
    model = build_mlp(
        input_dim=input_dim,
        hidden_layers=params["hidden_layers"],
        units=params["units"],
        activation=params["activation"],
        dropout_rate=params["dropout_rate"],
        l2_reg=params["l2_reg"],
        learning_rate=params["learning_rate"],
    )
    es_tune = callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    hist = model.fit(
        X_train_prep, y_train,
        validation_data=(X_val_prep, y_val),
        epochs=200,
        batch_size=params["batch_size"],
        verbose=0,
        callbacks=[es_tune]
    )
    # evaluasi di validation
    val_pred = model.predict(X_val_prep, verbose=0).ravel()
    metrics = evaluate_regression(y_val, val_pred, prefix="")
    row = {"params": params, **metrics}
    results.append(row)

# Urutkan berdasarkan MAE (semakin kecil semakin baik)
results_df = pd.DataFrame(results).sort_values(by="MAE", ascending=True).reset_index(drop=True)
print("\n=== Top 5 configs (by Val MAE) ===")
print(results_df.head(5))

# Ambil best config, retrain di (train + val), evaluate di test
best_params = results_df.loc[0, "params"]
print("\n=== Best Params ===")
print(best_params)

best_model = build_mlp(
    input_dim=input_dim,
    hidden_layers=best_params["hidden_layers"],
    units=best_params["units"],
    activation=best_params["activation"],
    dropout_rate=best_params["dropout_rate"],
    l2_reg=best_params["l2_reg"],
    learning_rate=best_params["learning_rate"],
)

es_final = callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True)

# Retrain on train+val → gunakan X_train_full_prep & y_train_full
X_train_full_prep = preprocessor.fit_transform(X_train_full)
best_model.fit(
    X_train_full_prep, y_train_full,
    validation_split=0.1,
    epochs=300,
    batch_size=best_params["batch_size"],
    verbose=0,
    callbacks=[es_final]
)

# Final Test evaluation
X_test_final = preprocessor.transform(X_test)
test_pred_best = best_model.predict(X_test_final, verbose=0).ravel()
print("\n=== Final Evaluation on Test (Best Config) ===")
final_test_metrics = evaluate_regression(y_test, test_pred_best, prefix="[TEST-BEST] ")

# Simpan ringkasan hasil tuning
results_df.to_csv("case1_hpt_results.csv", index=False)
print("\nTuning results saved to: case1_hpt_results.csv")