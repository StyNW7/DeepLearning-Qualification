import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ====================== CONFIG ======================
CSV_PATH = "../Dataset/Case-07/Household-Income-Analysis.csv"  # ubah sesuai path dataset Anda
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# ====================== LOAD DATA ======================
df = pd.read_csv(CSV_PATH)
print("Data shape:", df.shape)
print(df.head())

# ====================== FEATURES ======================
target_col = "Income"
y = df[target_col]
X = df.drop(columns=[target_col])

# Identify categorical and numerical features
cat_features = X.select_dtypes(include=["object"]).columns.tolist()
num_features = X.select_dtypes(exclude=["object"]).columns.tolist()

print("Categorical features:", cat_features)
print("Numerical features:", num_features)

# ====================== SPLIT DATA ======================
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE)

# ====================== PREPROCESSOR ======================
numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_features),
        ("cat", categorical_transformer, cat_features)
    ]
)

# ====================== TRANSFORM DATA ======================
X_train_prep = preprocessor.fit_transform(X_train)
X_val_prep = preprocessor.transform(X_val)
X_test_prep = preprocessor.transform(X_test)

print("Transformed feature shape:", X_train_prep.shape)

# ====================== MODEL ======================
def build_regression_model(input_dim):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(1)  # output layer tanpa aktivasi (regresi)
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss="mse",
                  metrics=["mae"])
    return model

input_dim = X_train_prep.shape[1]
model = build_regression_model(input_dim)

model.summary()

# ====================== TRAINING ======================
early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

history = model.fit(
    X_train_prep, y_train,
    validation_data=(X_val_prep, y_val),
    epochs=100,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

# ====================== EVALUATION ======================
y_pred = model.predict(X_test_prep).ravel()

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n=== Evaluation Results ===")
print("Mean Squared Error :", mse)
print("Mean Absolute Error:", mae)
print("R² Score           :", r2)

# ====================== SAVE MODEL ======================
model.save("case07_income_regressor.h5")
print("\nModel saved as case07_income_regressor.h5")