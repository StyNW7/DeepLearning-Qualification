import os
import re
import math
import random
import json
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict

# sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score
from sklearn.utils import class_weight

# tensorflow / keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, optimizers

# reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

# ---------------- CONFIG ----------------
CSV_PATH = "../Dataset/Case-06/Case-06.tsv"
MODEL_OUT = "case06_best_text_model.h5"

MAX_WORDS = 10000
MAX_LEN = 128
EMBEDDING_DIM = 100

# --------------- Robust CSV loader ----------------
def robust_read_reviews_csv(path: str) -> pd.DataFrame:
    """
    Try reading CSV normally. If pandas raises ParserError (common when text field contains
    unescaped commas), fall back to manual line parsing:
      - assume columns: ID, REVIEW, LABEL
      - take first comma-separated token as ID, last token as LABEL, middle joined as REVIEW
    Returns DataFrame with columns ['ID', 'REVIEW', 'LABEL'].
    """
    try:
        df = pd.read_csv(path)
        # Ensure required cols exist (case-insensitive)
        cols = [c.lower() for c in df.columns]
        if ("review" in cols) and ("label" in cols):
            # normalize column names
            colmap = {df.columns[i]: df.columns[i] for i in range(len(df.columns))}
            # rename if different cases
            for orig in df.columns:
                if orig.lower() == "review":
                    colmap[orig] = "REVIEW"
                if orig.lower() == "label":
                    colmap[orig] = "LABEL"
                if orig.lower() == "id":
                    colmap[orig] = "ID"
            df = df.rename(columns=colmap)
            # keep only needed cols if extras exist
            keep = [c for c in ["ID", "REVIEW", "LABEL"] if c in df.columns]
            df = df[keep]
            return df
        # if not standard, still return as-is and let later code fail clearly
        return df
    except pd.errors.ParserError:
        # fallback manual parsing
        rows = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            header = f.readline().rstrip("\n")
            # check if header looks like columns or first data row
            # if header contains non-numeric in first token, assume header present
            first_tokens = header.split(",")
            has_header = False
            if len(first_tokens) >= 3:
                # crude heuristic: first token not purely numeric or equals 'ID' => header
                if not first_tokens[0].strip().isdigit() or first_tokens[0].strip().lower() == "id":
                    has_header = True
            if not has_header:
                # treat header as data row
                f.seek(0)
            for line in f:
                line = line.rstrip("\n")
                if line.strip() == "":
                    continue
                parts = line.split(",")
                if len(parts) < 2:
                    continue
                # ID = first token
                id_token = parts[0].strip()
                # LABEL = last token
                label_token = parts[-1].strip()
                # REVIEW = join middle tokens (may contain commas)
                if len(parts) >= 3:
                    review_token = ",".join(parts[1:-1]).strip()
                else:
                    review_token = ""
                rows.append((id_token, review_token, label_token))
        df = pd.DataFrame(rows, columns=["ID", "REVIEW", "LABEL"])
        return df

# ---------------- (a) LOAD DATA ----------------
df = robust_read_reviews_csv(CSV_PATH)
# If columns missing, try to adapt known sample format
if "REVIEW" not in df.columns and "review" in df.columns:
    df = df.rename(columns={c: c.upper() for c in df.columns})

# If LABEL column is numeric-like but string type, normalize
if "LABEL" in df.columns:
    # strip spaces
    df["LABEL"] = df["LABEL"].astype(str).str.strip()
    # try convert to numeric where possible
    def to_int_if_possible(x):
        try:
            return int(float(x))
        except:
            return x
    df["LABEL"] = df["LABEL"].map(to_int_if_possible)

# For safety, if ID missing create it
if "ID" not in df.columns:
    df.insert(0, "ID", range(len(df)))

# show preview
print("Loaded dataframe shape:", df.shape)
print(df.head(6))

# ---------------- (b) PREPROCESS TEXT ----------------
def normalize_text(s: str) -> str:
    s = str(s)
    s = s.lower()
    s = re.sub(r"http\S+", " ", s)
    s = re.sub(r"[^0-9a-z\s]", " ", s)
    s = re.sub(r'(.)\1{2,}', r'\1\1', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

if "REVIEW" not in df.columns:
    # try common alternatives
    possible = [c for c in df.columns if "review" in c.lower() or "text" in c.lower()]
    if len(possible) > 0:
        df = df.rename(columns={possible[0]: "REVIEW"})
    else:
        raise ValueError("Could not find REVIEW column in CSV.")

df["text_clean"] = df["REVIEW"].fillna("").map(normalize_text)

# Map LABEL to binary: treat '5' as positive, others as negative (per problem statement)
def map_label_to_bin(x):
    try:
        xi = int(x)
        return 1 if xi == 5 else 0
    except:
        # if non-numeric label, attempt to map 'positive'/'negative' texts
        s = str(x).lower()
        if "pos" in s:
            return 1
        if "neg" in s:
            return 0
        # fallback: neutral -> positive?
        return 0

if "LABEL" not in df.columns:
    raise ValueError("LABEL column not found after parsing.")
df["label_bin"] = df["LABEL"].apply(map_label_to_bin)

# ---------------- (c) TOKENIZATION ----------------
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(df["text_clean"].tolist())
sequences = tokenizer.texts_to_sequences(df["text_clean"].tolist())
X = pad_sequences(sequences, maxlen=MAX_LEN, padding="post", truncating="post")
y = df["label_bin"].values

# ---------------- (d) SPLIT ----------------
from sklearn.model_selection import train_test_split
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y if len(np.unique(y))>1 else None)
val_ratio_of_temp = 0.17647058823529413
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_ratio_of_temp, random_state=RANDOM_STATE, stratify=y_temp if len(np.unique(y_temp))>1 else None)

print("Shapes -> train:", X_train.shape, "val:", X_val.shape, "test:", X_test.shape)
print("Label distribution (train):", np.bincount(y_train), "val:", np.bincount(y_val), "test:", np.bincount(y_test))

# compute class weights if possible
try:
    cw = class_weight.compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
    class_weights = {i: float(w) for i, w in enumerate(cw)}
except Exception:
    class_weights = None
print("Class weights:", class_weights)

# ---------------- (e) MODEL FACTORIES ----------------
def build_cnn_text(input_length: int, vocab_size: int, embedding_dim: int = 100,
                   num_filters: int = 128, kernel_size: int = 5, dropout: float = 0.5, lr: float = 1e-3):
    inp = keras.Input(shape=(input_length,))
    x = layers.Embedding(vocab_size, embedding_dim, input_length=input_length)(inp)
    x = layers.Conv1D(num_filters, kernel_size, activation="relu", padding="valid")(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=optimizers.Adam(learning_rate=lr), loss="binary_crossentropy", metrics=["accuracy"])
    return model

# ---------------- (f) TRAIN BASELINE ----------------
vocab_size = min(MAX_WORDS, len(tokenizer.word_index) + 1)
model = build_cnn_text(input_length=MAX_LEN, vocab_size=vocab_size, embedding_dim=EMBEDDING_DIM,
                       num_filters=128, kernel_size=5, dropout=0.4, lr=1e-3)

es = callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
fit_kwargs = {"class_weight": class_weights} if class_weights is not None else {}
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=50, batch_size=32,
                    callbacks=[es], verbose=1, **fit_kwargs)

# ---------------- (g) EVALUATION ----------------
y_val_prob = model.predict(X_val).ravel()
y_val_pred = (y_val_prob >= 0.5).astype(int)
y_test_prob = model.predict(X_test).ravel()
y_test_pred = (y_test_prob >= 0.5).astype(int)

print("\n=== Validation Classification Report ===")
print(classification_report(y_val, y_val_pred, digits=4))
print("Confusion matrix (val):\n", confusion_matrix(y_val, y_val_pred))
print("\n=== Test Classification Report ===")
print(classification_report(y_test, y_test_pred, digits=4))
print("Confusion matrix (test):\n", confusion_matrix(y_test, y_test_pred))

# ---------------- (h) HYPERPARAMETER TUNING (sampled) ----------------
from itertools import product
search_space = {
    "embedding_dim": [50, 100],
    "num_filters": [64, 128],
    "kernel_size": [3, 5],
    "dropout": [0.2, 0.4],
    "learning_rate": [1e-3, 5e-4],
    "batch_size": [16, 32]
}
keys = list(search_space.keys())
all_combos = list(product(*[search_space[k] for k in keys]))
random.shuffle(all_combos)
sampled = all_combos[:8]

tune_results = []
for combo in sampled:
    cfg = dict(zip(keys, combo))
    print("\nTrying config:", cfg)
    m = build_cnn_text(input_length=MAX_LEN, vocab_size=vocab_size,
                       embedding_dim=cfg["embedding_dim"], num_filters=cfg["num_filters"],
                       kernel_size=cfg["kernel_size"], dropout=cfg["dropout"], lr=cfg["learning_rate"])
    es_t = callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    fit_kwargs = {"class_weight": class_weights} if class_weights is not None else {}
    m.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=30, batch_size=cfg["batch_size"], callbacks=[es_t], verbose=0, **fit_kwargs)
    val_prob = m.predict(X_val).ravel()
    val_pred = (val_prob >= 0.5).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y_val, val_pred, average='macro', zero_division=0)
    acc = accuracy_score(y_val, val_pred)
    tune_results.append({"params": cfg, "val_macro_f1": float(f1), "val_acc": float(acc)})
    print("Val macro F1:", f1, "Val acc:", acc)

tune_df = pd.DataFrame(tune_results).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
print("\nTop tuning configs:")
print(tune_df.head())

# ---------------- (i) RETRAIN BEST & SAVE ----------------
if not tune_df.empty:
    best_cfg = tune_df.loc[0, "params"]
    print("\nBest hyperparams:", best_cfg)
    X_train_full = np.vstack([X_train, X_val])
    y_train_full = np.concatenate([y_train, y_val])
    best_model = build_cnn_text(input_length=MAX_LEN, vocab_size=vocab_size,
                                embedding_dim=best_cfg["embedding_dim"], num_filters=best_cfg["num_filters"],
                                kernel_size=best_cfg["kernel_size"], dropout=best_cfg["dropout"], lr=best_cfg["learning_rate"])
    es_final = callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
    fit_kwargs = {"class_weight": class_weights} if class_weights is not None else {}
    best_model.fit(X_train_full, y_train_full, validation_split=0.1, epochs=50, batch_size=best_cfg["batch_size"], callbacks=[es_final], verbose=1, **fit_kwargs)
    y_test_prob_best = best_model.predict(X_test).ravel()
    y_test_pred_best = (y_test_prob_best >= 0.5).astype(int)
    print("\n=== Final Test Classification Report (Best Model) ===")
    print(classification_report(y_test, y_test_pred_best, digits=4))
    print("Confusion matrix (test, best):\n", confusion_matrix(y_test, y_test_pred_best))
    best_model.save(MODEL_OUT)
    # save tokenizer
    with open("case06_tokenizer.json", "w", encoding="utf-8") as f:
        f.write(json.dumps(tokenizer.to_json()))
    tune_df.to_csv("case06_tuning_results.csv", index=False)
    print("\nArtifacts saved:", MODEL_OUT, "case06_tokenizer.json", "case06_tuning_results.csv")
else:
    print("No tuning results to retrain.")