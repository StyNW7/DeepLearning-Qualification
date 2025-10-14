import os
import sys
import math
import json
import hashlib
import argparse
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.feature_extraction import FeatureHasher
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, optimizers
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ---------------- CONFIG ----------------
CSV_PATH = "../Dataset/Case-03-IBM Credit Card Transactions/data/card_transaction.v1.csv"
OUT_DIR = "./case3_output"
CHUNKSIZE = 200_000        # adjust depending on memory; file ~2GB so chunk ~200k rows
TFRECORD_SHARDS = 32       # number of tfrecord files to distribute into (train/val/test each)
RANDOM_SEED = 42
HASH_FEATURE_DIM = 2048    # dim for hashed categorical features (power of 2 recommended)
MAX_CAT_FEATURES = 10      # number of categorical columns hashed (adjust below)
TEST_FRAC = 0.10
VAL_FRAC = 0.10
TARGET_COL = "is_fraud"    # expected target column name (0/1)
ID_COL = "transaction_id"  # expected identifier column if exists; otherwise row index used
TIMESTAMP_COL = "transaction_timestamp"  # expected timestamp col (if exists)
AMOUNT_COL = "amount"      # expected numeric amount column
CATEGORICAL_COLS = ["merchant_id", "merchant_category", "cardholder_id", "card_country", "merchant_country"]  # adapt to your CSV
NUMERIC_COLS = ["amount"]  # additional numeric columns
# ----------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# ---------------- Utilities ----------------
def deterministic_split_key(value: str) -> float:
    """Return a float in [0,1) deterministic from some string input."""
    h = hashlib.md5(value.encode("utf8")).hexdigest()
    # take first 15 hex digits -> integer
    i = int(h[:15], 16)
    return (i % 10_000_000) / 10_000_000.0

def safe_parse_timestamp(s: Any):
    try:
        return pd.to_datetime(s)
    except:
        return pd.NaT

def float_or_nan(x):
    try:
        return float(x)
    except:
        return np.nan

def _bytes_feature(value: bytes):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

def _float_feature(value: float):
    return tf.train.Feature(float_list=tf.train.FloatList(value=[value]))

def _int_feature(value: int):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))

def serialize_example(features: Dict[str, Any], label: int) -> bytes:
    feature = {}
    for k, v in features.items():
        if isinstance(v, (np.floating, float)):
            feature[k] = tf.train.Feature(float_list=tf.train.FloatList(value=[float(v)]))
        elif isinstance(v, (np.integer, int)):
            feature[k] = tf.train.Feature(int64_list=tf.train.Int64List(value=[int(v)]))
        elif isinstance(v, list) or isinstance(v, np.ndarray):
            # list of floats/ints - store as float_list
            feature[k] = tf.train.Feature(float_list=tf.train.FloatList(value=[float(x) for x in v]))
        elif isinstance(v, str):
            feature[k] = tf.train.Feature(bytes_list=tf.train.BytesList(value=[v.encode('utf8')]))
        else:
            # fallback to bytes of str
            feature[k] = tf.train.Feature(bytes_list=tf.train.BytesList(value=[str(v).encode("utf8")]))
    feature["label"] = _int_feature(int(label))
    example_proto = tf.train.Example(features=tf.train.Features(feature=feature))
    return example_proto.SerializeToString()

# ---------------- (a) STREAMING PASS: STATS & HASHER FIT ----------------
def streaming_stats_and_hasher(csv_path: str, chunksize: int, categorical_cols: List[str], hash_dim: int) -> Dict:
    hasher = FeatureHasher(n_features=hash_dim, input_type="string")
    total_rows = 0
    label_pos = 0
    label_neg = 0
    cat_sample_counts = {c: {} for c in categorical_cols}
    logging.info("Starting streaming pass to collect stats...")
    for chunk in pd.read_csv(csv_path, dtype=str, chunksize=chunksize):
        total_rows += len(chunk)
        # target counts
        if TARGET_COL in chunk.columns:
            # target may be '0'/'1' strings
            labels = chunk[TARGET_COL].map(lambda x: int(x) if str(x).strip() != "" else 0).values
            label_pos += int((labels == 1).sum())
            label_neg += int((labels == 0).sum())
        # sample category cardinality (store top values limited)
        for c in categorical_cols:
            if c in chunk.columns:
                vals = chunk[c].fillna("").astype(str)
                vc = vals.value_counts()
                for k, v in vc.items():
                    if k in cat_sample_counts[c]:
                        cat_sample_counts[c][k] += int(v)
                    else:
                        # keep only top-K via pruning if large
                        cat_sample_counts[c][k] = int(v)
                        if len(cat_sample_counts[c]) > 20000:
                            # prune smallest
                            sorted_items = sorted(cat_sample_counts[c].items(), key=lambda x: x[1], reverse=True)[:15000]
                            cat_sample_counts[c] = dict(sorted_items)
        logging.info(f"Processed rows: {total_rows:,}", end="\r")
    logging.info(f"\nFinished streaming pass. Rows: {total_rows:,}, pos: {label_pos}, neg: {label_neg}")
    class_weights = None
    if label_pos + label_neg > 0:
        # compute class weights for binary classification (0/1)
        total = label_pos + label_neg
        # weight inversely proportional to frequency
        weight_for_0 = total / (2 * label_neg) if label_neg > 0 else 1.0
        weight_for_1 = total / (2 * label_pos) if label_pos > 0 else 1.0
        class_weights = {0: weight_for_0, 1: weight_for_1}
    return {"total_rows": total_rows, "label_pos": label_pos, "label_neg": label_neg,
            "cat_sample_counts": cat_sample_counts, "class_weights": class_weights}

# ---------------- (b) WRITE TFRECORDS STREAMING ----------------
def process_chunk_to_features(df_chunk: pd.DataFrame, hasher: FeatureHasher) -> List[Tuple[Dict, int, float]]:
    rows = []
    for idx, row in df_chunk.iterrows():
        # ID for deterministic split
        id_val = str(row[ID_COL]) if ID_COL in row and pd.notna(row[ID_COL]) else str(idx)  # fallback to idx
        key = deterministic_split_key(id_val)
        # label
        label = 0
        if TARGET_COL in df_chunk.columns:
            try:
                label = int(row[TARGET_COL])
            except:
                label = 0
        # numeric features
        features = {}
        # amount
        amt = float_or_nan(row[AMOUNT_COL]) if AMOUNT_COL in row else np.nan
        if math.isnan(amt):
            amt = 0.0
        features["amount_log"] = math.log1p(amt)
        # timestamp features
        if TIMESTAMP_COL in row and pd.notna(row[TIMESTAMP_COL]):
            ts = safe_parse_timestamp(row[TIMESTAMP_COL])
            if not pd.isna(ts):
                features["hour"] = float(ts.hour)
                features["dayofweek"] = float(ts.dayofweek)
                features["is_weekend"] = float(1 if ts.dayofweek >=5 else 0)
            else:
                features["hour"] = 0.0
                features["dayofweek"] = 0.0
                features["is_weekend"] = 0.0
        else:
            features["hour"] = 0.0
            features["dayofweek"] = 0.0
            features["is_weekend"] = 0.0
        # hashed categorical vector (concatenate multiple categorical cols as strings)
        cat_strings = []
        for c in CATEGORICAL_COLS:
            if c in row:
                v = str(row[c]) if pd.notna(row[c]) else ""
                cat_strings.append(f"{c}={v}")
            else:
                cat_strings.append(f"{c}=")
        # hasher expects iterable of dicts or list of strings; we use list of strings
        hashed = hasher.transform([cat_strings]).toarray().flatten()  # large vector
        # normalize hashed vector to floats
        hashed = hashed.astype(float)
        # combine features: numeric small set + hashed vector
        # store numeric basic features under 'num' and hashed under 'hash'
        features["num"] = [features["amount_log"], features["hour"], features["dayofweek"], features["is_weekend"]]
        features["hash"] = hashed.tolist()
        rows.append((features, int(label), key))
    return rows

def write_tfrecords_from_csv(csv_path: str, out_dir: str, chunksize: int, categorical_cols: List[str], hash_dim: int):
    hasher = FeatureHasher(n_features=hash_dim, input_type="string")
    # we will create writers for train/val/test shards
    writers = {"train": [], "val": [], "test": []}
    for split in writers:
        for i in range(TFRECORD_SHARDS):
            p = os.path.join(out_dir, f"{split}-{i:03d}.tfrecord")
            writers[split].append(tf.io.TFRecordWriter(p))
    logging.info("Start writing TFRecords (this may take a while)...")
    total_written = 0
    for chunk in pd.read_csv(csv_path, dtype=str, chunksize=chunksize):
        # process chunk rows to features
        rows = process_chunk_to_features(chunk, hasher)
        for features, label, key in rows:
            # deterministic split by key into train/val/test
            if key < TEST_FRAC:
                split = "test"
                shard_idx = int(hashlib.md5(str(key).encode()).hexdigest(), 16) % TFRECORD_SHARDS
            elif key < TEST_FRAC + VAL_FRAC:
                split = "val"
                shard_idx = int(hashlib.md5(("v"+str(key)).encode()).hexdigest(), 16) % TFRECORD_SHARDS
            else:
                split = "train"
                shard_idx = int(hashlib.md5(("t"+str(key)).encode()).hexdigest(), 16) % TFRECORD_SHARDS
            # prepare flattened feature dict for TFRecord (we will store num floats and hash floats)
            feat = {}
            # numeric features as floats, single named features for simplicity
            num_list = features["num"]
            for i, v in enumerate(num_list):
                feat[f"num_{i}"] = float(v)
            # hashed vector as repeated floats under key 'hash'
            feat["hash"] = np.array(features["hash"], dtype=float)
            # Create Example: we will store 'hash' as float list and nums as float scalars
            tf_feature = {}
            for k, v in feat.items():
                if isinstance(v, np.ndarray) or isinstance(v, list):
                    tf_feature[k] = tf.train.Feature(float_list=tf.train.FloatList(value=[float(x) for x in v]))
                else:
                    tf_feature[k] = tf.train.Feature(float_list=tf.train.FloatList(value=[float(v)]))
            tf_feature["label"] = tf.train.Feature(int64_list=tf.train.Int64List(value=[int(label)]))
            example = tf.train.Example(features=tf.train.Features(feature=tf_feature))
            writers[split][shard_idx].write(example.SerializeToString())
            total_written += 1
        logging.info(f"Total written examples: {total_written:,}", end="\r")
    # close writers
    for split in writers:
        for w in writers[split]:
            w.close()
    logging.info(f"\nFinished writing TFRecords. Total records: {total_written:,}")
    # return a map of files
    files = {"train": [], "val": [], "test": []}
    for split in writers:
        for i in range(TFRECORD_SHARDS):
            files[split].append(os.path.join(out_dir, f"{split}-{i:03d}.tfrecord"))
    return files

# ---------------- (c) INPUT PIPELINE & MODEL ----------------
def parse_tfrecord_fn(hash_dim):
    # build feature description
    feature_description = {}
    # numeric features
    for i in range(4):
        feature_description[f"num_{i}"] = tf.io.FixedLenFeature([], tf.float32)
    # hashed vector as variable-length float list -> use FixedLenFeature with shape [hash_dim]
    feature_description["hash"] = tf.io.FixedLenFeature([hash_dim], tf.float32)
    feature_description["label"] = tf.io.FixedLenFeature([], tf.int64)
    def _parse(example_proto):
        parsed = tf.io.parse_single_example(example_proto, feature_description)
        num = tf.stack([parsed[f"num_{i}"] for i in range(4)], axis=0)  # shape (4,)
        h = parsed["hash"]  # shape (hash_dim,)
        # concatenate numeric + hashed into single vector
        x = tf.concat([num, h], axis=0)
        y = tf.cast(parsed["label"], tf.float32)
        return x, y
    return _parse

def build_dataset_from_tfrecords(file_pattern: List[str], batch_size: int, hash_dim: int, shuffle_buffer=10000, training=True):
    ds = tf.data.TFRecordDataset(file_pattern, num_parallel_reads=tf.data.AUTOTUNE)
    ds = ds.map(parse_tfrecord_fn(hash_dim), num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(buffer_size=shuffle_buffer, seed=RANDOM_SEED)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

def build_mlp_model(input_dim: int, hidden_layers: int=2, units: int=256, dropout: float=0.3, lr: float=1e-3):
    inp = layers.Input(shape=(input_dim,))
    x = inp
    for _ in range(hidden_layers):
        x = layers.Dense(units, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout)(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=optimizers.Adam(learning_rate=lr), loss="binary_crossentropy", metrics=[keras.metrics.AUC(name="auc"), "accuracy"])
    return model

# ---------------- (d) EVALUATION UTIL ----------------
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_fscore_support

def evaluate_model_on_dataset(model, dataset):
    y_probs = []
    y_trues = []
    for x_batch, y_batch in dataset:
        y_probs.append(model.predict(x_batch, verbose=0).ravel())
        y_trues.append(y_batch.numpy().ravel())
    y_probs = np.concatenate(y_probs)
    y_trues = np.concatenate(y_trues)
    y_pred = (y_probs >= 0.5).astype(int)
    auc = roc_auc_score(y_trues, y_probs) if len(np.unique(y_trues))>1 else float("nan")
    precision, recall, f1, _ = precision_recall_fscore_support(y_trues, y_pred, average="binary", zero_division=0)
    report = classification_report(y_trues, y_pred, zero_division=0)
    return {"auc": auc, "precision": precision, "recall": recall, "f1": f1, "report": report, "y_probs": y_probs, "y_trues": y_trues}

# ---------------- (e) MAIN: end-to-end flow + HYPERPARAM TUNING ----------------
def main():
    logging.info("Starting Case 3 pipeline")
    stats = streaming_stats_and_hasher(CSV_PATH, CHUNKSIZE, CATEGORICAL_COLS, HASH_FEATURE_DIM)
    logging.info(f"Class weights: {stats['class_weights']}")
    # write tfrecords (this will read CSV again in chunks)
    tf_files = write_tfrecords_from_csv(CSV_PATH, OUT_DIR, CHUNKSIZE, CATEGORICAL_COLS, HASH_FEATURE_DIM)
    train_files = tf_files["train"]
    val_files = tf_files["val"]
    test_files = tf_files["test"]
    # Build datasets
    # input_dim = 4 numeric + hash_dim
    input_dim = 4 + HASH_FEATURE_DIM
    # Hyperparameter search space (>=5 params)
    search_space = {
        "learning_rate": [1e-3, 5e-4],
        "hidden_layers": [1, 2],
        "units": [128, 256],
        "dropout": [0.2, 0.4],
        "batch_size": [512, 1024],
        "epochs": [10]  # keep small for search; increase for final train
    }
    # sample combos
    all_keys = list(search_space.keys())
    combos = []
    for lr in search_space["learning_rate"]:
        for hl in search_space["hidden_layers"]:
            for u in search_space["units"]:
                for d in search_space["dropout"]:
                    for bs in search_space["batch_size"]:
                        for ep in search_space["epochs"]:
                            combos.append({"learning_rate": lr, "hidden_layers": hl, "units": u, "dropout": d, "batch_size": bs, "epochs": ep})
    # limit to at most 6 tries to save time
    combos = combos[:6]
    best_score = -1.0
    best_cfg = None
    best_model_path = None
    # create dataset file lists for tf.data (as lists)
    train_ds_files = train_files
    val_ds_files = val_files
    test_ds_files = test_files
    for cfg in combos:
        logging.info(f"Training config: {cfg}")
        batch_size = cfg["batch_size"]
        train_ds = build_dataset_from_tfrecords(train_ds_files, batch_size, HASH_FEATURE_DIM, shuffle_buffer=50_000, training=True)
        val_ds = build_dataset_from_tfrecords(val_ds_files, batch_size, HASH_FEATURE_DIM, shuffle_buffer=10_000, training=False)
        model = build_mlp_model(input_dim=input_dim, hidden_layers=cfg["hidden_layers"], units=cfg["units"], dropout=cfg["dropout"], lr=cfg["learning_rate"])
        es = callbacks.EarlyStopping(monitor="val_auc", patience=3, mode="max", restore_best_weights=True)
        # compute steps_per_epoch roughly from stats: approx total_rows * 0.8 / batch_size
        approx_train_rows = int(stats["total_rows"] * (1.0 - TEST_FRAC - VAL_FRAC))
        steps_per_epoch = max(1, approx_train_rows // batch_size)
        history = model.fit(train_ds, validation_data=val_ds, epochs=cfg["epochs"], callbacks=[es], verbose=1)
        # evaluate on val
        val_eval = evaluate_model_on_dataset(model, val_ds)
        logging.info(f"Val AUC: {val_eval['auc']:.4f}, F1: {val_eval['f1']:.4f}")
        # choose by F1 or AUC
        score = val_eval["f1"]
        if score > best_score:
            best_score = score
            best_cfg = cfg
            model_path = os.path.join(OUT_DIR, f"case3_model_lr{cfg['learning_rate']}_hl{cfg['hidden_layers']}_u{cfg['units']}.h5")
            model.save(model_path)
            best_model_path = model_path
            logging.info(f"New best model saved: {model_path}")
    logging.info(f"Best cfg: {best_cfg}, best score(F1): {best_score:.4f}")
    # Retrain best on train+val with more epochs
    if best_cfg is not None:
        logging.info("Retraining best config on train+val...")
        # combine train+val tfrecord lists
        trainval_files = train_files + val_files
        batch_size = best_cfg["batch_size"]
        trainval_ds = build_dataset_from_tfrecords(trainval_files, batch_size, HASH_FEATURE_DIM, shuffle_buffer=100_000, training=True)
        test_ds = build_dataset_from_tfrecords(test_files, batch_size, HASH_FEATURE_DIM, shuffle_buffer=10_000, training=False)
        final_model = build_mlp_model(input_dim=input_dim, hidden_layers=best_cfg["hidden_layers"], units=best_cfg["units"], dropout=best_cfg["dropout"], lr=best_cfg["learning_rate"])
        es_final = callbacks.EarlyStopping(monitor="val_auc", patience=5, mode="max", restore_best_weights=True)
        final_model.fit(trainval_ds, epochs=20, callbacks=[es_final], verbose=1)
        final_model_path = os.path.join(OUT_DIR, "case3_final_model.h5")
        final_model.save(final_model_path)
        logging.info(f"Final model saved to {final_model_path}")
        # Evaluate on test
        test_eval = evaluate_model_on_dataset(final_model, test_ds)
        logging.info(f"Final Test AUC: {test_eval['auc']:.4f}, Precision: {test_eval['precision']:.4f}, Recall: {test_eval['recall']:.4f}, F1: {test_eval['f1']:.4f}")
        with open(os.path.join(OUT_DIR, "case3_test_report.txt"), "w") as f:
            f.write(f"Test AUC: {test_eval['auc']}\nPrecision: {test_eval['precision']}\nRecall: {test_eval['recall']}\nF1: {test_eval['f1']}\n\nClassification report:\n")
            f.write(test_eval["report"])
    logging.info("Pipeline finished.")

if __name__ == "__main__":
    main()