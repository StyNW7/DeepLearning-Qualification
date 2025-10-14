import os
import sys
import math
import hashlib
import random
import logging
import gc
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction import FeatureHasher
from sklearn.utils import class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, optimizers
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


# ----------------- CONFIG -----------------


CSV_PATH = "../Dataset/Case-03-IBM Credit Card Transactions/data/card_transaction.v1.csv"
OUT_DIR = "./case3_output"
CHUNKSIZE = 200_000
TFRECORD_SHARDS = 16
RANDOM_SEED = 42
HASH_FEATURE_DIM = 1024
TEST_FRAC = 0.10
VAL_FRAC = 0.10
TARGET_COL = "Is Fraud?"
MODEL_NAME = "case3_dnn_fraud.h5"

NUMERIC_FEATURES = ["Year", "Month", "Day", "Hour", "Amount_clean", "Zip", "MCC"]
CATEGORICAL_TO_HASH = ["Merchant Name", "Merchant City", "Use Chip"]

# ------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


# ----------------- Helpers -----------------


def deterministic_key_from_id(s: str) -> float:
    h = hashlib.md5(str(s).encode("utf8")).hexdigest()
    i = int(h[:15], 16)
    return (i % 10_000_000) / 10_000_000.0


def parse_amount(s):
    try:
        if pd.isna(s):
            return 0.0
        s = str(s).replace("$", "").replace(",", "").strip()
        return float(s) if s != "" else 0.0
    except:
        return 0.0


def parse_time_to_hour(s):
    try:
        if pd.isna(s):
            return 0.0
        parts = str(s).split(":")
        if len(parts) >= 1:
            return float(int(parts[0]))
        return 0.0
    except:
        return 0.0


def map_label(s):
    if pd.isna(s):
        return 0
    st = str(s).strip().lower()
    if st in ("yes", "y", "true", "1", "fraud", "fraud?", "yes?"):
        return 1
    if st in ("no", "n", "false", "0"):
        return 0
    if "yes" in st:
        return 1
    return 0


def _float_feature(values: List[float]):
    return tf.train.Feature(float_list=tf.train.FloatList(value=list(map(float, values))))


def _int_feature(i: int):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[int(i)]))


def serialize_example(num_feats: List[float], hash_feats: List[float], label: int) -> bytes:
    feature = {
        "num": _float_feature(num_feats),
        "hash": _float_feature(hash_feats),
        "label": _int_feature(int(label))
    }
    example_proto = tf.train.Example(features=tf.train.Features(feature=feature))
    return example_proto.SerializeToString()


# ----------------- Streaming stats -----------------


def streaming_stats(csv_path: str, chunksize: int) -> Dict:
    total = 0
    pos = 0
    neg = 0
    sample_cities = {}
    logging.info("Starting streaming stats pass...")
    for i, chunk in enumerate(pd.read_csv(csv_path, chunksize=chunksize)):
        total += len(chunk)
        if TARGET_COL in chunk.columns:
            labels = chunk[TARGET_COL].map(map_label).values
            pos += int((labels == 1).sum())
            neg += int((labels == 0).sum())

        if "Merchant City" in chunk.columns:
            vc = chunk["Merchant City"].dropna().astype(str).value_counts().to_dict()
            for k, v in vc.items():
                sample_cities[k] = sample_cities.get(k, 0) + v

        logging.info(f"Streaming stats processed chunks: {i+1}, total rows so far: {total}")
        del chunk
        gc.collect()

    logging.info(f"Streaming stats done. total_rows={total}, pos={pos}, neg={neg}")
    top10 = sorted(sample_cities.items(), key=lambda x: x[1], reverse=True)[:10]
    return {"total_rows": total, "pos": pos, "neg": neg, "sample_cities_top10": top10}


# ----------------- Write TFRecords streaming -----------------


def write_tfrecords(csv_path: str, out_dir: str, chunksize: int, hash_dim: int) -> Dict[str, List[str]]:
    hasher = FeatureHasher(n_features=hash_dim, input_type="string")

    writers = {"train": [], "val": [], "test": []}
    for split in writers:
        for i in range(TFRECORD_SHARDS):
            p = os.path.join(out_dir, f"{split}-{i:03d}.tfrecord")
            writers[split].append(tf.io.TFRecordWriter(p))

    total_written = 0
    logging.info("Start writing TFRecord shards...")

    for i, chunk in enumerate(pd.read_csv(csv_path, chunksize=chunksize)):
        logging.info(f"Processing chunk {i+1}")

        chunk["Amount_clean"] = chunk.get("Amount", 0).map(parse_amount)
        chunk["Hour"] = chunk.get("Time", 0).map(parse_time_to_hour)
        chunk["Zip"] = pd.to_numeric(chunk.get("Zip", 0), errors="coerce").fillna(0.0)
        chunk["MCC"] = pd.to_numeric(chunk.get("MCC", 0), errors="coerce").fillna(0)
        chunk["label_bin"] = chunk.get(TARGET_COL, 0).map(map_label)

        for c in CATEGORICAL_TO_HASH:
            chunk[c] = chunk.get(c, "").fillna("").astype(str)

        num_cols_present = NUMERIC_FEATURES.copy()
        for c in num_cols_present:
            if c not in chunk.columns:
                chunk[c] = 0.0

        cat_lists = []
        for _, row in chunk.iterrows():
            cat_tokens = [f"{c}={row[c]}" for c in CATEGORICAL_TO_HASH]
            cat_lists.append(cat_tokens)

        hf = hasher.transform(cat_lists).toarray().astype(float)

        for local_idx, (ridx, row) in enumerate(chunk.iterrows()):
            id_str = f"{row.get('User', '')}_{i}_{ridx}"
            key = deterministic_key_from_id(id_str)
            if key < TEST_FRAC:
                split = "test"
            elif key < TEST_FRAC + VAL_FRAC:
                split = "val"
            else:
                split = "train"
            shard_idx = int(hashlib.md5(id_str.encode()).hexdigest(), 16) % TFRECORD_SHARDS

            num_vec = [float(row.get(c, 0.0)) for c in num_cols_present]
            hash_vec = hf[local_idx].tolist()
            lbl = int(row["label_bin"])

            ex = serialize_example(num_vec, hash_vec, lbl)
            writers[split][shard_idx].write(ex)
            total_written += 1

        logging.info(f"Chunk {i+1} written. total_written so far: {total_written}")
        del chunk, cat_lists, hf
        gc.collect()

    for split in writers:
        for w in writers[split]:
            w.close()

    files = {s: [os.path.join(out_dir, f"{s}-{i:03d}.tfrecord") for i in range(TFRECORD_SHARDS)] for s in writers}
    logging.info(f"TFRecord write complete. total_written={total_written}")
    return files


# ----------------- TFRecord parsing -----------------


def parse_tfrecord_fn(hash_dim: int, num_len: int):
    feature_description = {
        "num": tf.io.FixedLenFeature([num_len], tf.float32),
        "hash": tf.io.FixedLenFeature([hash_dim], tf.float32),
        "label": tf.io.FixedLenFeature([], tf.int64)
    }

    def _parse(example_proto):
        parsed = tf.io.parse_single_example(example_proto, feature_description)
        x = tf.concat([parsed["num"], parsed["hash"]], axis=0)
        y = tf.cast(parsed["label"], tf.float32)
        return x, y

    return _parse


def build_dataset(file_list: List[str], batch_size: int, hash_dim: int, num_len: int, training=True):
    ds = tf.data.TFRecordDataset(file_list, num_parallel_reads=tf.data.AUTOTUNE)
    ds = ds.map(parse_tfrecord_fn(hash_dim, num_len), num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(10_000, seed=RANDOM_SEED)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


# ----------------- Model -----------------


def build_model(input_dim: int):
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(512, activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inp, out)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")]
    )
    return model


# ----------------- Main pipeline -----------------


def main():
    logging.info("Case 3 pipeline started")

    stats = streaming_stats(CSV_PATH, CHUNKSIZE)
    logging.info(f"Streaming stats: {stats}")

    tf_files = write_tfrecords(CSV_PATH, OUT_DIR, CHUNKSIZE, HASH_FEATURE_DIM)
    train_files, val_files, test_files = tf_files["train"], tf_files["val"], tf_files["test"]

    num_len = len(NUMERIC_FEATURES)
    input_dim = num_len + HASH_FEATURE_DIM
    logging.info(f"Input dim = {input_dim}")

    train_ds = build_dataset(train_files, 1024, HASH_FEATURE_DIM, num_len, training=True)
    val_ds = build_dataset(val_files, 1024, HASH_FEATURE_DIM, num_len, training=False)
    test_ds = build_dataset(test_files, 1024, HASH_FEATURE_DIM, num_len, training=False)

    total = stats["pos"] + stats["neg"]
    w0 = total / (2 * stats["neg"]) if stats["neg"] > 0 else 1.0
    w1 = total / (2 * stats["pos"]) if stats["pos"] > 0 else 1.0
    class_weights_dict = {0: w0, 1: w1}
    logging.info(f"Computed class weights: {class_weights_dict}")

    model = build_model(input_dim)
    model.summary()

    es = callbacks.EarlyStopping(monitor="val_auc", patience=4, mode="max", restore_best_weights=True)
    ckpt_path = os.path.join(OUT_DIR, MODEL_NAME)
    ckpt = callbacks.ModelCheckpoint(ckpt_path, monitor="val_auc", mode="max", save_best_only=True)

    logging.info("Starting training...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        callbacks=[es, ckpt],
        class_weight=class_weights_dict,
        verbose=1
    )

    logging.info("Evaluating on test set...")
    y_probs, y_true = [], []
    for x_batch, y_batch in test_ds:
        p = model.predict(x_batch, verbose=0).ravel()
        y_probs.append(p)
        y_true.append(y_batch.numpy().ravel())

    y_probs = np.concatenate(y_probs)
    y_true = np.concatenate(y_true)
    y_pred = (y_probs >= 0.5).astype(int)

    logging.info("Classification report:\n" + str(classification_report(y_true, y_pred)))
    logging.info("Confusion matrix:\n" + str(confusion_matrix(y_true, y_pred)))
    try:
        auc = roc_auc_score(y_true, y_probs)
        logging.info(f"ROC AUC on test: {auc:.6f}")
    except Exception as e:
        logging.warning("Could not compute ROC AUC: " + str(e))

    logging.info(f"Model (best) saved to: {ckpt_path}")
    print("Done.")


if __name__ == "__main__":
    main()