import os
import math
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Tuple, Dict, Any

# Sklearn
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.utils import class_weight

# TensorFlow / Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, optimizers, applications

# Repro
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

# --------------- (CONFIG) ---------------
DATA_DIR = "../Dataset/Case-04-Brain Tumor MRI"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE
NUM_CLASSES = 4
EPOCHS_BASELINE = 20
EPOCHS_FINETUNE = 15
MODEL_OUTPUT_DIR = "./case04_output"
os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

# --------------- (a) LOAD & PREPROCESS ---------------
# Use image_dataset_from_directory (labels from folder names)
train_val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATA_DIR,
    labels="inferred",
    label_mode="int",
    batch_size=BATCH_SIZE,
    image_size=IMG_SIZE,
    shuffle=True,
    seed=RANDOM_STATE,
)

# Build list of filepaths & labels to do deterministic split to train/val/test
file_paths = []
labels = []
class_names = sorted(os.listdir(DATA_DIR))
for idx, cls in enumerate(class_names):
    cls_dir = os.path.join(DATA_DIR, cls)
    if not os.path.isdir(cls_dir):
        continue
    for fname in os.listdir(cls_dir):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            file_paths.append(os.path.join(cls_dir, fname))
            labels.append(idx)

file_paths = np.array(file_paths)
labels = np.array(labels)
print(f"Found {len(file_paths)} images across classes: {class_names}")

# deterministic shuffle
rng = np.random.default_rng(RANDOM_STATE)
perm = rng.permutation(len(file_paths))
file_paths = file_paths[perm]
labels = labels[perm]

# split 70/15/15
n = len(file_paths)
n_test = int(0.15 * n)
n_val = int(0.15 * n)
n_train = n - n_val - n_test

train_files = file_paths[:n_train]
train_labels = labels[:n_train]
val_files = file_paths[n_train:n_train+n_val]
val_labels = labels[n_train:n_train+n_val]
test_files = file_paths[n_train+n_val:]
test_labels = labels[n_train+n_val:]

print(f"Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")

# Create tf.data.Dataset from file paths
def decode_img(contents: tf.Tensor) -> tf.Tensor:
    img = tf.image.decode_image(contents, channels=3)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img

def process_path(path, label):
    img = tf.io.read_file(path)
    img = decode_img(img)
    return img, label

def make_dataset(file_paths, labels, batch_size, training=True, augment=False):
    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(file_paths), seed=RANDOM_STATE)
    ds = ds.map(lambda x,y: process_path(x,y), num_parallel_calls=AUTOTUNE)
    if training and augment:
        ds = ds.map(augmentation, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds

# Simple augmentation function
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.08),
    layers.RandomTranslation(0.05, 0.05),
])

def augmentation(image, label):
    image = data_augmentation(image)
    return image, label

train_ds = make_dataset(train_files, train_labels, BATCH_SIZE, training=True, augment=True)
val_ds = make_dataset(val_files, val_labels, BATCH_SIZE, training=False, augment=False)
test_ds = make_dataset(test_files, test_labels, BATCH_SIZE, training=False, augment=False)

# Compute class weights to handle imbalance
cw = class_weight.compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
class_weights = {i: float(w) for i,w in enumerate(cw)}
print("Class weights:", class_weights)

# --------------- (b) BASELINE SMALL CNN ---------------
def build_baseline_cnn(input_shape=(224,224,3), num_classes=4):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
    x = layers.MaxPool2D(2)(x)
    x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

baseline_model = build_baseline_cnn(input_shape=IMG_SIZE+(3,), num_classes=NUM_CLASSES)
baseline_model.summary()

es = callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
history_baseline = baseline_model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_BASELINE, callbacks=[es], class_weight=class_weights)

# Save baseline
baseline_model.save(os.path.join(MODEL_OUTPUT_DIR, "baseline_cnn.h5"))

# --------------- (c) TRANSFER LEARNING (EfficientNetB0) ---------------
def build_transfer_model(input_shape=(224,224,3), num_classes=4, base_trainable=False, dropout_rate=0.3, lr=1e-4):
    base = applications.EfficientNetB0(include_top=False, weights='imagenet', input_shape=input_shape, pooling='avg')
    base.trainable = base_trainable
    inputs = layers.Input(shape=input_shape)
    x = inputs
    x = applications.efficientnet.preprocess_input(x * 255.0)  # model expects input preprocessed like this; note our pipeline scaled to [0,1]
    x = base(x, training=False)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=optimizers.Adam(lr), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# Build transfer model with frozen base first
transfer_model = build_transfer_model(input_shape=IMG_SIZE+(3,), num_classes=NUM_CLASSES, base_trainable=False, dropout_rate=0.3, lr=1e-4)
transfer_model.summary()

cb = [
    callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
    callbacks.ModelCheckpoint(os.path.join(MODEL_OUTPUT_DIR, "transfer_best.h5"), save_best_only=True, monitor='val_loss')
]

history_transfer = transfer_model.fit(train_ds, validation_data=val_ds, epochs=10, callbacks=cb, class_weight=class_weights)

# Optionally unfreeze some top layers and fine-tune
# Unfreeze last blocks
base = transfer_model.layers[3]  # depends on construction; safer: find base by type
for layer in transfer_model.layers:
    if isinstance(layer, keras.Model) or hasattr(layer, "name") and "efficientnet" in layer.name:
        effnet = layer
        break
else:
    effnet = None

if effnet is not None:
    # unfreeze top N layers
    effnet.trainable = True
    # Freeze all except last N layers
    fine_tune_at = int(len(effnet.layers) * 0.7)
    for i, l in enumerate(effnet.layers):
        l.trainable = True if i >= fine_tune_at else False
    transfer_model.compile(optimizer=optimizers.Adam(1e-5), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    history_finetune = transfer_model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINETUNE, callbacks=cb, class_weight=class_weights)

transfer_model.save(os.path.join(MODEL_OUTPUT_DIR, "transfer_final.h5"))

# --------------- (d) EVALUATION ---------------
def evaluate_and_report(model, dataset, true_labels_array=None):
    preds = []
    trues = []
    for x_batch, y_batch in dataset:
        p = model.predict(x_batch, verbose=0)
        preds.append(np.argmax(p, axis=1))
        trues.append(y_batch.numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    report = classification_report(trues, preds, target_names=class_names, digits=4)
    cm = confusion_matrix(trues, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(trues, preds, average='macro', zero_division=0)
    acc = (preds == trues).mean()
    return {"report": report, "confusion_matrix": cm, "precision": prec, "recall": rec, "f1": f1, "accuracy": acc}

print("\n=== Baseline Evaluation on Test ===")
baseline_eval = evaluate_and_report(baseline_model, test_ds)
print(baseline_eval["report"])
print("Confusion matrix:\n", baseline_eval["confusion_matrix"])
print("Metrics:", {k: float(v) for k,v in baseline_eval.items() if k in ("precision","recall","f1","accuracy")})

print("\n=== Transfer Model Evaluation on Test ===")
transfer_eval = evaluate_and_report(transfer_model, test_ds)
print(transfer_eval["report"])
print("Confusion matrix:\n", transfer_eval["confusion_matrix"])
print("Metrics:", {k: float(v) for k,v in transfer_eval.items() if k in ("precision","recall","f1","accuracy")})

# Save evaluation reports
with open(os.path.join(MODEL_OUTPUT_DIR, "baseline_test_report.txt"), "w") as f:
    f.write(baseline_eval["report"])
with open(os.path.join(MODEL_OUTPUT_DIR, "transfer_test_report.txt"), "w") as f:
    f.write(transfer_eval["report"])
np.save(os.path.join(MODEL_OUTPUT_DIR, "confusion_baseline.npy"), baseline_eval["confusion_matrix"])
np.save(os.path.join(MODEL_OUTPUT_DIR, "confusion_transfer.npy"), transfer_eval["confusion_matrix"])

# --------------- (e) HYPERPARAMETER TUNING (≥5 PARAM) ---------------
# We'll try a small manual grid for 5+ parameters: learning_rate, dropout_rate, batch_size, base_trainable (fine-tune), augmentation_on/off
search_space = {
    "learning_rate": [1e-3, 1e-4],
    "dropout_rate": [0.2, 0.4],
    "batch_size": [16, 32],
    "base_trainable": [False, True],
    "augment": [True, False]
}
# Create combos
from itertools import product
keys = list(search_space.keys())
combos = list(product(*[search_space[k] for k in keys]))
# To limit runtime, sample at most 6 combos deterministically
combos = combos[:6]
tuning_results = []
for combo in combos:
    params = dict(zip(keys, combo))
    print("\nTuning with params:", params)
    # rebuild datasets based on batch_size and augmentation flag
    bs = params["batch_size"]
    train_ds_t = make_dataset(train_files, train_labels, bs, training=True, augment=params["augment"])
    val_ds_t = make_dataset(val_files, val_labels, bs, training=False, augment=False)
    model_t = build_transfer_model(input_shape=IMG_SIZE+(3,), num_classes=NUM_CLASSES, base_trainable=params["base_trainable"], dropout_rate=params["dropout_rate"], lr=params["learning_rate"])
    es_t = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    history = model_t.fit(train_ds_t, validation_data=val_ds_t, epochs=8, callbacks=[es_t], class_weight=class_weights, verbose=1)
    eval_t = evaluate_and_report(model_t, val_ds_t)
    score = eval_t["f1"]
    tuning_results.append({"params": params, "val_f1": float(score), "val_accuracy": float(eval_t["accuracy"])})
    print("Val f1:", score, "Val acc:", eval_t["accuracy"])
# Summarize top config
tuning_df = pd.DataFrame(tuning_results).sort_values("val_f1", ascending=False).reset_index(drop=True)
print("\nTop tuning results:")
print(tuning_df.head())

# Save tuning results
tuning_df.to_csv(os.path.join(MODEL_OUTPUT_DIR, "case04_tuning_results.csv"), index=False)

print("\nAll done. Models and reports saved in", MODEL_OUTPUT_DIR)