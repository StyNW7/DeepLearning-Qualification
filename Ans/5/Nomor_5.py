import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, optimizers, callbacks
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


# ------------------ (a) CONFIG ------------------


RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

DATA_DIR = "../Dataset/Case-05/lfw-deepfunneled/lfw-deepfunneled"
MATCH_TRAIN = "../Dataset/Case-05/matchpairsDevTrain.csv"
MISMATCH_TRAIN = "../Dataset/Case-05/mismatchpairsDevTrain.csv"
MATCH_TEST = "../Dataset/Case-05/matchpairsDevTest.csv"
MISMATCH_TEST = "../Dataset/Case-05/mismatchpairsDevTest.csv"
IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 20


# ------------------ (b) LOAD DATA ------------------


def safe_path(*parts):
    return os.path.join(*parts).replace("\\", "/")

def load_pairs(match_csv, mismatch_csv, base_dir):
    match_df = pd.read_csv(match_csv)
    mismatch_df = pd.read_csv(mismatch_csv)

    pairs = []
    missing_count = 0

    for _, row in match_df.iterrows():
        person = row.iloc[0]
        img1 = safe_path(base_dir, person, f"{person}_{int(row.iloc[1]):04d}.jpg")
        img2 = safe_path(base_dir, person, f"{person}_{int(row.iloc[2]):04d}.jpg")
        if os.path.exists(img1) and os.path.exists(img2):
            pairs.append((img1, img2, 1))
        else:
            missing_count += 1

    for _, row in mismatch_df.iterrows():
        p1 = row.iloc[0]
        p2 = row.iloc[2]
        img1 = safe_path(base_dir, p1, f"{p1}_{int(row.iloc[1]):04d}.jpg")
        img2 = safe_path(base_dir, p2, f"{p2}_{int(row.iloc[3]):04d}.jpg")
        if os.path.exists(img1) and os.path.exists(img2):
            pairs.append((img1, img2, 0))
        else:
            missing_count += 1

    random.shuffle(pairs)
    print(f"Loaded {len(pairs)} valid pairs (skipped {missing_count} missing).")
    return pairs

train_pairs = load_pairs(MATCH_TRAIN, MISMATCH_TRAIN, DATA_DIR)
test_pairs = load_pairs(MATCH_TEST, MISMATCH_TEST, DATA_DIR)
print(f"Total train pairs: {len(train_pairs)} | test pairs: {len(test_pairs)}")


# ------------------ (c) TF.DATA PIPELINE ------------------


def preprocess_image(path):
    try:
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, IMG_SIZE)
        img = img / 255.0
        return img
    except tf.errors.NotFoundError:
        return tf.zeros((*IMG_SIZE, 3))

def make_dataset(pairs, batch_size=32):
    path1 = [p[0] for p in pairs]
    path2 = [p[1] for p in pairs]
    labels = [p[2] for p in pairs]

    ds1 = tf.data.Dataset.from_tensor_slices(path1).map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds2 = tf.data.Dataset.from_tensor_slices(path2).map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    lbl = tf.data.Dataset.from_tensor_slices(tf.cast(labels, tf.float32))

    ds = tf.data.Dataset.zip(((ds1, ds2), lbl))
    ds = ds.shuffle(1024, seed=RANDOM_STATE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = make_dataset(train_pairs, BATCH_SIZE)
test_ds = make_dataset(test_pairs, BATCH_SIZE)


# ------------------ (d) SIAMESE NETWORK MODEL ------------------


def build_embedding_model(input_shape=(160, 160, 3)):
    base = keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=input_shape, pooling="avg"
    )
    base.trainable = False
    inputs = keras.Input(shape=input_shape)
    x = base(inputs, training=False)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1))(x)
    return keras.Model(inputs, outputs, name="EmbeddingModel")

embedding_model = build_embedding_model()

def build_siamese_network(embedding_model, input_shape=(160,160,3)):
    input_a = keras.Input(shape=input_shape)
    input_b = keras.Input(shape=input_shape)

    feat_a = embedding_model(input_a)
    feat_b = embedding_model(input_b)

    distance = layers.Lambda(lambda x: tf.abs(x[0] - x[1]))([feat_a, feat_b])
    x = layers.Dense(128, activation="relu")(distance)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation="relu")(x)
    output = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model([input_a, input_b], output, name="SiameseNet")
    return model

siamese_model = build_siamese_network(embedding_model)
siamese_model.compile(optimizer=optimizers.Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])
siamese_model.summary()


# ------------------ (e) TRAINING ------------------


es = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
history = siamese_model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS,
    callbacks=[es],
    verbose=1
)


# ------------------ (f) EVALUATION ------------------


y_true = []
y_pred = []
for (x1, x2), y in test_ds:
    pred = siamese_model.predict([x1, x2], verbose=0)
    y_true.extend(y.numpy())
    y_pred.extend(pred.ravel())

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_label = (y_pred >= 0.5).astype(int)

print("\n=== Classification Report (Face Verification) ===")
print(classification_report(y_true, y_label, digits=4))
print("ROC-AUC:", roc_auc_score(y_true, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_true, y_label))


# ------------------ (g) SAVE ------------------


siamese_model.save("case05_siamese_lfw_fixed.h5")
embedding_model.save("case05_embedding_model_fixed.h5")


embedding_model.trainable = True
for layer in embedding_model.layers[:-20]:
    layer.trainable = False
siamese_model.compile(optimizer=optimizers.Adam(1e-5), loss="binary_crossentropy", metrics=["accuracy"])
history_ft = siamese_model.fit(train_ds, validation_data=test_ds, epochs=5)
siamese_model.save("case05_siamese_lfw_finetuned_fixed.h5")

print("\nTraining & fine-tuning complete. Models saved.")