import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, optimizers, callbacks
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

# ------------------ (a) CONFIG ------------------
DATA_DIR = "../Dataset/Case-05/lfw-deepfunneled"
MATCH_TRAIN = "../Dataset/Case-05/matchpairsDevTrain.csv"
MISMATCH_TRAIN = "../Dataset/Case-05/mismatchpairsDevTrain.csv"
MATCH_TEST = "../Dataset/Case-05/matchpairsDevTest.csv"
MISMATCH_TEST = "../Dataset/Case-05/mismatchpairsDevTest.csv"
IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 20

# ------------------ (b) LOAD DATA ------------------
def load_pairs(match_csv, mismatch_csv, base_dir):
    match_df = pd.read_csv(match_csv)
    mismatch_df = pd.read_csv(mismatch_csv)

    match_pairs = []
    for _, row in match_df.iterrows():
        person = row[0]
        img1 = os.path.join(base_dir, person, f"{person}_{int(row[1]):04d}.jpg")
        img2 = os.path.join(base_dir, person, f"{person}_{int(row[2]):04d}.jpg")
        match_pairs.append((img1, img2, 1))

    mismatch_pairs = []
    for _, row in mismatch_df.iterrows():
        p1 = row[0]
        p2 = row[2]
        img1 = os.path.join(base_dir, p1, f"{p1}_{int(row[1]):04d}.jpg")
        img2 = os.path.join(base_dir, p2, f"{p2}_{int(row[3]):04d}.jpg")
        mismatch_pairs.append((img1, img2, 0))

    all_pairs = match_pairs + mismatch_pairs
    random.shuffle(all_pairs)
    return all_pairs

train_pairs = load_pairs(MATCH_TRAIN, MISMATCH_TRAIN, DATA_DIR)
test_pairs = load_pairs(MATCH_TEST, MISMATCH_TEST, DATA_DIR)
print(f"Loaded {len(train_pairs)} train pairs and {len(test_pairs)} test pairs.")

# ------------------ (c) TF.DATA PIPELINE ------------------
def preprocess_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = img / 255.0
    return img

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
    base.trainable = False  # freeze base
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
siamese_model.save("case05_siamese_lfw.h5")
embedding_model.save("case05_embedding_model.h5")

# Optional: Fine-tuning (unfreeze last layers)
embedding_model.trainable = True
for layer in embedding_model.layers[:-20]:
    layer.trainable = False
siamese_model.compile(optimizer=optimizers.Adam(1e-5), loss="binary_crossentropy", metrics=["accuracy"])
history_ft = siamese_model.fit(train_ds, validation_data=test_ds, epochs=5)
siamese_model.save("case05_siamese_lfw_finetuned.h5")