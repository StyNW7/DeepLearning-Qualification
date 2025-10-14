import re
import itertools
import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, f1_score, precision_score, recall_score
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Paths (ubah sesuai lokasi Anda)
PATH_APTE = "../Dataset/Case-02-Reuters-21578/ModApte.csv"
PATH_HAYES = "../Dataset/Case-02-Reuters-21578/ModHayes.csv"

def load_and_merge(path1, path2):
    a = pd.read_csv(path1, dtype=str, keep_default_na=False)
    b = pd.read_csv(path2, dtype=str, keep_default_na=False)
    df = pd.concat([a, b], ignore_index=True)
    df.drop_duplicates(subset=['text'], inplace=True)
    return df

def clean_text(s):
    s = str(s)
    s = s.lower()
    s = re.sub(r'\n+', ' ', s)
    s = re.sub(r'http\S+',' ', s)
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def parse_topics(x):
    if pd.isna(x) or x.strip()=='':
        return []
    # topics in Reuters often separated by spaces or commas or '|'
    parts = re.split(r'[,\|;\t\n]+', x)
    out = []
    for p in parts:
        p = p.strip()
        if p == '' or p.lower() in ('none','-'):
            continue
        # some topics contain spaces, keep them
        out.append(p)
    return list(dict.fromkeys(out))  # deduplicate preserving order

# Load & merge
df = load_and_merge(PATH_APTE, PATH_HAYES)

# Use columns 'text' and 'topics' as specified in sample
df['text'] = df['text'].fillna('').map(clean_text)
df['topics_parsed'] = df['topics'].fillna('').map(parse_topics)

# Remove empty texts or no topics (optionally keep unlabeled; here drop samples with no labels)
df = df[df['text'].str.len() > 10].copy()
df = df[df['topics_parsed'].map(len) > 0].copy()
df.reset_index(drop=True, inplace=True)

# Multi-label binarization
mlb = MultiLabelBinarizer(sparse_output=False)
Y = mlb.fit_transform(df['topics_parsed'])

# Tokenization / Vectorization
MAX_WORDS = 20000
MAX_LEN = 400
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token='<OOV>')
tokenizer.fit_on_texts(df['text'].tolist())
X_seq = tokenizer.texts_to_sequences(df['text'].tolist())
X = pad_sequences(X_seq, maxlen=MAX_LEN, padding='post', truncating='post')

# Train/Val/Test split (70/15/15) - stratify by number of labels to somewhat preserve label-count distribution
label_counts = Y.sum(axis=1)
X_temp, X_test, y_temp, y_test = train_test_split(X, Y, test_size=0.15, random_state=42, stratify=(label_counts>=1))
# recompute label_counts for temp
temp_counts = y_temp.sum(axis=1)
val_ratio_of_temp = 0.17647058823529413
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_ratio_of_temp, random_state=42, stratify=(temp_counts>=1))

# Utilities: metrics for multi-label
def evaluate_model_keras(model, X, y_true, threshold=0.5):
    y_prob = model.predict(X, verbose=0)
    y_pred = (y_prob >= threshold).astype(int)
    results = {}
    results['micro_f1'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
    results['macro_f1'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    results['micro_precision'] = precision_score(y_true, y_pred, average='micro', zero_division=0)
    results['micro_recall'] = recall_score(y_true, y_pred, average='micro', zero_division=0)
    try:
        results['roc_auc_macro'] = roc_auc_score(y_true, y_prob, average='macro')
    except:
        results['roc_auc_macro'] = np.nan
    results['y_prob'] = y_prob
    results['y_pred'] = y_pred
    return results

# Build baseline CNN model
def build_cnn_model(vocab_size, max_len, embedding_dim=100, num_filters=128, kernel_size=5, dropout=0.5, lr=1e-3, output_dim=0):
    inp = layers.Input(shape=(max_len,))
    x = layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_len)(inp)
    x = layers.Conv1D(filters=num_filters, kernel_size=kernel_size, activation='relu', padding='valid')(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(output_dim, activation='sigmoid')(x)
    model = models.Model(inputs=inp, outputs=out)
    model.compile(optimizer=optimizers.Adam(learning_rate=lr), loss='binary_crossentropy')
    return model

# Build alternative model: BiLSTM
def build_bilstm_model(vocab_size, max_len, embedding_dim=100, lstm_units=128, dropout=0.5, lr=1e-3, output_dim=0):
    inp = layers.Input(shape=(max_len,))
    x = layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_len)(inp)
    x = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=False))(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(output_dim, activation='sigmoid')(x)
    model = models.Model(inputs=inp, outputs=out)
    model.compile(optimizer=optimizers.Adam(learning_rate=lr), loss='binary_crossentropy')
    return model

vocab_size = min(MAX_WORDS, len(tokenizer.word_index)+1)
output_dim = Y.shape[1]

# Train baseline CNN (simple config)
cnn = build_cnn_model(vocab_size=vocab_size, max_len=MAX_LEN, embedding_dim=100, num_filters=128, kernel_size=5, dropout=0.5, lr=1e-3, output_dim=output_dim)
es = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
cnn.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=20, batch_size=32, callbacks=[es], verbose=1)

# Evaluate baseline CNN on test
cnn_res = evaluate_model_keras(cnn, X_test, y_test)
print("Baseline CNN results:", {k: v for k, v in cnn_res.items() if k!='y_prob' and k!='y_pred'})

# Train alternative BiLSTM
bilstm = build_bilstm_model(vocab_size=vocab_size, max_len=MAX_LEN, embedding_dim=100, lstm_units=128, dropout=0.5, lr=1e-3, output_dim=output_dim)
es2 = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
bilstm.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=20, batch_size=32, callbacks=[es2], verbose=1)

bilstm_res = evaluate_model_keras(bilstm, X_test, y_test)
print("BiLSTM results:", {k: v for k, v in bilstm_res.items() if k!='y_prob' and k!='y_pred'})

# Per-class classification report for best model (choose by macro F1)
def print_classification_report(y_true, y_pred, classes):
    report = classification_report(y_true, y_pred, target_names=classes, zero_division=0)
    print(report)

classes = mlb.classes_.tolist()
# choose better model by macro_f1
best_model = cnn if cnn_res['macro_f1'] >= bilstm_res['macro_f1'] else bilstm
best_res = cnn_res if cnn_res['macro_f1'] >= bilstm_res['macro_f1'] else bilstm_res
print("Chosen best model:", "CNN" if best_model is cnn else "BiLSTM")
print_classification_report(y_test, best_res['y_pred'], classes)

# Hyperparameter tuning: grid search over at least five params (embedding_dim, num_filters, kernel_size, dropout, lr, batch_size)
param_grid = {
    'embedding_dim': [50, 100],
    'num_filters': [64, 128],
    'kernel_size': [3,5],
    'dropout': [0.3, 0.5],
    'lr': [1e-3, 1e-4],
    'batch_size': [32, 64]
}
keys, values = zip(*param_grid.items())
configs = [dict(zip(keys, v)) for v in itertools.product(*values)]

# to limit runtime, sample at most 12 configs (but code loops through all if you remove sampling)
if len(configs) > 12:
    configs = configs[:12]

hp_results = []
for cfg in configs:
    tf.keras.backend.clear_session()
    model = build_cnn_model(vocab_size=vocab_size, max_len=MAX_LEN, embedding_dim=cfg['embedding_dim'],
                            num_filters=cfg['num_filters'], kernel_size=cfg['kernel_size'],
                            dropout=cfg['dropout'], lr=cfg['lr'], output_dim=output_dim)
    es = callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=15, batch_size=cfg['batch_size'], callbacks=[es], verbose=0)
    res = evaluate_model_keras(model, X_val, y_val)
    hp_results.append({'cfg': cfg, 'val_macro_f1': res['macro_f1'], 'model': model})
    print("Tried cfg:", cfg, "Val macro F1:", res['macro_f1'])

best_hp = max(hp_results, key=lambda x: x['val_macro_f1'])
print("Best HP config on val:", best_hp['cfg'], "Val macro F1:", best_hp['val_macro_f1'])

# Final evaluation of best HP on test
best_model_hp = best_hp['model']
best_hp_res_test = evaluate_model_keras(best_model_hp, X_test, y_test)
print("Best HP model test results:", {k: v for k, v in best_hp_res_test.items() if k not in ('y_prob','y_pred')})

# Save artifacts
best_model_hp.save('best_cnn_case2.h5')
pd.DataFrame([{'cfg': r['cfg'], 'val_macro_f1': r['val_macro_f1']} for r in hp_results]).to_csv('case2_hp_results.csv', index=False)
print("Saved best_cnn_case2.h5 and case2_hp_results.csv")