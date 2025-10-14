import pandas as pd

# Ganti path sesuai lokasi dataset-mu
CSV_PATH = "../Dataset/Case-03-IBM Credit Card Transactions/data/card_transaction.v1.csv"

# Baca hanya 5 baris pertama agar cepat dan ringan
df = pd.read_csv(CSV_PATH, nrows=5)

print("=== Preview 5 Baris Pertama ===")
print(df.head())

print("\n=== Info Kolom & Tipe Data ===")
print(df.info())

print("\n=== Daftar Kolom ===")
print(list(df.columns))

print("\n=== Nilai unik di tiap kolom (cuplikan) ===")
for col in df.columns:
    try:
        unique_vals = df[col].dropna().unique()
        print(f"{col}: {unique_vals[:5]}")  # tampilkan 5 nilai unik pertama
    except Exception as e:
        print(f"{col}: <error membaca nilai unik> ({e})")