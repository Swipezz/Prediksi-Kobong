
import pandas as pd
import numpy as np
import warnings
import pickle

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

# =====================================================================
# 0. KONFIGURASI
# =====================================================================

print("=" * 70)
print("MEMULAI DATA PREPARATION")
print("=" * 70)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "dataset_gabungan.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# =====================================================================
# 1. LOAD DATASET GABUNGAN
# =====================================================================

print("\n1. MEMBACA DATASET GABUNGAN")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {DATA_PATH}\n"
        "Pastikan dataset_gabungan.csv tersedia."
    )

df = pd.read_csv(DATA_PATH)

print(f"Lokasi dataset : {DATA_PATH}")
print(f"Jumlah baris   : {len(df):,}")
print(f"Jumlah kolom   : {len(df.columns)}")

if df.empty:
    raise ValueError("Dataset kosong.")

# =====================================================================
# 2. VALIDASI KOLOM
# =====================================================================

print("\n2. VALIDASI DATASET")

required_columns = [
    "latitude",
    "longitude",
    "date",
    "precipitation_sum",
    "temperature_2m_max",
    "et0_fao_evapotranspiration",
    "relative_humidity_2m_min",
    "wind_speed_10m_max",
    "vapour_pressure_deficit_max",
    "soil_moisture_0_to_7cm_mean",
    "soil_moisture_7_to_28cm_mean",
    "is_hotspot"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Kolom berikut tidak ditemukan: {missing_columns}"
    )

target_col = "is_hotspot"

feature_cols = [
    "latitude",
    "longitude",
    "precipitation_sum",
    "temperature_2m_max",
    "et0_fao_evapotranspiration",
    "relative_humidity_2m_min",
    "wind_speed_10m_max",
    "vapour_pressure_deficit_max",
    "soil_moisture_0_to_7cm_mean",
    "soil_moisture_7_to_28cm_mean"
]

# =====================================================================
# 3. DATA CLEANING
# =====================================================================

print("\n3. DATA CLEANING")

# Konversi tanggal
df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

# Konversi fitur dan target menjadi numerik
numeric_cols = feature_cols + [target_col]

for col in numeric_cols:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# Hapus baris tanpa tanggal atau target
before_cleaning = len(df)

df = df.dropna(
    subset=["date", target_col]
).copy()

# Target harus berupa 0 atau 1
df = df[
    df[target_col].isin([0, 1])
].copy()

df[target_col] = df[target_col].astype(int)

# Hapus duplikasi berdasarkan lokasi dan tanggal
df = df.drop_duplicates(
    subset=[
        "latitude",
        "longitude",
        "date"
    ]
)

# Hapus data dengan koordinat tidak valid
df = df.dropna(
    subset=["latitude", "longitude"]
).copy()

# Mengurutkan berdasarkan waktu dan lokasi
df = df.sort_values(
    by=[
        "date",
        "latitude",
        "longitude"
    ]
).reset_index(drop=True)

print(f"Data sebelum cleaning : {before_cleaning:,}")
print(f"Data setelah cleaning  : {len(df):,}")
print(f"Data terhapus          : {before_cleaning - len(df):,}")

if df.empty:
    raise ValueError("Tidak ada data tersisa setelah cleaning.")

# =====================================================================
# 4. PEMERIKSAAN DISTRIBUSI TARGET
# =====================================================================

print("\n4. DISTRIBUSI TARGET SEBELUM SPLITTING")

target_distribution = (
    df[target_col]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

print(f"Aman       : {target_distribution[0]:,}")
print(f"Hotspot    : {target_distribution[1]:,}")

print("\nPersentase kelas:")

print(
    (
        df[target_col]
        .value_counts(normalize=True)
        .reindex([0, 1], fill_value=0)
        * 100
    ).round(4)
)

if target_distribution[1] == 0:
    raise ValueError(
        "Dataset tidak memiliki data hotspot."
    )


# =====================================================================
# 5. TIME-BASED DATA SPLITTING
# =====================================================================

print("\n5. MEMBAGI DATA SECARA KRONOLOGIS")

# Minimal jumlah hotspot pada setiap dataset.
# Tujuannya agar evaluasi setiap split memiliki kelas positif.
MIN_POSITIVES_PER_SPLIT = 10

# Mengelompokkan data berdasarkan tanggal.
# Satu tanggal tidak boleh masuk ke lebih dari satu split.
daily_stats = (
    df.groupby("date")[target_col]
    .agg(
        total="size",
        positives="sum"
    )
    .sort_index()
)

unique_dates = daily_stats.index.to_numpy()
daily_rows = daily_stats["total"].to_numpy()
daily_positives = daily_stats["positives"].to_numpy()

n_dates = len(unique_dates)

if n_dates < 3:
    raise ValueError(
        "Jumlah tanggal unik terlalu sedikit untuk splitting."
    )

# Cumulative sum untuk mempercepat pencarian batas split.
cumulative_rows = np.concatenate([
    [0],
    np.cumsum(daily_rows)
])

cumulative_positives = np.concatenate([
    [0],
    np.cumsum(daily_positives)
])

total_rows = cumulative_rows[-1]
total_positives = cumulative_positives[-1]

if total_positives < MIN_POSITIVES_PER_SPLIT * 3:
    raise ValueError(
        "Jumlah hotspot tidak mencukupi untuk Train, "
        "Validation, dan Test dengan batas minimal "
        f"{MIN_POSITIVES_PER_SPLIT} hotspot per split. "
        f"Total hotspot: {total_positives}"
    )

# Target proporsi berdasarkan jumlah tanggal dan jumlah baris.
target_ratios = np.array([
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO
])

best_score = float("inf")
best_split = None

# Mencari dua batas tanggal yang:
# 1. Tetap kronologis.
# 2. Memiliki minimal hotspot pada setiap split.
# 3. Mendekati proporsi Train/Validation/Test.
for train_end_idx in range(1, n_dates - 1):

    for val_end_idx in range(
        train_end_idx + 1,
        n_dates
    ):

        train_positive = (
            cumulative_positives[train_end_idx]
        )

        val_positive = (
            cumulative_positives[val_end_idx]
            - cumulative_positives[train_end_idx]
        )

        test_positive = (
            cumulative_positives[n_dates]
            - cumulative_positives[val_end_idx]
        )

        # Setiap split wajib memiliki hotspot.
        if (
            train_positive < MIN_POSITIVES_PER_SPLIT
            or val_positive < MIN_POSITIVES_PER_SPLIT
            or test_positive < MIN_POSITIVES_PER_SPLIT
        ):
            continue

        # Jumlah baris pada setiap split.
        train_rows = cumulative_rows[train_end_idx]

        val_rows = (
            cumulative_rows[val_end_idx]
            - cumulative_rows[train_end_idx]
        )

        test_rows = (
            cumulative_rows[n_dates]
            - cumulative_rows[val_end_idx]
        )

        # Proporsi berdasarkan jumlah tanggal.
        date_ratios = np.array([
            train_end_idx,
            val_end_idx - train_end_idx,
            n_dates - val_end_idx
        ]) / n_dates

        # Proporsi berdasarkan jumlah baris.
        row_ratios = np.array([
            train_rows,
            val_rows,
            test_rows
        ]) / total_rows

        # Memilih pembagian yang paling mendekati
        # proporsi 70:15:15.
        date_error = np.abs(
            date_ratios - target_ratios
        ).sum()

        row_error = np.abs(
            row_ratios - target_ratios
        ).sum()

        score = date_error + row_error

        if score < best_score:
            best_score = score
            best_split = (
                train_end_idx,
                val_end_idx
            )

# Tidak memaksakan pembagian jika tidak ada
# batas tanggal yang memenuhi syarat.
if best_split is None:
    raise ValueError(
        "Tidak ditemukan pembagian kronologis yang "
        "memiliki minimal "
        f"{MIN_POSITIVES_PER_SPLIT} hotspot pada setiap split.\n"
        "Periksa distribusi tanggal hotspot pada dataset. "
        "Jangan memindahkan baris secara acak ke Test."
    )

train_end_idx, val_end_idx = best_split

# Menentukan tanggal akhir setiap split.
train_end_date = unique_dates[train_end_idx - 1]
val_end_date = unique_dates[val_end_idx - 1]

# Membagi berdasarkan tanggal.
train_mask = df["date"] <= train_end_date

val_mask = (
    (df["date"] > train_end_date)
    & (df["date"] <= val_end_date)
)

test_mask = df["date"] > val_end_date

df_train = df.loc[train_mask].copy()
df_val = df.loc[val_mask].copy()
df_test = df.loc[test_mask].copy()

# Memisahkan fitur dan target.
X_train = df_train[feature_cols].reset_index(drop=True)
y_train = df_train[target_col].reset_index(drop=True)

X_val = df_val[feature_cols].reset_index(drop=True)
y_val = df_val[target_col].reset_index(drop=True)

X_test = df_test[feature_cols].reset_index(drop=True)
y_test = df_test[target_col].reset_index(drop=True)

# Memastikan dataset tidak kosong.
if X_train.empty or X_val.empty or X_test.empty:
    raise ValueError(
        "Salah satu dataset hasil splitting kosong."
    )

# Memastikan tanggal tidak tumpang tindih.
train_dates = set(df_train["date"])
val_dates = set(df_val["date"])
test_dates = set(df_test["date"])

assert train_dates.isdisjoint(val_dates)
assert train_dates.isdisjoint(test_dates)
assert val_dates.isdisjoint(test_dates)

# Memastikan urutan waktu benar.
assert df_train["date"].max() < df_val["date"].min()
assert df_val["date"].max() < df_test["date"].min()

print("\nPembagian kronologis berhasil ditemukan.")

print(f"Jumlah tanggal       : {n_dates:,}")
print(f"Total baris          : {total_rows:,}")
print(f"Total hotspot        : {total_positives:,}")

print("\nBatas tanggal:")
print(f"Train berakhir       : {pd.Timestamp(train_end_date).date()}")
print(f"Validation berakhir  : {pd.Timestamp(val_end_date).date()}")
print(f"Test dimulai         : {df_test['date'].min().date()}")

print("\nDistribusi hotspot:")
print(f"Train                : {int(y_train.sum()):,}")
print(f"Validation           : {int(y_val.sum()):,}")
print(f"Test                 : {int(y_test.sum()):,}")

print("\nProporsi jumlah baris:")
print(f"Train                : {len(df_train) / total_rows * 100:.2f}%")
print(f"Validation           : {len(df_val) / total_rows * 100:.2f}%")
print(f"Test                 : {len(df_test) / total_rows * 100:.2f}%")


# =====================================================================
# 6. DIAGNOSTIK DISTRIBUSI SETIAP SPLIT
# =====================================================================

print("\n6. RINGKASAN TIME-BASED SPLITTING")

def print_split_summary(name, split_df):
    counts = (
        split_df[target_col]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    total = len(split_df)

    hotspot_percentage = (
        counts[1] / total * 100
        if total > 0
        else 0
    )

    print(f"\n{name}")
    print("-" * 45)
    print(f"Total data       : {total:,}")
    print(f"Aman             : {counts[0]:,}")
    print(f"Hotspot          : {counts[1]:,}")
    print(f"Persentase hotspot: {hotspot_percentage:.4f}%")
    print(
        f"Rentang tanggal  : "
        f"{split_df['date'].min().date()} "
        f"sampai {split_df['date'].max().date()}"
    )

print_split_summary("TRAIN", df_train)
print_split_summary("VALIDATION", df_val)
print_split_summary("TEST", df_test)

print("\nJumlah tanggal unik:")
print(f"Train      : {len(train_dates):,}")
print(f"Validation : {len(val_dates):,}")
print(f"Test       : {len(test_dates):,}")

# Peringatan jika tidak ada hotspot pada split
for name, split_df in [
    ("Train", df_train),
    ("Validation", df_val),
    ("Test", df_test)
]:
    positive_count = int(
        split_df[target_col].sum()
    )

    if positive_count == 0:
        print(
            f"\nPERINGATAN: {name} tidak memiliki "
            "data hotspot."
        )

# =====================================================================
# 7. MISSING VALUE IMPUTATION
# =====================================================================

print("\n7. MISSING VALUE IMPUTATION")

print("\nMissing values sebelum imputasi:")

print(
    pd.DataFrame({
        "Train": X_train.isna().sum(),
        "Validation": X_val.isna().sum(),
        "Test": X_test.isna().sum()
    })
)

# Median dihitung hanya dari training data
train_medians = X_train.median()

# Jika suatu fitur seluruhnya kosong di Train,
# median tidak dapat digunakan untuk imputasi.
if train_medians.isna().any():
    invalid_features = train_medians[
        train_medians.isna()
    ].index.tolist()

    raise ValueError(
        "Fitur berikut seluruhnya kosong pada Train: "
        f"{invalid_features}"
    )

# Imputasi ketiga dataset dengan median Train
X_train = X_train.fillna(train_medians)
X_val = X_val.fillna(train_medians)
X_test = X_test.fillna(train_medians)

print("\nMissing values setelah imputasi:")

print(
    pd.DataFrame({
        "Train": X_train.isna().sum(),
        "Validation": X_val.isna().sum(),
        "Test": X_test.isna().sum()
    })
)

print("\nImputasi berhasil.")

# =====================================================================
# 8. STANDARDISASI DATA
# =====================================================================

print("\n8. STANDARDISASI DATA")

scaler = StandardScaler()

# Fit hanya pada Train
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=feature_cols
)

# Validation dan Test hanya menggunakan transform
X_val_scaled = pd.DataFrame(
    scaler.transform(X_val),
    columns=feature_cols
)

X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=feature_cols
)

print("Standardisasi berhasil.")
print("Scaler hanya di-fit menggunakan data Train.")

# =====================================================================
# 9. DATA BALANCING MENGGUNAKAN SMOTE
# =====================================================================

print("\n9. DATA BALANCING MENGGUNAKAN SMOTE")

print("\nDistribusi kelas Train sebelum SMOTE:")

print(
    y_train.value_counts()
    .reindex([0, 1], fill_value=0)
)

if y_train.nunique() < 2:
    raise ValueError(
        "Data Train hanya memiliki satu kelas. "
        "SMOTE membutuhkan minimal dua kelas."
    )

minority_count = int(
    y_train.value_counts().min()
)

if minority_count < 2:
    raise ValueError(
        "Jumlah kelas minoritas kurang dari 2. "
        "SMOTE tidak dapat diterapkan."
    )

k_neighbors = min(
    5,
    minority_count - 1
)

print(f"\nSMOTE k_neighbors: {k_neighbors}")

smote = SMOTE(
    random_state=RANDOM_STATE,
    k_neighbors=k_neighbors
)

X_train_balanced, y_train_balanced = (
    smote.fit_resample(
        X_train_scaled,
        y_train
    )
)

# Memastikan tipe data
X_train_balanced = pd.DataFrame(
    X_train_balanced,
    columns=feature_cols
)

y_train_balanced = pd.Series(
    y_train_balanced,
    name=target_col
).astype(int)

print("\nDistribusi kelas Train setelah SMOTE:")

print(
    y_train_balanced.value_counts()
    .reindex([0, 1], fill_value=0)
)

print("\nValidation dan Test tidak menggunakan SMOTE.")

# =====================================================================
# 10. MENYIMPAN DATASET HASIL PREPARATION
# =====================================================================

print("\n10. MENYIMPAN DATASET")

# Training setelah SMOTE
X_train_balanced.to_csv(
    OUTPUT_DIR / "X_train_ready.csv",
    index=False
)

y_train_balanced.to_csv(
    OUTPUT_DIR / "y_train_ready.csv",
    index=False
)

# Validation asli
X_val_scaled.to_csv(
    OUTPUT_DIR / "X_val_ready.csv",
    index=False
)

y_val.to_csv(
    OUTPUT_DIR / "y_val_ready.csv",
    index=False
)

# Test asli
X_test_scaled.to_csv(
    OUTPUT_DIR / "X_test_ready.csv",
    index=False
)

y_test.to_csv(
    OUTPUT_DIR / "y_test_ready.csv",
    index=False
)

# Simpan scaler
with open(
    OUTPUT_DIR / "scaler.pkl",
    "wb"
) as f:
    pickle.dump(scaler, f)

# Simpan median imputasi
with open(
    OUTPUT_DIR / "imputer_medians.pkl",
    "wb"
) as f:
    pickle.dump(train_medians, f)

# Simpan daftar fitur
with open(
    OUTPUT_DIR / "feature_columns.pkl",
    "wb"
) as f:
    pickle.dump(feature_cols, f)

# Simpan metadata pembagian tanggal
split_metadata = {
    "train_ratio": TRAIN_RATIO,
    "validation_ratio": VAL_RATIO,
    "test_ratio": TEST_RATIO,
    "train_start": str(df_train["date"].min()),
    "train_end": str(df_train["date"].max()),
    "validation_start": str(df_val["date"].min()),
    "validation_end": str(df_val["date"].max()),
    "test_start": str(df_test["date"].min()),
    "test_end": str(df_test["date"].max()),
    "random_state": RANDOM_STATE
}

with open(
    OUTPUT_DIR / "split_metadata.pkl",
    "wb"
) as f:
    pickle.dump(split_metadata, f)

# =====================================================================
# 11. VALIDASI FILE HASIL
# =====================================================================

print("\n11. VALIDASI HASIL DATA PREPARATION")

expected_files = [
    "X_train_ready.csv",
    "y_train_ready.csv",
    "X_val_ready.csv",
    "y_val_ready.csv",
    "X_test_ready.csv",
    "y_test_ready.csv",
    "scaler.pkl",
    "imputer_medians.pkl",
    "feature_columns.pkl",
    "split_metadata.pkl"
]

for filename in expected_files:
    file_path = OUTPUT_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"File gagal disimpan: {filename}"
        )

    print(f"[OK] {filename}")

# Memastikan jumlah baris X dan y sama
assert len(X_train_balanced) == len(y_train_balanced)
assert len(X_val_scaled) == len(y_val)
assert len(X_test_scaled) == len(y_test)

# Memastikan tidak ada missing value tersisa
assert not X_train_balanced.isna().any().any()
assert not X_val_scaled.isna().any().any()
assert not X_test_scaled.isna().any().any()

print("\nSemua validasi berhasil.")

# =====================================================================
# 12. RINGKASAN AKHIR
# =====================================================================

print("\n" + "=" * 70)
print("DATA PREPARATION SELESAI")
print("=" * 70)

print("\nRINGKASAN DATASET")

print(f"Total data awal        : {len(df):,}")
print(f"Jumlah fitur           : {len(feature_cols)}")

print("\nJumlah data:")

print(f"Train sebelum SMOTE    : {len(X_train):,}")
print(f"Train setelah SMOTE    : {len(X_train_balanced):,}")
print(f"Validation             : {len(X_val_scaled):,}")
print(f"Test                   : {len(X_test_scaled):,}")

print("\nDistribusi target:")

print(
    f"Train setelah SMOTE    : "
    f"{y_train_balanced.value_counts().to_dict()}"
)

print(
    f"Validation             : "
    f"{y_val.value_counts().to_dict()}"
)

print(
    f"Test                   : "
    f"{y_test.value_counts().to_dict()}"
)

print("\nRentang tanggal:")

print(
    f"Train      : {df_train['date'].min().date()} "
    f"- {df_train['date'].max().date()}"
)

print(
    f"Validation : {df_val['date'].min().date()} "
    f"- {df_val['date'].max().date()}"
)

print(
    f"Test       : {df_test['date'].min().date()} "
    f"- {df_test['date'].max().date()}"
)

print(f"\nLokasi output: {OUTPUT_DIR}")

print("\n" + "=" * 70)
print("DATA SIAP DIGUNAKAN UNTUK TAHAP MODELING")
print("=" * 70)
