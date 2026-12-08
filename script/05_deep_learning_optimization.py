# %% [markdown]
# # 05. Deep Learning Optimization — Pipeline Lengkap (Gabungan Tahap 01–04)
# Menggabungkan seluruh skrip berikut menjadi satu file:
#   01_learning_problem_eda.py
#   02_data_preparation.py
#   03_model_design_baseline_ml.py
#   03_model_design_advanced_ml.py
#   04_tuning_baseline_ml.py
#   04_tuning_advanced_ml.py
#   04_deep_learning_design.py
#
# Jalankan di Google Colab dengan Runtime **GPU (T4 / L4 / A100)**.
# Jika `cudf` / `cuml` belum terpasang di Colab, jalankan cell instalasi berikut:
# ```bash
# !pip install --extra-index-url=https://pypi.nvidia.com cudf-cu12 cuml-cu12
# !pip install imbalanced-learn seaborn
# ```
#
# Pilih tahap yang ingin dijalankan lewat `RUN_STAGES` di bagian konfigurasi.

# %%
import pickle
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import cudf
import cupy as cp
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from cuml.ensemble import RandomForestClassifier as cuRF
from cuml.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from cuml.svm import SVC
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 0. KONFIGURASI GLOBAL
# ============================================================

# Tahap yang akan dijalankan (hapus nama tahap untuk melewatinya).
#   eda       : 01 EDA
#   prep      : 02 Data preparation (split, scaling, SMOTE)
#   baseline  : 03 Baseline Decision Tree
#   advanced  : 03 SVM RBF & MLP + perbandingan 3 model
#   tune_dt   : 04 Tuning Decision Tree
#   tune_svm  : 04 Tuning SVM RBF
#   dl        : 04 Deep Learning MLP (BatchNorm + early stopping)
RUN_STAGES = ["eda", "prep", "baseline", "advanced", "tune_dt", "tune_svm", "dl"]

RANDOM_STATE = 42
N_SPLITS = 5

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 100

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if "__file__" in globals():
    BASE_DIR = Path(__file__).resolve().parent.parent
elif Path("/content/Prediksi-Kobong/data/processed").exists():
    BASE_DIR = Path("/content/Prediksi-Kobong")
elif Path.cwd().name in ("notebooks", "script"):
    BASE_DIR = Path.cwd().parent
else:
    BASE_DIR = Path.cwd()

DATA_DIR = BASE_DIR / "data" / "processed"
DATA_PATH = DATA_DIR / "dataset_gabungan.csv"
FIG_DIR = BASE_DIR / "reports" / "figures"
MODELS_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed=RANDOM_STATE):
    np.random.seed(seed)
    torch.manual_seed(seed)


def banner(title, width=65):
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


# ============================================================
# 1. HELPER BERSAMA: STRATIFIED K-FOLD & METRIK GPU (TANPA SKLEARN)
# ============================================================


def stratified_kfold_indices(y_gpu, n_splits=5, random_state=42):
    """Membuat indeks Stratified K-Fold deterministik tanpa sklearn."""
    y_cpu = cp.asnumpy(y_gpu).astype(np.int64)
    rng = np.random.default_rng(random_state)
    fold_assignments = np.empty(len(y_cpu), dtype=np.int64)

    for cls in np.unique(y_cpu):
        cls_idx = np.where(y_cpu == cls)[0]
        rng.shuffle(cls_idx)
        for i, idx in enumerate(cls_idx):
            fold_assignments[idx] = i % n_splits

    folds = []
    all_idx = np.arange(len(y_cpu))
    for fold in range(n_splits):
        va_idx = all_idx[fold_assignments == fold]
        tr_idx = all_idx[fold_assignments != fold]
        folds.append((cp.asarray(tr_idx), cp.asarray(va_idx)))
    return folds


def pr_auc_gpu(y_true, y_score):
    """Menghitung PR-AUC (Average Precision) di GPU via cuML."""
    precision, recall, _ = precision_recall_curve(
        y_true.astype(cp.int32), y_score.astype(cp.float32)
    )
    return float(-cp.sum(cp.diff(recall) * precision[:-1]))


def f1_score_gpu(y_true, y_pred):
    """Menghitung F1-Score di GPU tanpa sklearn."""
    yt = y_true.astype(cp.int32)
    yp = y_pred.astype(cp.int32)
    tp = float(cp.sum((yt == 1) & (yp == 1)))
    fp = float(cp.sum((yt == 0) & (yp == 1)))
    fn = float(cp.sum((yt == 1) & (yp == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def eval_metrics_gpu(nama, y_true, y_pred, y_score):
    """Menghitung seluruh metrik evaluasi di GPU tanpa sklearn."""
    yt = y_true.astype(cp.int32)
    yp = y_pred.astype(cp.int32)
    ys = y_score.astype(cp.float32)

    tp = float(cp.sum((yt == 1) & (yp == 1)))
    fp = float(cp.sum((yt == 0) & (yp == 1)))
    fn = float(cp.sum((yt == 1) & (yp == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "Model": nama,
        "Accuracy": round(float(accuracy_score(yt, yp)), 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-Score": round(f1, 4),
        "PR-AUC": round(pr_auc_gpu(yt, ys), 4),
        "ROC-AUC": round(float(roc_auc_score(yt, ys)), 4),
    }


def find_best_threshold(y_true, proba, low=0.10, high=0.91, step=0.02):
    """Mencari threshold dengan F1 terbaik pada prediksi OOF."""
    best_th, best_f1 = 0.50, -1.0
    for th in np.arange(low, high, step):
        f1_val = f1_score_gpu(y_true, (proba >= th).astype(cp.int32))
        if f1_val > best_f1:
            best_f1 = f1_val
            best_th = round(float(th), 2)
    return best_th, best_f1


def make_single_tree(max_depth=16, min_samples_leaf=1, random_state=42):
    """Simulasi Decision Tree tunggal di GPU menggunakan cuML RandomForest."""
    return cuRF(
        n_estimators=1,
        bootstrap=False,
        max_features=1.0,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )


# ============================================================
# 2. HELPER BERSAMA: MLP (PYTORCH CUDA)
# ============================================================


class TabularMLP(nn.Module):
    """MLP 128-64-32. `use_batchnorm=True` dipakai pada tahap Deep Learning Design."""

    def __init__(self, input_dim, use_batchnorm=False):
        super().__init__()
        layers = []
        prev = input_dim
        for width, drop in ((128, 0.3), (64, 0.3), (32, 0.2)):
            layers.append(nn.Linear(prev, width))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(width))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(drop))
            prev = width
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def predict_proba_torch(model, x_tensor, batch_size=8192):
    model.eval()
    probs = []
    for start in range(0, len(x_tensor), batch_size):
        logits = model(x_tensor[start : start + batch_size]).squeeze(1)
        probs.append(torch.sigmoid(logits))
    return cp.from_dlpack(torch.cat(probs))


def load_gpu_data():
    """Memuat dataset siap-pakai (cuDF -> CuPy -> PyTorch CUDA via DLPack)."""
    X_train_gdf = cudf.read_csv(DATA_DIR / "X_train_ready.csv")
    y_train_gdf = cudf.read_csv(DATA_DIR / "y_train_ready.csv")
    X_val_gdf = cudf.read_csv(DATA_DIR / "X_val_ready.csv")
    y_val_gdf = cudf.read_csv(DATA_DIR / "y_val_ready.csv")

    d = SimpleNamespace()
    d.features = list(X_train_gdf.columns)
    d.X_train = X_train_gdf.to_cupy().astype(cp.float32)
    d.y_train = y_train_gdf.iloc[:, 0].to_cupy().astype(cp.int32)
    d.X_val = X_val_gdf.to_cupy().astype(cp.float32)
    d.y_val = y_val_gdf.iloc[:, 0].to_cupy().astype(cp.int32)

    d.X_train_t = torch.from_dlpack(d.X_train)
    d.y_train_t = torch.from_dlpack(d.y_train).float()
    d.X_val_t = torch.from_dlpack(d.X_val)

    print(
        f"Data dimuat di GPU -> Train: {d.X_train.shape} | "
        f"Val: {d.X_val.shape} | Fitur: {len(d.features)}"
    )
    return d


# ============================================================
# TAHAP 01 — LEARNING PROBLEM & EDA
# ============================================================


def stage_eda():
    banner("EXPLORATORY DATA ANALYSIS (EDA)", 55)

    print("\n=== 1. MEMBACA DATASET ===")
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATA_PATH}\n"
            "Jalankan src/cek_data.py terlebih dahulu."
        )

    df = pd.read_csv(DATA_PATH)
    print("Dataset berhasil dimuat!")
    print(f"Lokasi dataset : {DATA_PATH}")
    print(f"Jumlah baris   : {len(df):,}")
    print(f"Jumlah kolom   : {len(df.columns)}")

    if df.empty:
        raise ValueError("Dataset kosong.")
    if "is_hotspot" not in df.columns:
        raise ValueError("Kolom 'is_hotspot' tidak ditemukan.")

    # ---------- EDA 1: Distribusi kelas target ----------
    print("\n=== EDA 1: DISTRIBUSI KELAS TARGET ===")
    df_target = df.dropna(subset=["is_hotspot"]).copy()

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(
        data=df_target,
        x="is_hotspot",
        hue="is_hotspot",
        order=[0, 1],
        palette={0: "#1f77b4", 1: "#ff7f0e"},
        legend=False,
        ax=ax,
    )
    ax.set_title(
        "Distribusi Kelas (0: Aman, 1: Ada Hotspot)", fontsize=14, fontweight="bold"
    )
    ax.set_xlabel("is_hotspot", fontsize=12)
    ax.set_ylabel("Jumlah Data", fontsize=12)
    ax.set_xticks([0, 1], ["0 (Aman)", "1 (Ada Hotspot)"])

    total = len(df_target)
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            percentage = (height / total) * 100
            ax.annotate(
                f"{int(height):,}\n({percentage:.2f}%)",
                (p.get_x() + p.get_width() / 2, height),
                ha="center",
                va="bottom",
                fontsize=11,
            )

    plt.tight_layout()
    output_file = FIG_DIR / "eda_1_distribusi_kelas.png"
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Grafik disimpan: {output_file}")

    class_counts = df_target["is_hotspot"].value_counts().sort_index()
    print("\nDistribusi Kelas:")
    for label, count in class_counts.items():
        category = "Aman" if label == 0 else "Ada Hotspot"
        print(f"{category}: {count:,} data ({(count / total) * 100:.2f}%)")

    if len(class_counts) == 2 and class_counts.min() > 0:
        imbalance_ratio = class_counts.max() / class_counts.min()
        print(f"Rasio ketidakseimbangan: {imbalance_ratio:.2f}:1")
        if imbalance_ratio >= 2:
            print("Insight: Dataset mengalami class imbalance.")
        else:
            print("Insight: Distribusi kelas relatif seimbang.")

    # ---------- EDA 2: Boxplot suhu maksimum ----------
    print("\n=== EDA 2: BOXPLOT SUHU MAKSIMUM ===")
    temperature_column = "temperature_2m_max"

    if temperature_column not in df.columns:
        print(f"Kolom '{temperature_column}' tidak ditemukan. EDA 2 dilewati.")
    else:
        df_box = df.dropna(subset=["is_hotspot", temperature_column]).copy()

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.boxplot(
            data=df_box,
            x="is_hotspot",
            y=temperature_column,
            hue="is_hotspot",
            order=[0, 1],
            palette={0: "#1f77b4", 1: "#ff7f0e"},
            legend=False,
            ax=ax,
        )
        ax.set_title(
            "Distribusi Suhu Maksimum terhadap Kejadian Hotspot",
            fontsize=14,
            fontweight="bold",
        )
        ax.set_xlabel("Kejadian Hotspot (0 = Aman, 1 = Kebakaran)", fontsize=12)
        ax.set_ylabel("Suhu Maksimum (°C)", fontsize=12)
        ax.set_xticks([0, 1], ["0 (Aman)", "1 (Hotspot)"])

        plt.tight_layout()
        output_file = FIG_DIR / "eda_2_boxplot_suhu.png"
        plt.savefig(output_file, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Grafik disimpan: {output_file}")

        print("\nMedian Suhu Maksimum:")
        print(df_box.groupby("is_hotspot")[temperature_column].median().to_string())

    # ---------- EDA 3: Heatmap korelasi ----------
    print("\n=== EDA 3: HEATMAP KORELASI ===")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    if len(numeric_cols) < 2:
        print("Kolom numerik tidak cukup untuk menghitung korelasi.")
    else:
        corr = df[numeric_cols].corr()

        fig, ax = plt.subplots(figsize=(14, 10))
        sns.heatmap(
            corr,
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            linewidths=0.5,
            center=0,
            ax=ax,
        )
        ax.set_title(
            "Korelasi antar Fitur Cuaca dan Kejadian Hotspot",
            fontsize=14,
            fontweight="bold",
        )

        plt.tight_layout()
        output_file = FIG_DIR / "eda_3_heatmap_korelasi.png"
        plt.savefig(output_file, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Grafik disimpan: {output_file}")

        if "is_hotspot" in corr.columns:
            target_corr = (
                corr["is_hotspot"].drop("is_hotspot").sort_values(ascending=False)
            )
            print("\nKorelasi Fitur terhadap Target:")
            print(target_corr.to_string())

            if not target_corr.empty:
                strongest = target_corr.abs().idxmax()
                print(
                    f"\nKorelasi terkuat berdasarkan nilai absolut: "
                    f"{strongest} ({target_corr[strongest]:.3f})"
                )

    banner("EDA SELESAI", 55)
    print(f"Total data dianalisis : {len(df):,}")
    print(f"Total fitur           : {len(df.columns)}")
    print(f"Folder output         : {FIG_DIR}")
    print("\nFile PNG yang dihasilkan:")
    for file in sorted(FIG_DIR.glob("*.png")):
        print(f"- {file.name}")
    print("\nSemua grafik berhasil diproses.")


# ============================================================
# TAHAP 02 — DATA PREPARATION
# ============================================================


def stage_data_preparation():
    warnings.filterwarnings("ignore")
    banner("MEMULAI DATA PREPARATION")

    # ---------- 1. Load dataset gabungan ----------
    print("\n1. Membaca dataset gabungan...")
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATA_PATH}\n"
            "Jalankan src/cek_data.py terlebih dahulu."
        )

    df = pd.read_csv(DATA_PATH)
    print(f"Dataset berhasil dimuat: {DATA_PATH}")
    print(f"Jumlah baris  : {len(df):,}")
    print(f"Jumlah kolom  : {len(df.columns)}")

    if df.empty:
        raise ValueError("Dataset kosong.")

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
        "is_hotspot",
    ]
    missing_columns = [c for c in required_columns if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Kolom berikut tidak ditemukan: {missing_columns}")

    # ---------- 2. Cleaning & feature engineering ----------
    print("\n2. Melakukan Data Cleaning dan Feature Engineering...")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric_cols = [c for c in required_columns if c != "date"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["date", "is_hotspot"])
    df = df[df["is_hotspot"].isin([0, 1])].copy()
    df["is_hotspot"] = df["is_hotspot"].astype(int)

    df = df.drop_duplicates(subset=["latitude", "longitude", "date"])
    df = df.sort_values(by=["date", "latitude", "longitude"]).reset_index(drop=True)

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
        "soil_moisture_7_to_28cm_mean",
    ]

    print("\nMissing values sebelum imputasi:")
    print(df[feature_cols].isnull().sum())

    # Imputasi median dilakukan setelah split (lihat langkah 4) agar tidak leakage.
    # Di sini hanya penghapusan baris yang tidak lengkap.
    df = df.dropna(subset=feature_cols).copy()
    print(f"\nJumlah data setelah cleaning: {len(df):,}")

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    print("\nDistribusi target sebelum splitting:")
    print(y.value_counts().sort_index())

    # ---------- 3. Time-based split ----------
    print("\n3. Membagi data secara kronologis (70% Train, 15% Val, 15% Test)...")

    n_total = len(df)
    train_size = int(n_total * 0.70)
    val_size = int(n_total * 0.15)

    X_train = X.iloc[:train_size].reset_index(drop=True)
    y_train = y.iloc[:train_size].reset_index(drop=True)
    X_val = X.iloc[train_size : train_size + val_size].reset_index(drop=True)
    y_val = y.iloc[train_size : train_size + val_size].reset_index(drop=True)
    X_test = X.iloc[train_size + val_size :].reset_index(drop=True)
    y_test = y.iloc[train_size + val_size :].reset_index(drop=True)

    print(f"Train set : {len(X_train):,} baris")
    print(f"Val set   : {len(X_val):,} baris")
    print(f"Test set  : {len(X_test):,} baris")

    print("\nRentang tanggal setiap dataset:")
    print(
        f"Train: {df.iloc[0]['date'].date()} "
        f"sampai {df.iloc[train_size - 1]['date'].date()}"
    )
    print(
        f"Val  : {df.iloc[train_size]['date'].date()} "
        f"sampai {df.iloc[train_size + val_size - 1]['date'].date()}"
    )
    print(
        f"Test : {df.iloc[train_size + val_size]['date'].date()} "
        f"sampai {df.iloc[-1]['date'].date()}"
    )

    # ---------- 4. Imputasi missing value ----------
    print("\n4. Menangani Missing Values...")
    train_medians = X_train.median()
    X_train = X_train.fillna(train_medians)
    X_val = X_val.fillna(train_medians)
    X_test = X_test.fillna(train_medians)
    print("Missing values berhasil ditangani.")

    # ---------- 5. Scaling ----------
    print("\n5. Melakukan Standardisasi Data...")
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
    X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=feature_cols)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_cols)
    print("Standardisasi berhasil dilakukan.")

    # ---------- 6. SMOTE ----------
    print("\n6. Menyeimbangkan kelas menggunakan SMOTE...")
    print("\nDistribusi kelas sebelum SMOTE:")
    print(y_train.value_counts().sort_index())

    if y_train.nunique() < 2:
        raise ValueError(
            "Data training hanya memiliki satu kelas. "
            "SMOTE membutuhkan minimal dua kelas."
        )

    minority_count = y_train.value_counts().min()
    if minority_count < 2:
        raise ValueError(
            "Jumlah sampel kelas minoritas kurang dari 2. "
            "SMOTE tidak dapat diterapkan."
        )

    k_neighbors = min(5, minority_count - 1)
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=k_neighbors)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)

    X_train_balanced = pd.DataFrame(X_train_balanced, columns=feature_cols)
    y_train_balanced = pd.Series(y_train_balanced, name=target_col)

    print("\nDistribusi kelas setelah SMOTE:")
    print(y_train_balanced.value_counts().sort_index())

    # ---------- 7. Simpan hasil ----------
    print("\n7. Menyimpan hasil Data Preparation...")

    X_train_balanced.to_csv(DATA_DIR / "X_train_ready.csv", index=False)
    y_train_balanced.to_csv(DATA_DIR / "y_train_ready.csv", index=False)
    X_val_scaled.to_csv(DATA_DIR / "X_val_ready.csv", index=False)
    y_val.to_csv(DATA_DIR / "y_val_ready.csv", index=False)
    X_test_scaled.to_csv(DATA_DIR / "X_test_ready.csv", index=False)
    y_test.to_csv(DATA_DIR / "y_test_ready.csv", index=False)

    with open(DATA_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(DATA_DIR / "imputer_medians.pkl", "wb") as f:
        pickle.dump(train_medians, f)
    with open(DATA_DIR / "feature_columns.pkl", "wb") as f:
        pickle.dump(feature_cols, f)

    # ---------- 8. Ringkasan ----------
    banner("DATA PREPARATION SELESAI")
    print("\nRingkasan Dataset:")
    print(f"Total data awal       : {n_total:,}")
    print(f"Jumlah fitur          : {len(feature_cols)}")
    print(f"Training sebelum SMOTE: {len(X_train):,}")
    print(f"Training setelah SMOTE: {len(X_train_balanced):,}")
    print(f"Validation            : {len(X_val):,}")
    print(f"Testing               : {len(X_test):,}")

    print("\nFile yang berhasil disimpan:")
    for file in sorted(DATA_DIR.glob("*_ready.csv")):
        print(f"- {file.name}")
    print("- scaler.pkl")
    print("- imputer_medians.pkl")
    print("- feature_columns.pkl")
    print(f"\nLokasi output: {DATA_DIR}")
    print("\nData siap digunakan untuk tahap Modeling!")


# ============================================================
# TAHAP 03 — BASELINE: DECISION TREE (5-FOLD CV)
# ============================================================


def stage_baseline_dt(d):
    banner("03. BASELINE DECISION TREE (RAPIDS + 5-FOLD CV)")
    print(f"Train shape: {d.X_train.shape} | Validation shape: {d.X_val.shape}")

    folds = stratified_kfold_indices(d.y_train, n_splits=N_SPLITS, random_state=RANDOM_STATE)
    fold_logs = []

    t0 = time.time()
    for fold_id, (tr_idx, va_idx) in enumerate(folds, start=1):
        clf = make_single_tree(max_depth=16, min_samples_leaf=1, random_state=42 + fold_id)
        clf.fit(d.X_train[tr_idx], d.y_train[tr_idx])

        va_proba = cp.asarray(clf.predict_proba(d.X_train[va_idx]))[:, 1]
        va_pred = cp.asarray(clf.predict(d.X_train[va_idx]))
        fold_logs.append(
            eval_metrics_gpu(f"Fold {fold_id}", d.y_train[va_idx], va_pred, va_proba)
        )

    print(f"\n5-Fold CV Baseline Decision Tree selesai ({time.time() - t0:.2f} dtk):")
    cv_df = cudf.DataFrame(fold_logs).to_pandas()
    print(cv_df.to_string(index=False))
    print(
        f"Rata-rata 5-Fold CV -> PR-AUC: {cv_df['PR-AUC'].mean():.4f} | "
        f"ROC-AUC: {cv_df['ROC-AUC'].mean():.4f}"
    )

    dt_baseline = make_single_tree(max_depth=16, min_samples_leaf=1, random_state=42)
    dt_baseline.fit(d.X_train, d.y_train)

    y_val_proba = cp.asarray(dt_baseline.predict_proba(d.X_val))[:, 1]
    y_val_pred = cp.asarray(dt_baseline.predict(d.X_val))

    val_res = eval_metrics_gpu(
        "Baseline DT (RAPIDS 5-Fold)", d.y_val, y_val_pred, y_val_proba
    )
    print("\n=== HASIL VALIDASI: BASELINE (DECISION TREE RAPIDS) ===")
    print(cudf.DataFrame([val_res]).to_pandas().to_string(index=False))
    print("\nConfusion Matrix:")
    print(cp.asnumpy(confusion_matrix(d.y_val, y_val_pred)))

    path = MODELS_DIR / "baseline_decision_tree_rapids.pkl"
    joblib.dump(dt_baseline, path)
    print(f"\nModel disimpan ke: {path}")


# ============================================================
# TAHAP 03 — ADVANCED: SVM RBF & MLP (5-FOLD CV)
# ============================================================


def stage_advanced_ml(d):
    banner("03. ADVANCED ML — SVM RBF & MLP (5-FOLD CV)")
    set_seed()
    folds = stratified_kfold_indices(d.y_train, n_splits=N_SPLITS, random_state=RANDOM_STATE)

    # ---------- SVM RBF ----------
    print("\nMemulai pelatihan SVM (RBF) 5-Fold di GPU...")
    t_svm = time.time()
    svm_fold_proba = cp.zeros((N_SPLITS, len(d.y_val)), dtype=cp.float32)
    svm_cv_prauc = []

    for fold_id, (tr_idx, va_idx) in enumerate(folds):
        svc = SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            cache_size=1024,
            random_state=42 + fold_id,
        )
        svc.fit(d.X_train[tr_idx], d.y_train[tr_idx])
        va_proba = cp.asarray(svc.predict_proba(d.X_train[va_idx]))[:, 1]
        svm_cv_prauc.append(pr_auc_gpu(d.y_train[va_idx], va_proba))
        svm_fold_proba[fold_id] = cp.asarray(svc.predict_proba(d.X_val))[:, 1]

    print(
        f"[SELESAI] SVM RBF 5-Fold ({time.time() - t_svm:.2f} dtk) | "
        f"Mean CV PR-AUC: {np.mean(svm_cv_prauc):.4f}"
    )

    svm_full = SVC(
        kernel="rbf", C=1.0, gamma="scale", probability=True, cache_size=1024, random_state=42
    )
    svm_full.fit(d.X_train, d.y_train)
    joblib.dump(svm_full, MODELS_DIR / "advanced_svm_rbf_5fold_rapids.pkl")

    y_val_proba_svm5 = cp.mean(svm_fold_proba, axis=0)
    y_val_pred_svm5 = (y_val_proba_svm5 >= 0.5).astype(cp.int32)

    # ---------- MLP 128-64-32 ----------
    print("\nMemulai pelatihan MLP (128-64-32) 5-Fold di GPU...")
    t_mlp = time.time()
    mlp_fold_proba = cp.zeros((N_SPLITS, len(d.y_val)), dtype=cp.float32)
    mlp_cv_prauc = []
    mlp_states = []

    for fold_id, (tr_idx, va_idx) in enumerate(folds):
        tr_idx_t = torch.from_dlpack(tr_idx).long()
        va_idx_t = torch.from_dlpack(va_idx).long()

        loader = DataLoader(
            TensorDataset(d.X_train_t[tr_idx_t], d.y_train_t[tr_idx_t]),
            batch_size=2048,
            shuffle=True,
        )
        model = TabularMLP(d.X_train.shape[1], use_batchnorm=False).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        for _ in range(15):
            model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(model(xb).squeeze(1), yb)
                loss.backward()
                optimizer.step()

        va_proba = predict_proba_torch(model, d.X_train_t[va_idx_t])
        mlp_cv_prauc.append(pr_auc_gpu(d.y_train[va_idx], va_proba))
        mlp_fold_proba[fold_id] = predict_proba_torch(model, d.X_val_t)
        mlp_states.append({k: v.detach().cpu() for k, v in model.state_dict().items()})

    print(
        f"[SELESAI] MLP 5-Fold ({time.time() - t_mlp:.2f} dtk) | "
        f"Mean CV PR-AUC: {np.mean(mlp_cv_prauc):.4f}"
    )
    torch.save(mlp_states, MODELS_DIR / "advanced_mlp_5fold.pt")

    y_val_proba_mlp5 = cp.mean(mlp_fold_proba, axis=0)
    y_val_pred_mlp5 = (y_val_proba_mlp5 >= 0.5).astype(cp.int32)

    # ---------- Perbandingan 3 model ----------
    results = []
    dt_path = MODELS_DIR / "baseline_decision_tree_rapids.pkl"
    if dt_path.exists():
        dt_baseline = joblib.load(dt_path)
        y_val_pred_dt = cp.asarray(dt_baseline.predict(d.X_val))
        y_val_proba_dt = cp.asarray(dt_baseline.predict_proba(d.X_val))[:, 1]
        results.append(
            eval_metrics_gpu(
                "1. Baseline: Decision Tree (RAPIDS)", d.y_val, y_val_pred_dt, y_val_proba_dt
            )
        )

    results.append(
        eval_metrics_gpu(
            "2. Advanced: SVM RBF (RAPIDS 5-Fold)", d.y_val, y_val_pred_svm5, y_val_proba_svm5
        )
    )
    results.append(
        eval_metrics_gpu(
            "3. Deep Learning: MLP 128-64-32 (5-Fold)", d.y_val, y_val_pred_mlp5, y_val_proba_mlp5
        )
    )

    print("\n=== PERBANDINGAN SKOR VALIDASI TAHAP 03 (RAPIDS + 5-FOLD) ===")
    print(cudf.DataFrame(results).to_pandas().to_string(index=False))

    print("\nConfusion Matrix (SVM RBF 5-Fold):")
    print(cp.asnumpy(confusion_matrix(d.y_val, y_val_pred_svm5)))


# ============================================================
# TAHAP 04 — TUNING BASELINE: DECISION TREE (GRID SEARCH 5-FOLD)
# ============================================================


def stage_tune_dt(d):
    banner("04. TUNING BASELINE ML — DECISION TREE (RAPIDS + 5-FOLD CV)")

    # Baseline sebelum tuning (unpruned)
    dt_before = make_single_tree(max_depth=32, min_samples_leaf=1, random_state=42)
    dt_before.fit(d.X_train, d.y_train)
    proba_before = cp.asarray(dt_before.predict_proba(d.X_val))[:, 1]
    pred_before = cp.asarray(dt_before.predict(d.X_val))

    # Grid search
    folds = stratified_kfold_indices(d.y_train, n_splits=N_SPLITS, random_state=RANDOM_STATE)
    search_space = {
        "max_depth": [4, 6, 8, 10, 16],
        "min_samples_leaf": [5, 15, 30, 50],
    }

    t0 = time.time()
    best_cv_prauc = -1.0
    best_params = None

    for md in search_space["max_depth"]:
        for msl in search_space["min_samples_leaf"]:
            fold_scores = []
            for tr_idx, va_idx in folds:
                clf = make_single_tree(max_depth=md, min_samples_leaf=msl, random_state=42)
                clf.fit(d.X_train[tr_idx], d.y_train[tr_idx])
                fold_proba = cp.asarray(clf.predict_proba(d.X_train[va_idx]))[:, 1]
                fold_scores.append(pr_auc_gpu(d.y_train[va_idx], fold_proba))

            mean_prauc = float(np.mean(fold_scores))
            if mean_prauc > best_cv_prauc:
                best_cv_prauc = mean_prauc
                best_params = {"max_depth": md, "min_samples_leaf": msl}

    print(
        f"Tuning Decision Tree RAPIDS selesai ({time.time() - t0:.2f} dtk) "
        f"| Fitur: {len(d.features)}"
    )
    print(
        "Best Parameters (5-Fold CV):",
        best_params,
        "| Best CV PR-AUC:",
        round(best_cv_prauc, 4),
    )

    # OOF & model final
    oof_proba = cp.zeros(len(d.y_train), dtype=cp.float32)
    fold_models = []

    for fold_id, (tr_idx, va_idx) in enumerate(folds, start=1):
        clf = make_single_tree(**best_params, random_state=42 + fold_id)
        clf.fit(d.X_train[tr_idx], d.y_train[tr_idx])
        oof_proba[va_idx] = cp.asarray(clf.predict_proba(d.X_train[va_idx]))[:, 1]
        fold_models.append(clf)

    print(f"5-Fold OOF PR-AUC (Train): {pr_auc_gpu(d.y_train, oof_proba):.4f}")

    dt_tuned = make_single_tree(**best_params, random_state=42)
    dt_tuned.fit(d.X_train, d.y_train)

    proba_after = cp.asarray(dt_tuned.predict_proba(d.X_val))[:, 1]
    pred_after = cp.asarray(dt_tuned.predict(d.X_val))

    joblib.dump(
        {
            "model": dt_tuned,
            "fold_models": fold_models,
            "best_params": best_params,
            "cv_prauc": best_cv_prauc,
        },
        MODELS_DIR / "tuned_decision_tree_rapids.pkl",
    )

    results = [
        eval_metrics_gpu(
            "Baseline DT RAPIDS (Sebelum Tuning)", d.y_val, pred_before, proba_before
        ),
        eval_metrics_gpu(
            f"Tuned DT RAPIDS 5-Fold ({best_params})", d.y_val, pred_after, proba_after
        ),
    ]

    print("\n=== PERBANDINGAN VALIDATION SET: SEBELUM VS SESUDAH TUNING ===")
    print(cudf.DataFrame(results).to_pandas().to_string(index=False))
    print("\nConfusion Matrix (Tuned DT RAPIDS):")
    print(cp.asnumpy(confusion_matrix(d.y_val, pred_after)))


# ============================================================
# TAHAP 04 — TUNING ADVANCED: SVM RBF (GRID SEARCH + THRESHOLD)
# ============================================================


def stage_tune_svm(d):
    banner("04. TUNING ADVANCED ML — SVM RBF (RAPIDS + 5-FOLD CV)")

    # Baseline sebelum tuning
    t_base = time.time()
    svm_before = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        cache_size=1024,
        random_state=42,
    )
    svm_before.fit(d.X_train, d.y_train)
    proba_before = cp.asarray(svm_before.predict_proba(d.X_val))[:, 1]
    pred_before = (proba_before >= 0.50).astype(cp.int32)
    print(f"Baseline SVM RAPIDS selesai dalam {time.time() - t_base:.2f} dtk")

    # Grid search
    folds = stratified_kfold_indices(d.y_train, n_splits=N_SPLITS, random_state=RANDOM_STATE)
    C_grid = [0.5, 1.0, 5.0]
    gamma_grid = ["scale", 0.01, 0.05]

    t0 = time.time()
    grid_results = []
    best_cv_prauc = -1.0
    best_params = None

    for c_val in C_grid:
        for g_val in gamma_grid:
            fold_prauc = []
            for tr_idx, va_idx in folds:
                svc = SVC(
                    kernel="rbf",
                    C=c_val,
                    gamma=g_val,
                    cache_size=1024,
                    random_state=42,
                )
                svc.fit(d.X_train[tr_idx], d.y_train[tr_idx])
                fold_scores = cp.asarray(svc.decision_function(d.X_train[va_idx]))
                fold_prauc.append(pr_auc_gpu(d.y_train[va_idx], fold_scores))

            mean_sc = float(np.mean(fold_prauc))
            grid_results.append(
                {"C": c_val, "gamma": str(g_val), "CV_PR_AUC": round(mean_sc, 4)}
            )
            if mean_sc > best_cv_prauc:
                best_cv_prauc = mean_sc
                best_params = {"C": c_val, "gamma": g_val}

    print(
        f"\nGrid Search SVM RAPIDS selesai ({time.time() - t0:.2f} dtk) "
        f"| Fitur: {len(d.features)}"
    )
    print(cudf.DataFrame(grid_results).to_pandas().to_string(index=False))
    print(
        "\nBest Parameters:",
        best_params,
        "| Best 5-Fold CV PR-AUC:",
        round(best_cv_prauc, 4),
    )

    # Optimasi threshold dengan OOF
    oof_proba = cp.zeros(len(d.y_train), dtype=cp.float32)
    for fold_id, (tr_idx, va_idx) in enumerate(folds, start=1):
        svc_fold = SVC(
            kernel="rbf",
            **best_params,
            probability=True,
            cache_size=1024,
            random_state=42 + fold_id,
        )
        svc_fold.fit(d.X_train[tr_idx], d.y_train[tr_idx])
        oof_proba[va_idx] = cp.asarray(svc_fold.predict_proba(d.X_train[va_idx]))[:, 1]

    best_th, best_oof_f1 = find_best_threshold(d.y_train, oof_proba)
    print(
        f"Optimal Decision Threshold (5-Fold OOF): {best_th:.2f} "
        f"(OOF F1 = {best_oof_f1:.4f})"
    )

    # Train final
    svm_tuned = SVC(
        kernel="rbf",
        **best_params,
        probability=True,
        cache_size=1024,
        random_state=42,
    )
    svm_tuned.fit(d.X_train, d.y_train)

    proba_after = cp.asarray(svm_tuned.predict_proba(d.X_val))[:, 1]
    pred_after_default = (proba_after >= 0.50).astype(cp.int32)
    pred_after_tuned = (proba_after >= best_th).astype(cp.int32)

    joblib.dump(
        {
            "model": svm_tuned,
            "best_params": best_params,
            "threshold": best_th,
            "cv_prauc": best_cv_prauc,
        },
        MODELS_DIR / "tuned_svm_rbf_5fold_rapids.pkl",
    )

    results = [
        eval_metrics_gpu(
            "SVM RBF RAPIDS Sebelum Tuning (C=1.0, gamma=scale, th=0.50)",
            d.y_val,
            pred_before,
            proba_before,
        ),
        eval_metrics_gpu(
            f"SVM RBF RAPIDS Tuned ({best_params}, th=0.50)",
            d.y_val,
            pred_after_default,
            proba_after,
        ),
        eval_metrics_gpu(
            f"SVM RBF RAPIDS Tuned + Optimal Threshold (th={best_th:.2f})",
            d.y_val,
            pred_after_tuned,
            proba_after,
        ),
    ]

    print("\n=== PERBANDINGAN VALIDATION SET: SEBELUM VS SESUDAH TUNING ===")
    print(cudf.DataFrame(results).to_pandas().to_string(index=False))
    print("\nConfusion Matrix (Tuned SVM RAPIDS + Optimal Threshold):")
    print(cp.asnumpy(confusion_matrix(d.y_val, pred_after_tuned)))


# ============================================================
# TAHAP 04 — DEEP LEARNING DESIGN: MLP BATCHNORM + EARLY STOPPING
# ============================================================


def stage_deep_learning(d):
    banner("04. DEEP LEARNING DESIGN — TABULAR MLP (PYTORCH CUDA + 5-FOLD CV)")
    set_seed()
    print(f"Menggunakan device: {device}")

    folds = stratified_kfold_indices(d.y_train, n_splits=N_SPLITS, random_state=RANDOM_STATE)

    EPOCHS = 25
    BATCH_SIZE = 2048
    LR = 1e-3
    PATIENCE = 5

    oof_proba = cp.zeros(len(d.y_train), dtype=cp.float32)
    val_proba_folds = cp.zeros((N_SPLITS, len(d.y_val)), dtype=cp.float32)
    fold_states = []
    fold_logs = []

    t0 = time.time()

    for fold_id, (tr_idx, va_idx) in enumerate(folds):
        tr_idx_t = torch.from_dlpack(tr_idx).long()
        va_idx_t = torch.from_dlpack(va_idx).long()

        train_loader = DataLoader(
            TensorDataset(d.X_train_t[tr_idx_t], d.y_train_t[tr_idx_t]),
            batch_size=BATCH_SIZE,
            shuffle=True,
        )

        model = TabularMLP(len(d.features), use_batchnorm=True).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2
        )

        best_fold_prauc = -1.0
        best_state = None
        wait = 0

        for epoch in range(1, EPOCHS + 1):
            model.train()
            for xb, yb in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(xb).squeeze(1), yb)
                loss.backward()
                optimizer.step()

            va_proba = predict_proba_torch(model, d.X_train_t[va_idx_t])
            va_prauc = pr_auc_gpu(d.y_train[va_idx], va_proba)
            scheduler.step(va_prauc)

            if va_prauc > best_fold_prauc:
                best_fold_prauc = va_prauc
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                wait = 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        fold_oof = predict_proba_torch(model, d.X_train_t[va_idx_t])
        oof_proba[va_idx] = fold_oof
        val_proba_folds[fold_id] = predict_proba_torch(model, d.X_val_t)
        fold_states.append(best_state)

        fold_roc = float(roc_auc_score(d.y_train[va_idx], fold_oof))
        fold_logs.append(
            {
                "Fold": fold_id + 1,
                "CV_PR_AUC": round(best_fold_prauc, 4),
                "CV_ROC_AUC": round(fold_roc, 4),
            }
        )
        print(
            f"Fold {fold_id + 1}/{N_SPLITS} selesai | "
            f"CV PR-AUC: {best_fold_prauc:.4f} | CV ROC-AUC: {fold_roc:.4f}"
        )

    print(f"\nTraining MLP 5-Fold selesai dalam {time.time() - t0:.2f} dtk")
    print(cudf.DataFrame(fold_logs).to_pandas().to_string(index=False))

    # Optimasi threshold OOF & ensemble 5-fold
    best_th, best_oof_f1 = find_best_threshold(d.y_train, oof_proba)
    print(
        f"\nOptimal Decision Threshold (5-Fold OOF): {best_th:.2f} "
        f"(OOF F1 = {best_oof_f1:.4f} | "
        f"OOF PR-AUC = {pr_auc_gpu(d.y_train, oof_proba):.4f})"
    )

    val_proba_ens = cp.mean(val_proba_folds, axis=0)
    val_pred_default = (val_proba_ens >= 0.50).astype(cp.int32)
    val_pred_tuned = (val_proba_ens >= best_th).astype(cp.int32)

    torch.save(
        {
            "fold_states": fold_states,
            "input_dim": len(d.features),
            "threshold": best_th,
            "fold_logs": fold_logs,
        },
        MODELS_DIR / "dl_mlp_5fold.pt",
    )

    results = [
        eval_metrics_gpu("MLP 5-Fold Ensemble (th=0.50)", d.y_val, val_pred_default, val_proba_ens),
        eval_metrics_gpu(
            f"MLP 5-Fold Ensemble + Optimal Threshold (th={best_th:.2f})",
            d.y_val,
            val_pred_tuned,
            val_proba_ens,
        ),
    ]

    print("\n=== HASIL VALIDATION SET: DEEP LEARNING MLP 5-FOLD ===")
    print(cudf.DataFrame(results).to_pandas().to_string(index=False))
    print("\nConfusion Matrix (MLP 5-Fold + Optimal Threshold):")
    print(cp.asnumpy(confusion_matrix(d.y_val, val_pred_tuned)))


# ============================================================
# MAIN
# ============================================================


def main():
    if "eda" in RUN_STAGES:
        stage_eda()

    if "prep" in RUN_STAGES:
        stage_data_preparation()

    gpu_stages = {"baseline", "advanced", "tune_dt", "tune_svm", "dl"}
    if gpu_stages & set(RUN_STAGES):
        data = load_gpu_data()

        if "baseline" in RUN_STAGES:
            stage_baseline_dt(data)
        if "advanced" in RUN_STAGES:
            stage_advanced_ml(data)
        if "tune_dt" in RUN_STAGES:
            stage_tune_dt(data)
        if "tune_svm" in RUN_STAGES:
            stage_tune_svm(data)
        if "dl" in RUN_STAGES:
            stage_deep_learning(data)

    banner("PIPELINE SELESAI")


if __name__ == "__main__":
    main()
else:
    # Saat dijalankan sebagai cell/notebook (mis. di Colab), langsung eksekusi.
    main()