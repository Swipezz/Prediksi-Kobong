# %% [markdown]
# # 04. Tuning Baseline ML — Decision Tree (RAPIDS cuML + 5-Fold CV)
# Jalankan di Google Colab dengan Runtime **GPU (T4 / L4 / A100)**.
# Jika `cudf` / `cuml` belum terpasang di Colab, jalankan cell instalasi berikut:
# ```bash
# !pip install --extra-index-url=https://pypi.nvidia.com cudf-cu12 cuml-cu12
# ```

# %%
import os
import time
from pathlib import Path

import cudf
import cupy as cp
import joblib
import numpy as np
from cuml.ensemble import RandomForestClassifier as cuRF
from cuml.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


# ============================================================
# 0. HELPER: STRATIFIED K-FOLD & METRIK GPU (TANPA SKLEARN)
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
# 1. LOAD DATASET (RAPIDS cuDF -> CuPy GPU)
# ============================================================

if "__file__" in globals():
    BASE_DIR = Path(__file__).resolve().parent.parent
elif Path("/content/Prediksi-Kobong/data/processed").exists():
    BASE_DIR = Path("/content/Prediksi-Kobong")
elif Path.cwd().name in ("notebooks", "script"):
    BASE_DIR = Path.cwd().parent
else:
    BASE_DIR = Path.cwd()

DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

X_train_gdf = cudf.read_csv(DATA_DIR / "X_train_ready.csv")
y_train_gdf = cudf.read_csv(DATA_DIR / "y_train_ready.csv")
X_val_gdf = cudf.read_csv(DATA_DIR / "X_val_ready.csv")
y_val_gdf = cudf.read_csv(DATA_DIR / "y_val_ready.csv")

features = list(X_train_gdf.columns)
X_train = X_train_gdf.to_cupy().astype(cp.float32)
y_train = y_train_gdf.iloc[:, 0].to_cupy().astype(cp.int32)
X_val = X_val_gdf.to_cupy().astype(cp.float32)
y_val = y_val_gdf.iloc[:, 0].to_cupy().astype(cp.int32)

print(
    f"Data dimuat di GPU -> Train: {X_train.shape} | "
    f"Val: {X_val.shape} | Fitur: {len(features)}"
)


# ============================================================
# 2. BASELINE SEBELUM TUNING (UNPRUNED DECISION TREE)
# ============================================================

dt_before = make_single_tree(max_depth=32, min_samples_leaf=1, random_state=42)
dt_before.fit(X_train, y_train)

proba_before = cp.asarray(dt_before.predict_proba(X_val))[:, 1]
pred_before = cp.asarray(dt_before.predict(X_val))


# ============================================================
# 3. GRID SEARCH 5-FOLD STRATIFIED CROSS-VALIDATION (GPU)
# ============================================================

folds = stratified_kfold_indices(y_train, n_splits=5, random_state=42)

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
            clf = make_single_tree(
                max_depth=md,
                min_samples_leaf=msl,
                random_state=42,
            )
            clf.fit(X_train[tr_idx], y_train[tr_idx])

            fold_proba = cp.asarray(clf.predict_proba(X_train[va_idx]))[:, 1]
            fold_scores.append(pr_auc_gpu(y_train[va_idx], fold_proba))

        mean_prauc = float(np.mean(fold_scores))
        if mean_prauc > best_cv_prauc:
            best_cv_prauc = mean_prauc
            best_params = {
                "max_depth": md,
                "min_samples_leaf": msl,
            }

print(
    f"Tuning Decision Tree RAPIDS selesai ({time.time() - t0:.2f} dtk) "
    f"| Fitur: {len(features)}"
)
print(
    "Best Parameters (5-Fold CV):",
    best_params,
    "| Best CV PR-AUC:",
    round(best_cv_prauc, 4),
)


# ============================================================
# 4. EVALUASI 5-FOLD OOF & LATIH MODEL FINAL
# ============================================================

oof_proba = cp.zeros(len(y_train), dtype=cp.float32)
fold_models = []

for fold_id, (tr_idx, va_idx) in enumerate(folds, start=1):
    clf = make_single_tree(**best_params, random_state=42 + fold_id)
    clf.fit(X_train[tr_idx], y_train[tr_idx])
    oof_proba[va_idx] = cp.asarray(clf.predict_proba(X_train[va_idx]))[:, 1]
    fold_models.append(clf)

print(f"5-Fold OOF PR-AUC (Train): {pr_auc_gpu(y_train, oof_proba):.4f}")

# Model final pada seluruh train set dengan hyperparameter terbaik
dt_tuned = make_single_tree(**best_params, random_state=42)
dt_tuned.fit(X_train, y_train)

proba_after = cp.asarray(dt_tuned.predict_proba(X_val))[:, 1]
pred_after = cp.asarray(dt_tuned.predict(X_val))

joblib.dump(
    {
        "model": dt_tuned,
        "fold_models": fold_models,
        "best_params": best_params,
        "cv_prauc": best_cv_prauc,
    },
    MODELS_DIR / "tuned_decision_tree_rapids.pkl",
)


# ============================================================
# 5. PERBANDINGAN HASIL VALIDATION SET
# ============================================================

results = [
    eval_metrics_gpu(
        "Baseline DT RAPIDS (Sebelum Tuning)",
        y_val,
        pred_before,
        proba_before,
    ),
    eval_metrics_gpu(
        f"Tuned DT RAPIDS 5-Fold ({best_params})",
        y_val,
        pred_after,
        proba_after,
    ),
]

print("\n=== PERBANDINGAN VALIDATION SET: SEBELUM VS SESUDAH TUNING ===")
print(cudf.DataFrame(results).to_pandas().to_string(index=False))

print("\nConfusion Matrix (Tuned DT RAPIDS):")
print(cp.asnumpy(confusion_matrix(y_val, pred_after)))
