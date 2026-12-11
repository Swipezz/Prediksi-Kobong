# %% [markdown]
# # 04. Tuning Advanced ML — SVM RBF (RAPIDS cuML + 5-Fold CV)
# Jalankan di Google Colab dengan Runtime **GPU (T4 / L4 / A100)**.
# Jika `cudf` / `cuml` belum terpasang di Colab, jalankan cell instalasi berikut:
# ```bash
# !pip install --extra-index-url=https://pypi.nvidia.com cudf-cu12 cuml-cu12
# ```

# %%
import time
from pathlib import Path

import cudf
import cupy as cp
import joblib
import numpy as np
from cuml.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from cuml.svm import SVC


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
# 2. BASELINE SVM SEBELUM TUNING (RAPIDS cuML GPU)
# ============================================================

t_base = time.time()
svm_before = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    probability=True,
    cache_size=1024,
    random_state=42,
)
svm_before.fit(X_train, y_train)
proba_before = cp.asarray(svm_before.predict_proba(X_val))[:, 1]
pred_before = (proba_before >= 0.50).astype(cp.int32)
print(f"Baseline SVM RAPIDS selesai dalam {time.time() - t_base:.2f} dtk")


# ============================================================
# 3. GRID SEARCH 5-FOLD STRATIFIED CROSS-VALIDATION (GPU)
# ============================================================

folds = stratified_kfold_indices(y_train, n_splits=5, random_state=42)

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
            svc.fit(X_train[tr_idx], y_train[tr_idx])

            fold_scores = cp.asarray(svc.decision_function(X_train[va_idx]))
            fold_prauc.append(pr_auc_gpu(y_train[va_idx], fold_scores))

        mean_sc = float(np.mean(fold_prauc))
        grid_results.append({
            "C": c_val,
            "gamma": str(g_val),
            "CV_PR_AUC": round(mean_sc, 4),
        })

        if mean_sc > best_cv_prauc:
            best_cv_prauc = mean_sc
            best_params = {"C": c_val, "gamma": g_val}

print(
    f"\nGrid Search SVM RAPIDS selesai ({time.time() - t0:.2f} dtk) "
    f"| Fitur: {len(features)}"
)
print(cudf.DataFrame(grid_results).to_pandas().to_string(index=False))
print(
    "\nBest Parameters:",
    best_params,
    "| Best 5-Fold CV PR-AUC:",
    round(best_cv_prauc, 4),
)


# ============================================================
# 4. OPTIMASI DECISION THRESHOLD DENGAN 5-FOLD OOF (GPU)
# ============================================================

oof_proba = cp.zeros(len(y_train), dtype=cp.float32)

for fold_id, (tr_idx, va_idx) in enumerate(folds, start=1):
    svc_fold = SVC(
        kernel="rbf",
        **best_params,
        probability=True,
        cache_size=1024,
        random_state=42 + fold_id,
    )
    svc_fold.fit(X_train[tr_idx], y_train[tr_idx])
    oof_proba[va_idx] = cp.asarray(
        svc_fold.predict_proba(X_train[va_idx])
    )[:, 1]

best_th = 0.50
best_oof_f1 = -1.0

for th in np.arange(0.10, 0.91, 0.02):
    f1_val = f1_score_gpu(y_train, (oof_proba >= th).astype(cp.int32))
    if f1_val > best_oof_f1:
        best_oof_f1 = f1_val
        best_th = round(float(th), 2)

print(
    f"Optimal Decision Threshold (5-Fold OOF): {best_th:.2f} "
    f"(OOF F1 = {best_oof_f1:.4f})"
)


# ============================================================
# 5. TRAIN FINAL TUNED SVM (RAPIDS cuML)
# ============================================================

svm_tuned = SVC(
    kernel="rbf",
    **best_params,
    probability=True,
    cache_size=1024,
    random_state=42,
)
svm_tuned.fit(X_train, y_train)

proba_after = cp.asarray(svm_tuned.predict_proba(X_val))[:, 1]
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


# ============================================================
# 6. PERBANDINGAN HASIL VALIDATION SET
# ============================================================

results = [
    eval_metrics_gpu(
        "SVM RBF RAPIDS Sebelum Tuning (C=1.0, gamma=scale, th=0.50)",
        y_val,
        pred_before,
        proba_before,
    ),
    eval_metrics_gpu(
        f"SVM RBF RAPIDS Tuned ({best_params}, th=0.50)",
        y_val,
        pred_after_default,
        proba_after,
    ),
    eval_metrics_gpu(
        f"SVM RBF RAPIDS Tuned + Optimal Threshold (th={best_th:.2f})",
        y_val,
        pred_after_tuned,
        proba_after,
    ),
]

print("\n=== PERBANDINGAN VALIDATION SET: SEBELUM VS SESUDAH TUNING ===")
print(cudf.DataFrame(results).to_pandas().to_string(index=False))

print("\nConfusion Matrix (Tuned SVM RAPIDS + Optimal Threshold):")
print(cp.asnumpy(confusion_matrix(y_val, pred_after_tuned)))
