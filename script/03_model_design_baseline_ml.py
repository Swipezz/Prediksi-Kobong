# %% [markdown]
# # 03. Model Design Baseline ML — Decision Tree (RAPIDS cuML + 5-Fold CV)
# Jalankan di Google Colab dengan Runtime **GPU (T4 / L4 / A100)**.

# %%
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

X_train = cudf.read_csv(DATA_DIR / "X_train_ready.csv").to_cupy().astype(cp.float32)
y_train = cudf.read_csv(DATA_DIR / "y_train_ready.csv").iloc[:, 0].to_cupy().astype(cp.int32)
X_val = cudf.read_csv(DATA_DIR / "X_val_ready.csv").to_cupy().astype(cp.float32)
y_val = cudf.read_csv(DATA_DIR / "y_val_ready.csv").iloc[:, 0].to_cupy().astype(cp.int32)

print(f"Train shape: {X_train.shape} | Validation shape: {X_val.shape}")


# ============================================================
# 2. BASELINE DECISION TREE 5-FOLD STRATIFIED CV (GPU)
# ============================================================

folds = stratified_kfold_indices(y_train, n_splits=5, random_state=42)
fold_logs = []

t0 = time.time()
for fold_id, (tr_idx, va_idx) in enumerate(folds, start=1):
    clf = make_single_tree(max_depth=16, min_samples_leaf=1, random_state=42 + fold_id)
    clf.fit(X_train[tr_idx], y_train[tr_idx])

    va_proba = cp.asarray(clf.predict_proba(X_train[va_idx]))[:, 1]
    va_pred = cp.asarray(clf.predict(X_train[va_idx]))

    res_fold = eval_metrics_gpu(f"Fold {fold_id}", y_train[va_idx], va_pred, va_proba)
    fold_logs.append(res_fold)

print(f"\n5-Fold CV Baseline Decision Tree selesai ({time.time() - t0:.2f} dtk):")
cv_df = cudf.DataFrame(fold_logs).to_pandas()
print(cv_df.to_string(index=False))
print(
    f"Rata-rata 5-Fold CV -> PR-AUC: {cv_df['PR-AUC'].mean():.4f} | "
    f"ROC-AUC: {cv_df['ROC-AUC'].mean():.4f}"
)


# ============================================================
# 3. LATIH BASELINE FINAL & EVALUASI VALIDATION SET
# ============================================================

dt_baseline = make_single_tree(max_depth=16, min_samples_leaf=1, random_state=42)
dt_baseline.fit(X_train, y_train)

y_val_proba = cp.asarray(dt_baseline.predict_proba(X_val))[:, 1]
y_val_pred = cp.asarray(dt_baseline.predict(X_val))

val_res = eval_metrics_gpu("Baseline DT (RAPIDS 5-Fold)", y_val, y_val_pred, y_val_proba)
print("\n=== HASIL VALIDASI: BASELINE (DECISION TREE RAPIDS) ===")
print(cudf.DataFrame([val_res]).to_pandas().to_string(index=False))
print("\nConfusion Matrix:")
print(cp.asnumpy(confusion_matrix(y_val, y_val_pred)))

joblib.dump(dt_baseline, MODELS_DIR / "baseline_decision_tree_rapids.pkl")
print(f"\nModel disimpan ke: {MODELS_DIR / 'baseline_decision_tree_rapids.pkl'}")
