# %% [markdown]
# # 03. Model Design Advanced ML — SVM RBF & MLP (RAPIDS cuML + PyTorch GPU, 5-Fold CV)
# Jalankan setelah `03_model_design_baseline_ml.py`.

# %%
import time
from pathlib import Path

import cudf
import cupy as cp
import joblib
import numpy as np
import torch
import torch.nn as nn
from cuml.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from cuml.svm import SVC
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 0. KONFIGURASI & HELPER GPU (TANPA SKLEARN)
# ============================================================

np.random.seed(42)
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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

print(f"Data dimuat di GPU -> Train: {X_train.shape} | Validation: {X_val.shape}")
folds = stratified_kfold_indices(y_train, n_splits=5, random_state=42)


# ============================================================
# 2. SVM (RBF) 5-FOLD STRATIFIED CV (RAPIDS cuML GPU)
# ============================================================

print("\nMemulai pelatihan SVM (RBF) 5-Fold di GPU...")
t_svm = time.time()
svm_fold_proba = cp.zeros((5, len(y_val)), dtype=cp.float32)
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
    svc.fit(X_train[tr_idx], y_train[tr_idx])
    va_proba = cp.asarray(svc.predict_proba(X_train[va_idx]))[:, 1]
    svm_cv_prauc.append(pr_auc_gpu(y_train[va_idx], va_proba))
    svm_fold_proba[fold_id] = cp.asarray(svc.predict_proba(X_val))[:, 1]

print(
    f"[SELESAI] SVM RBF 5-Fold ({time.time() - t_svm:.2f} dtk) | "
    f"Mean CV PR-AUC: {np.mean(svm_cv_prauc):.4f}"
)

# Simpan model SVM full untuk referensi tahap 03
svm_full = SVC(
    kernel="rbf", C=1.0, gamma="scale", probability=True, cache_size=1024, random_state=42
)
svm_full.fit(X_train, y_train)
joblib.dump(svm_full, MODELS_DIR / "advanced_svm_rbf_5fold_rapids.pkl")

y_val_proba_svm5 = cp.mean(svm_fold_proba, axis=0)
y_val_pred_svm5 = (y_val_proba_svm5 >= 0.5).astype(cp.int32)


# ============================================================
# 3. DEEP LEARNING: MLP (128-64-32) 5-FOLD (PYTORCH CUDA)
# ============================================================


class TabularMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def predict_proba_torch(model, x_tensor, batch_size=8192):
    model.eval()
    probs = []
    for start in range(0, len(x_tensor), batch_size):
        probs.append(torch.sigmoid(model(x_tensor[start : start + batch_size]).squeeze(1)))
    return cp.from_dlpack(torch.cat(probs))


X_train_t = torch.from_dlpack(X_train)
y_train_t = torch.from_dlpack(y_train).float()
X_val_t = torch.from_dlpack(X_val)

print("\nMemulai pelatihan MLP (128-64-32) 5-Fold di GPU...")
t_mlp = time.time()
mlp_fold_proba = cp.zeros((5, len(y_val)), dtype=cp.float32)
mlp_cv_prauc = []
mlp_states = []

for fold_id, (tr_idx, va_idx) in enumerate(folds):
    tr_idx_t = torch.from_dlpack(tr_idx).long()
    va_idx_t = torch.from_dlpack(va_idx).long()

    loader = DataLoader(
        TensorDataset(X_train_t[tr_idx_t], y_train_t[tr_idx_t]),
        batch_size=2048,
        shuffle=True,
    )
    model = TabularMLP(X_train.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for _ in range(15):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb).squeeze(1), yb)
            loss.backward()
            optimizer.step()

    va_proba = predict_proba_torch(model, X_train_t[va_idx_t])
    mlp_cv_prauc.append(pr_auc_gpu(y_train[va_idx], va_proba))
    mlp_fold_proba[fold_id] = predict_proba_torch(model, X_val_t)
    mlp_states.append({k: v.detach().cpu() for k, v in model.state_dict().items()})

print(
    f"[SELESAI] MLP 5-Fold ({time.time() - t_mlp:.2f} dtk) | "
    f"Mean CV PR-AUC: {np.mean(mlp_cv_prauc):.4f}"
)
torch.save(mlp_states, MODELS_DIR / "advanced_mlp_5fold.pt")

y_val_proba_mlp5 = cp.mean(mlp_fold_proba, axis=0)
y_val_pred_mlp5 = (y_val_proba_mlp5 >= 0.5).astype(cp.int32)


# ============================================================
# 4. PERBANDINGAN 3 MODEL PADA VALIDATION SET
# ============================================================

results = []

dt_path = MODELS_DIR / "baseline_decision_tree_rapids.pkl"
if dt_path.exists():
    dt_baseline = joblib.load(dt_path)
    y_val_pred_dt = cp.asarray(dt_baseline.predict(X_val))
    y_val_proba_dt = cp.asarray(dt_baseline.predict_proba(X_val))[:, 1]
    results.append(
        eval_metrics_gpu("1. Baseline: Decision Tree (RAPIDS)", y_val, y_val_pred_dt, y_val_proba_dt)
    )

results.append(
    eval_metrics_gpu("2. Advanced: SVM RBF (RAPIDS 5-Fold)", y_val, y_val_pred_svm5, y_val_proba_svm5)
)
results.append(
    eval_metrics_gpu("3. Deep Learning: MLP 128-64-32 (5-Fold)", y_val, y_val_pred_mlp5, y_val_proba_mlp5)
)

print("\n=== PERBANDINGAN SKOR VALIDASI TAHAP 03 (RAPIDS + 5-FOLD) ===")
print(cudf.DataFrame(results).to_pandas().to_string(index=False))

print("\nConfusion Matrix (SVM RBF 5-Fold):")
print(cp.asnumpy(confusion_matrix(y_val, y_val_pred_svm5)))
