# %% [markdown]
# # 04. Deep Learning Design — Tabular MLP (PyTorch CUDA + RAPIDS 5-Fold CV)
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
import numpy as np
import torch
import torch.nn as nn
from cuml.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 0. KONFIGURASI DEVICE & HELPER GPU (TANPA SKLEARN)
# ============================================================

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Menggunakan device: {device}")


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
# 1. LOAD DATASET (RAPIDS cuDF -> CuPy -> PyTorch CUDA)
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
X_train_cp = X_train_gdf.to_cupy().astype(cp.float32)
y_train_cp = y_train_gdf.iloc[:, 0].to_cupy().astype(cp.int32)
X_val_cp = X_val_gdf.to_cupy().astype(cp.float32)
y_val_cp = y_val_gdf.iloc[:, 0].to_cupy().astype(cp.int32)

# Zero-copy DLPack transfer dari CuPy ke PyTorch CUDA Tensor
X_train_t = torch.from_dlpack(X_train_cp)
y_train_t = torch.from_dlpack(y_train_cp).float()
X_val_t = torch.from_dlpack(X_val_cp)

print(
    f"Data dimuat di GPU -> Train: {X_train_cp.shape} | "
    f"Val: {X_val_cp.shape} | Fitur: {len(features)}"
)


# ============================================================
# 2. ARSITEKTUR TABULAR MLP
# ============================================================


class TabularMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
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
        logits = model(x_tensor[start : start + batch_size]).squeeze(1)
        probs.append(torch.sigmoid(logits))
    return cp.from_dlpack(torch.cat(probs))


# ============================================================
# 3. TRAINING 5-FOLD STRATIFIED CROSS-VALIDATION (GPU)
# ============================================================

folds = stratified_kfold_indices(y_train_cp, n_splits=5, random_state=42)

EPOCHS = 25
BATCH_SIZE = 2048
LR = 1e-3
PATIENCE = 5

oof_proba = cp.zeros(len(y_train_cp), dtype=cp.float32)
val_proba_folds = cp.zeros((5, len(y_val_cp)), dtype=cp.float32)
fold_states = []
fold_logs = []

t0 = time.time()

for fold_id, (tr_idx, va_idx) in enumerate(folds):
    tr_idx_t = torch.from_dlpack(tr_idx).long()
    va_idx_t = torch.from_dlpack(va_idx).long()

    train_loader = DataLoader(
        TensorDataset(X_train_t[tr_idx_t], y_train_t[tr_idx_t]),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = TabularMLP(len(features)).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=1e-4
    )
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

        va_proba = predict_proba_torch(model, X_train_t[va_idx_t])
        va_prauc = pr_auc_gpu(y_train_cp[va_idx], va_proba)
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
    fold_oof = predict_proba_torch(model, X_train_t[va_idx_t])
    oof_proba[va_idx] = fold_oof
    val_proba_folds[fold_id] = predict_proba_torch(model, X_val_t)
    fold_states.append(best_state)

    fold_roc = float(roc_auc_score(y_train_cp[va_idx], fold_oof))
    fold_logs.append({
        "Fold": fold_id + 1,
        "CV_PR_AUC": round(best_fold_prauc, 4),
        "CV_ROC_AUC": round(fold_roc, 4),
    })
    print(
        f"Fold {fold_id + 1}/5 selesai | "
        f"CV PR-AUC: {best_fold_prauc:.4f} | CV ROC-AUC: {fold_roc:.4f}"
    )

print(
    f"\nTraining MLP 5-Fold selesai dalam {time.time() - t0:.2f} dtk"
)
print(cudf.DataFrame(fold_logs).to_pandas().to_string(index=False))


# ============================================================
# 4. OPTIMASI THRESHOLD OOF & EVALUASI ENSEMBLE 5-FOLD
# ============================================================

best_th = 0.50
best_oof_f1 = -1.0

for th in np.arange(0.10, 0.91, 0.02):
    f1_val = f1_score_gpu(y_train_cp, (oof_proba >= th).astype(cp.int32))
    if f1_val > best_oof_f1:
        best_oof_f1 = f1_val
        best_th = round(float(th), 2)

print(
    f"\nOptimal Decision Threshold (5-Fold OOF): {best_th:.2f} "
    f"(OOF F1 = {best_oof_f1:.4f} | "
    f"OOF PR-AUC = {pr_auc_gpu(y_train_cp, oof_proba):.4f})"
)

val_proba_ens = cp.mean(val_proba_folds, axis=0)
val_pred_default = (val_proba_ens >= 0.50).astype(cp.int32)
val_pred_tuned = (val_proba_ens >= best_th).astype(cp.int32)

torch.save(
    {
        "fold_states": fold_states,
        "input_dim": len(features),
        "threshold": best_th,
        "fold_logs": fold_logs,
    },
    MODELS_DIR / "dl_mlp_5fold.pt",
)


# ============================================================
# 5. HASIL EVALUASI VALIDATION SET
# ============================================================

results = [
    eval_metrics_gpu(
        "MLP 5-Fold Ensemble (th=0.50)",
        y_val_cp,
        val_pred_default,
        val_proba_ens,
    ),
    eval_metrics_gpu(
        f"MLP 5-Fold Ensemble + Optimal Threshold (th={best_th:.2f})",
        y_val_cp,
        val_pred_tuned,
        val_proba_ens,
    ),
]

print("\n=== HASIL VALIDATION SET: DEEP LEARNING MLP 5-FOLD ===")
print(cudf.DataFrame(results).to_pandas().to_string(index=False))

print("\nConfusion Matrix (MLP 5-Fold + Optimal Threshold):")
print(cp.asnumpy(confusion_matrix(y_val_cp, val_pred_tuned)))
