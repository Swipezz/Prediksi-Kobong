import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC


# ============================================================
# 1. LOAD DATASET
# ============================================================

BASE_DIR = (
    Path.cwd().parent
    if Path.cwd().name == "notebooks"
    else Path.cwd()
)

DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(DATA_DIR / "train_model.csv")
val_df = pd.read_csv(DATA_DIR / "val_model.csv")

feature_lists = json.loads(
    (DATA_DIR / "feature_lists.json").read_text(
        encoding="utf-8"
    )
)

cw_info = json.loads(
    (DATA_DIR / "class_weights.json").read_text(
        encoding="utf-8"
    )
)

features = feature_lists["model_columns"]
target = feature_lists["target"]

cw_dict = {
    0: cw_info["0"],
    1: cw_info["1"],
}

X_train = train_df[features].values
y_train = train_df[target].astype(int).values

X_val = val_df[features].values
y_val = val_df[target].astype(int).values


# ============================================================
# 2. BASELINE SVM SEBELUM TUNING
# ============================================================

svm_before = CalibratedClassifierCV(
    SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight=cw_dict,
        random_state=42,
    ),
    cv=5,
    ensemble=False,
).fit(X_train, y_train)

proba_before = svm_before.predict_proba(X_val)[:, 1]
pred_before = svm_before.predict(X_val)


# ============================================================
# 3. GRID SEARCH 5-FOLD STRATIFIED CROSS-VALIDATION
# ============================================================

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

C_grid = [0.5, 1.0, 5.0]
gamma_grid = ["scale", 0.01, 0.05]

t0 = time.time()

grid_results = []
best_cv_prauc = -1.0
best_params = None

for c_val in C_grid:
    for g_val in gamma_grid:

        fold_prauc = []

        for tr_idx, va_idx in skf.split(X_train, y_train):

            svc = SVC(
                kernel="rbf",
                C=c_val,
                gamma=g_val,
                class_weight=cw_dict,
                random_state=42,
            )

            svc.fit(
                X_train[tr_idx],
                y_train[tr_idx],
            )

            fold_scores = svc.decision_function(
                X_train[va_idx]
            )

            fold_prauc.append(
                average_precision_score(
                    y_train[va_idx],
                    fold_scores,
                )
            )

        mean_sc = float(np.mean(fold_prauc))

        grid_results.append({
            "C": c_val,
            "gamma": str(g_val),
            "CV_PR_AUC": round(mean_sc, 4),
        })

        if mean_sc > best_cv_prauc:
            best_cv_prauc = mean_sc

            best_params = {
                "C": c_val,
                "gamma": g_val,
            }


print(
    f"Grid Search SVM selesai "
    f"({time.time() - t0:.2f} dtk) "
    f"| Fitur: {len(features)}"
)

print(
    pd.DataFrame(grid_results).to_string(index=False)
)

print(
    "\nBest Parameters:",
    best_params,
    "| Best 5-Fold CV PR-AUC:",
    round(best_cv_prauc, 4),
)


# ============================================================
# 4. OPTIMASI DECISION THRESHOLD DENGAN OOF PROBABILITIES
# ============================================================

oof_proba = np.zeros(len(y_train))

for tr_idx, va_idx in skf.split(X_train, y_train):

    cal_fold = CalibratedClassifierCV(
        SVC(
            kernel="rbf",
            **best_params,
            class_weight=cw_dict,
            random_state=42,
        ),
        cv=3,
        ensemble=False,
    ).fit(
        X_train[tr_idx],
        y_train[tr_idx],
    )

    oof_proba[va_idx] = cal_fold.predict_proba(
        X_train[va_idx]
    )[:, 1]


best_th = 0.50
best_oof_f1 = -1.0

for th in np.arange(0.10, 0.51, 0.02):

    f1_val = f1_score(
        y_train,
        (oof_proba >= th).astype(int),
        zero_division=0,
    )

    if f1_val > best_oof_f1:
        best_oof_f1 = f1_val
        best_th = round(float(th), 2)


print(
    f"Optimal Decision Threshold (OOF Train): "
    f"{best_th:.2f} "
    f"(OOF F1 = {best_oof_f1:.4f})"
)


# ============================================================
# 5. TRAIN FINAL TUNED SVM
# ============================================================

svm_tuned = CalibratedClassifierCV(
    SVC(
        kernel="rbf",
        **best_params,
        class_weight=cw_dict,
        random_state=42,
    ),
    cv=5,
    ensemble=False,
).fit(X_train, y_train)


# Prediksi validation set
proba_after = svm_tuned.predict_proba(X_val)[:, 1]

pred_after_default = (
    proba_after >= 0.50
).astype(int)

pred_after_tuned = (
    proba_after >= best_th
).astype(int)


# Simpan model dan konfigurasi tuning
joblib.dump(
    {
        "model": svm_tuned,
        "best_params": best_params,
        "threshold": best_th,
    },
    MODELS_DIR / "tuned_svm_rbf_5fold.pkl",
)


# ============================================================
# 6. FUNGSI EVALUASI
# ============================================================

def ringkas(nama, y_t, y_p, y_s):
    return {
        "Model": nama,

        "Accuracy": round(
            accuracy_score(y_t, y_p), 4
        ),

        "Precision": round(
            precision_score(
                y_t,
                y_p,
                zero_division=0,
            ),
            4,
        ),

        "Recall": round(
            recall_score(
                y_t,
                y_p,
                zero_division=0,
            ),
            4,
        ),

        "F1-Score": round(
            f1_score(
                y_t,
                y_p,
                zero_division=0,
            ),
            4,
        ),

        "PR-AUC": round(
            average_precision_score(y_t, y_s), 4
        ),

        "ROC-AUC": round(
            roc_auc_score(y_t, y_s), 4
        ),
    }


# ============================================================
# 7. PERBANDINGAN HASIL VALIDATION SET
# ============================================================

df_comp = pd.DataFrame([
    ringkas(
        "SVM RBF Sebelum Tuning "
        "(C=1.0, gamma=scale, th=0.50)",
        y_val,
        pred_before,
        proba_before,
    ),

    ringkas(
        f"SVM RBF Tuned ({best_params}, th=0.50)",
        y_val,
        pred_after_default,
        proba_after,
    ),

    ringkas(
        f"SVM RBF Tuned + Optimal Threshold "
        f"(th={best_th:.2f})",
        y_val,
        pred_after_tuned,
        proba_after,
    ),
])

print(
    "\n=== PERBANDINGAN VALIDATION SET: "
    "SEBELUM VS SESUDAH TUNING ==="
)

print(df_comp.to_string(index=False))


# ============================================================
# 8. CLASSIFICATION REPORT DAN CONFUSION MATRIX
# ============================================================

print(
    "\nClassification Report "
    "(Tuned SVM + Optimal Threshold):"
)

print(
    classification_report(
        y_val,
        pred_after_tuned,
    )
)

print("Confusion Matrix:")

print(
    confusion_matrix(
        y_val,
        pred_after_tuned,
    )
)