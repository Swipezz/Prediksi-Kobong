import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier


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
    (DATA_DIR / "feature_lists.json").read_text(encoding="utf-8")
)

cw_info = json.loads(
    (DATA_DIR / "class_weights.json").read_text(encoding="utf-8")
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
# 2. BASELINE SEBELUM TUNING (UNPRUNED DECISION TREE)
# ============================================================

dt_before = DecisionTreeClassifier(
    class_weight=cw_dict,
    random_state=42,
).fit(X_train, y_train)

proba_before = dt_before.predict_proba(X_val)[:, 1]
pred_before = dt_before.predict(X_val)


# ============================================================
# 3. GRID SEARCH 5-FOLD STRATIFIED CROSS-VALIDATION
# ============================================================

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

search_space = {
    "max_depth": [4, 6, 8, 10, None],
    "min_samples_leaf": [5, 15, 30, 50],
}

t0 = time.time()

best_cv_prauc = -1.0
best_params = None

for md in search_space["max_depth"]:
    for msl in search_space["min_samples_leaf"]:

        fold_scores = []

        for tr_idx, va_idx in skf.split(X_train, y_train):

            clf = DecisionTreeClassifier(
                max_depth=md,
                min_samples_leaf=msl,
                class_weight=cw_dict,
                random_state=42,
            )

            clf.fit(X_train[tr_idx], y_train[tr_idx])

            fold_scores.append(
                average_precision_score(
                    y_train[va_idx],
                    clf.predict_proba(X_train[va_idx])[:, 1],
                )
            )

        mean_prauc = float(np.mean(fold_scores))

        if mean_prauc > best_cv_prauc:
            best_cv_prauc = mean_prauc
            best_params = {
                "max_depth": md,
                "min_samples_leaf": msl,
            }


print(
    f"Tuning Decision Tree selesai "
    f"({time.time() - t0:.2f} dtk) "
    f"| Fitur: {len(features)}"
)

print(
    "Best Parameters (5-Fold CV):",
    best_params,
    "| Best CV PR-AUC:",
    round(best_cv_prauc, 4),
)


# ============================================================
# 4. LATIH MODEL FINAL DENGAN PARAMETER TERBAIK
# ============================================================

dt_tuned = DecisionTreeClassifier(
    **best_params,
    class_weight=cw_dict,
    random_state=42,
).fit(X_train, y_train)

proba_after = dt_tuned.predict_proba(X_val)[:, 1]
pred_after = dt_tuned.predict(X_val)

joblib.dump(
    dt_tuned,
    MODELS_DIR / "tuned_decision_tree.pkl",
)


# ============================================================
# 5. FUNGSI EVALUASI
# ============================================================

def ringkas(nama, y_t, y_p, y_s):
    return {
        "Model": nama,
        "Accuracy": round(accuracy_score(y_t, y_p), 4),
        "Precision": round(
            precision_score(y_t, y_p, zero_division=0), 4
        ),
        "Recall": round(
            recall_score(y_t, y_p, zero_division=0), 4
        ),
        "F1-Score": round(
            f1_score(y_t, y_p, zero_division=0), 4
        ),
        "PR-AUC": round(
            average_precision_score(y_t, y_s), 4
        ),
        "ROC-AUC": round(
            roc_auc_score(y_t, y_s), 4
        ),
    }


# ============================================================
# 6. PERBANDINGAN HASIL VALIDATION SET
# ============================================================

df_comp = pd.DataFrame([
    ringkas(
        "Baseline DT (Sebelum Tuning - Unpruned)",
        y_val,
        pred_before,
        proba_before,
    ),
    ringkas(
        f"Baseline DT (Sesudah Tuning - {best_params})",
        y_val,
        pred_after,
        proba_after,
    ),
])

print(
    "\n=== PERBANDINGAN VALIDATION SET: SEBELUM VS SESUDAH TUNING ==="
)

print(df_comp.to_string(index=False))


# ============================================================
# 7. CONFUSION MATRIX MODEL TUNED
# ============================================================

print("\nConfusion Matrix (Tuned DT):")

print(
    confusion_matrix(
        y_val,
        pred_after,
    )
)