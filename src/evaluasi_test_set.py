"""
06_evaluasi_test_set.py  --  Evaluasi akhir 3 model pada TEST SET (jalankan SEKALI).

Mengisi laporan: Bab 7.2.1, 7.2.2, 7.2.3, 'Test Set Predictions', dan kolom 'Inference Time' (7.3).

ATURAN: setelah melihat hasil test, JANGAN tuning/ganti threshold lagi berdasarkan hasil ini.
Hyperparameter dan threshold sudah dikunci dari tahap validasi:
  - Decision Tree tuned : predict biasa (threshold 0.50)
  - SVM RBF tuned       : threshold 0.72
  - MLP 5-Fold ensemble : threshold 0.76 (dibaca dari checkpoint bila ada)

Catatan: saya tidak melihat kode penyimpanan model di script 04, jadi pemuatan .pkl dibuat defensif.
Jika ada error saat memuat model, kirim pesan error-nya.
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)

# ------------------------------------------------------------------
# KONFIGURASI
# ------------------------------------------------------------------
PROJECT = Path('/content/drive/MyDrive/Prediksi Kobong')
CANDIDATE_DATA_DIRS = [PROJECT / 'processed', PROJECT / 'data' / 'processed']
MODELS_DIR = PROJECT / 'models'
OUT_DIR = PROJECT / 'reports' / 'test_eval'
OUT_DIR.mkdir(parents=True, exist_ok=True)

DT_PATH = MODELS_DIR / 'tuned_decision_tree_rapids.pkl'
SVM_PATH = MODELS_DIR / 'tuned_svm_rbf_5fold_rapids.pkl'
MLP_PATH = MODELS_DIR / 'dl_mlp_5fold.pt'

THR_DT = 0.50
THR_SVM = 0.72
THR_MLP_DEFAULT = 0.76
N_REPEAT_TIMING = 5

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DATA_DIR = next(d for d in CANDIDATE_DATA_DIRS if (d / 'X_test_ready.csv').exists())
print('Data dir :', DATA_DIR)
print('Device   :', DEVICE)

# ------------------------------------------------------------------
# DATA TEST
# ------------------------------------------------------------------
feature_cols = joblib.load(DATA_DIR / 'feature_columns.pkl')
scaler = joblib.load(DATA_DIR / 'scaler.pkl')

X_test_df = pd.read_csv(DATA_DIR / 'X_test_ready.csv')
y_test = pd.read_csv(DATA_DIR / 'y_test_ready.csv').iloc[:, 0].to_numpy().astype(int)
X_test_df = X_test_df[feature_cols]
X_test = X_test_df.to_numpy(dtype=np.float32)

print(f'Test: X={X_test.shape}, positif={int(y_test.sum())} ({y_test.mean()*100:.3f}%)')


# ------------------------------------------------------------------
# MODEL
# ------------------------------------------------------------------
class TabularMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


def _to_numpy(a):
    if hasattr(a, 'get'):          # cupy
        a = a.get()
    if hasattr(a, 'to_numpy'):     # cudf / pandas
        a = a.to_numpy()
    return np.asarray(a)


def _unwrap(obj):
    """Ambil (model, threshold) dari objek hasil joblib.load (bisa model langsung atau dict)."""
    thr = None
    if isinstance(obj, dict):
        thr = obj.get('threshold')
        for k in ('model', 'estimator', 'clf', 'svm', 'tree'):
            if k in obj:
                return obj[k], thr
        for v in obj.values():
            if hasattr(v, 'predict'):
                return v, thr
        raise ValueError(f'Isi dict tidak dikenali: {list(obj.keys())}')
    return obj, thr


def make_sklearn_like_predictor(path, thr_default):
    model, thr_saved = _unwrap(joblib.load(path))
    thr = thr_default if thr_saved is None else float(thr_saved)

    def predict_proba(X):
        if hasattr(model, 'predict_proba'):
            p = _to_numpy(model.predict_proba(X))
            return p[:, 1] if p.ndim == 2 else p
        # fallback: skor keputusan -> sigmoid (kurang ideal)
        s = _to_numpy(model.decision_function(X))
        return 1.0 / (1.0 + np.exp(-s))

    return predict_proba, thr


def make_mlp_predictor(path):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    models = []
    for sd in ckpt['fold_states']:
        m = TabularMLP(ckpt['input_dim']).to(DEVICE)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    thr = float(ckpt.get('threshold', THR_MLP_DEFAULT))

    def predict_proba(X):
        xt = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(DEVICE)
        outs = []
        with torch.no_grad():
            for m in models:
                outs.append(torch.sigmoid(m(xt).squeeze(1)).cpu().numpy())
        return np.mean(outs, axis=0)

    return predict_proba, thr


PREDICTORS = {}
for name, path, thr_def in [('Decision Tree (tuned)', DT_PATH, THR_DT),
                            ('SVM RBF (tuned)', SVM_PATH, THR_SVM)]:
    try:
        PREDICTORS[name] = make_sklearn_like_predictor(path, thr_def)
    except Exception as exc:  # noqa: BLE001
        print(f'[GAGAL] {name}: {type(exc).__name__}: {exc}')
PREDICTORS['MLP 5-Fold ensemble'] = make_mlp_predictor(MLP_PATH)


# ------------------------------------------------------------------
# EVALUASI + INFERENCE TIME
# ------------------------------------------------------------------
def sync():
    if DEVICE == 'cuda':
        torch.cuda.synchronize()


def evaluate(name, predict_proba, thr):
    proba = predict_proba(X_test)                 # warm-up + hasil
    y_pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    times = []
    for _ in range(N_REPEAT_TIMING):
        sync()
        t0 = time.perf_counter()
        predict_proba(X_test)
        sync()
        times.append(time.perf_counter() - t0)
    t_med = float(np.median(times))

    res = {
        'model': name,
        'threshold': thr,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'pr_auc': average_precision_score(y_test, proba),
        'roc_auc': roc_auc_score(y_test, proba),
        'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
        'inference_total_s': t_med,
        'inference_ms_per_1000_rows': t_med / len(X_test) * 1000 * 1000,
    }
    return res, proba, y_pred


results, store = [], {}
for name, (fn_, thr) in PREDICTORS.items():
    res, proba, y_pred = evaluate(name, fn_, thr)
    results.append(res)
    store[name] = (proba, y_pred)

df_res = pd.DataFrame(results)
df_res.to_csv(OUT_DIR / 'test_metrics.csv', index=False)
with open(OUT_DIR / 'test_metrics.json', 'w') as f:
    json.dump(results, f, indent=2)

print('\n=== HASIL TEST SET ===')
print(df_res.round(4).to_string(index=False))

for r in results:
    print(f"\nConfusion Matrix - {r['model']} (th={r['threshold']})")
    print(f"  TN={r['TN']}  FP={r['FP']}")
    print(f"  FN={r['FN']}  TP={r['TP']}")

# ------------------------------------------------------------------
# CONTOH PREDIKSI (MLP): 5 benar + 5 salah
# ------------------------------------------------------------------
proba_mlp, pred_mlp = store['MLP 5-Fold ensemble']
try:
    X_orig = pd.DataFrame(scaler.inverse_transform(X_test_df.to_numpy()), columns=feature_cols)
except Exception as exc:  # noqa: BLE001
    print('inverse_transform gagal, tampilkan fitur terstandar:', exc)
    X_orig = X_test_df.copy()

df_ex = X_orig.copy()
df_ex.insert(0, 'index_test', np.arange(len(df_ex)))
df_ex['aktual'] = y_test
df_ex['prediksi'] = pred_mlp
df_ex['prob_hotspot'] = proba_mlp.round(4)


def pick(mask, n, ascending=False):
    sub = df_ex[mask].sort_values('prob_hotspot', ascending=ascending)
    return sub.head(n)


tp_ex = pick((y_test == 1) & (pred_mlp == 1), 3)
tn_ex = pick((y_test == 0) & (pred_mlp == 0), 2, ascending=True)
fp_ex = pick((y_test == 0) & (pred_mlp == 1), 3)
fn_ex = pick((y_test == 1) & (pred_mlp == 0), 2, ascending=True)

benar = pd.concat([tp_ex.assign(jenis='TP (benar)'), tn_ex.assign(jenis='TN (benar)')])
salah = pd.concat([fp_ex.assign(jenis='FP (salah)'), fn_ex.assign(jenis='FN (salah)')])
contoh = pd.concat([benar, salah])
contoh.to_csv(OUT_DIR / 'contoh_prediksi_mlp.csv', index=False)

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)
print('\n=== CONTOH PREDIKSI BENAR ===')
print(benar.round(3).to_string(index=False))
print('\n=== CONTOH PREDIKSI SALAH ===')
print(salah.round(3).to_string(index=False))
print('\nFile tersimpan di:', OUT_DIR)
