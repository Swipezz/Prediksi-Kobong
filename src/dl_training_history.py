"""
05b_dl_training_history.py  --  Riwayat training MLP per epoch + 2 eksperimen konfigurasi.

Mengisi laporan:
  - Bab 6.3.4 (tabel 'Eksperimen optimasi', minimal 2 konfigurasi)
  - Bab 6.3.6 (plot Training & Validation Loss, plot Metric per epoch, diagnosis)

PENTING: ini melatih SATU model per konfigurasi pada seluruh train (bukan 5-fold) agar kurva per epoch
mudah dibaca. Agar konsisten dengan model final, samakan batch size / epoch / pos_weight di CONFIGS
dengan yang dipakai di 04_deep_learning_design.py (saya tidak melihat isi script itu).
Hanya memakai train + validation. Test set TIDAK disentuh.
"""
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score

PROJECT = Path('/content/drive/MyDrive/Prediksi Kobong')
CANDIDATE_DATA_DIRS = [PROJECT / 'processed', PROJECT / 'data' / 'processed']
FIG_DIR = PROJECT / 'reports' / 'figures'
OUT_DIR = PROJECT / 'reports' / 'dl_history'
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = next(d for d in CANDIDATE_DATA_DIRS if (d / 'X_train_ready.csv').exists())
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 42

# ------------------------------------------------------------------
# KONFIGURASI EKSPERIMEN  (ubah sesuai script 04 untuk konfigurasi 'A')
# ------------------------------------------------------------------
EPOCHS = 30
POS_WEIGHT = None   # isi angka bila 04 memakai pos_weight; None = loss tanpa bobot
CONFIGS = {
    'A (lr=1e-3, batch=256, dropout 0.3/0.3/0.2)': dict(lr=1e-3, batch=256, drops=(0.3, 0.3, 0.2)),
    'B (lr=3e-4, batch=256, dropout 0.3/0.3/0.2)': dict(lr=3e-4, batch=256, drops=(0.3, 0.3, 0.2)),
}


class MLP(nn.Module):
    def __init__(self, input_dim, drops):
        super().__init__()
        d1, d2, d3 = drops
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(d1),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(d2),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(d3),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


feature_cols = joblib.load(DATA_DIR / 'feature_columns.pkl')
Xtr = pd.read_csv(DATA_DIR / 'X_train_ready.csv')[feature_cols].to_numpy(np.float32)
ytr = pd.read_csv(DATA_DIR / 'y_train_ready.csv').iloc[:, 0].to_numpy(np.float32)
Xva = pd.read_csv(DATA_DIR / 'X_val_ready.csv')[feature_cols].to_numpy(np.float32)
yva = pd.read_csv(DATA_DIR / 'y_val_ready.csv').iloc[:, 0].to_numpy(np.float32)
print(f'Train {Xtr.shape} (positif {ytr.mean()*100:.2f}%) | Val {Xva.shape} (positif {yva.sum():.0f})')

Xtr_t = torch.from_numpy(Xtr).to(DEVICE)
ytr_t = torch.from_numpy(ytr).to(DEVICE)
Xva_t = torch.from_numpy(Xva).to(DEVICE)
yva_t = torch.from_numpy(yva).to(DEVICE)


def run(cfg_name, cfg):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = MLP(Xtr.shape[1], cfg['drops']).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    pw = None if POS_WEIGHT is None else torch.tensor([POS_WEIGHT], device=DEVICE)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    n = len(Xtr_t)
    hist = []
    t0 = time.perf_counter()

    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        tot, cnt = 0.0, 0
        for i in range(0, n, cfg['batch']):
            idx = perm[i:i + cfg['batch']]
            if len(idx) < 2:          # BatchNorm butuh >1 sampel
                continue
            opt.zero_grad()
            loss = crit(model(Xtr_t[idx]).squeeze(1), ytr_t[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            cnt += len(idx)
        tr_loss = tot / cnt

        model.eval()
        with torch.no_grad():
            logits = model(Xva_t).squeeze(1)
            va_loss = crit(logits, yva_t).item()
            p = torch.sigmoid(logits).cpu().numpy()
        pred = (p >= 0.5).astype(int)
        hist.append(dict(
            config=cfg_name, epoch=ep, train_loss=tr_loss, val_loss=va_loss,
            val_pr_auc=average_precision_score(yva, p), val_roc_auc=roc_auc_score(yva, p),
            val_recall=recall_score(yva, pred, zero_division=0),
            val_f1=f1_score(yva, pred, zero_division=0),
        ))
        if ep % 5 == 0 or ep == 1:
            h = hist[-1]
            print(f"[{cfg_name[:1]}] ep {ep:02d} | train {h['train_loss']:.4f} | val {h['val_loss']:.4f} "
                  f"| PR-AUC {h['val_pr_auc']:.4f} | F1 {h['val_f1']:.4f}")

    elapsed = time.perf_counter() - t0
    for h in hist:
        h['train_time_s'] = elapsed
    return pd.DataFrame(hist)


all_hist = pd.concat([run(k, v) for k, v in CONFIGS.items()], ignore_index=True)
all_hist.to_csv(OUT_DIR / 'dl_history.csv', index=False)

# ------------------------------------------------------------------
# PLOT
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for name, g in all_hist.groupby('config', sort=False):
    tag = name[:1]
    axes[0].plot(g['epoch'], g['train_loss'], label=f'Train {tag}')
    axes[0].plot(g['epoch'], g['val_loss'], '--', label=f'Val {tag}')
    axes[1].plot(g['epoch'], g['val_pr_auc'], label=f'Val PR-AUC {tag}')
axes[0].set_title('Training & Validation Loss per Epoch')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('BCE loss'); axes[0].legend()
axes[1].set_title('Validation PR-AUC per Epoch')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('PR-AUC'); axes[1].legend()
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig_dl_training_history.png', dpi=150)
plt.show()

# ------------------------------------------------------------------
# RINGKASAN (tempel ke tabel eksperimen Bab 6.3.4)
# ------------------------------------------------------------------
rows = []
for name, g in all_hist.groupby('config', sort=False):
    last = g.iloc[-1]
    best = g.loc[g['val_pr_auc'].idxmax()]
    rows.append(dict(
        konfigurasi=name, epoch=EPOCHS,
        train_loss_akhir=round(last['train_loss'], 4), val_loss_akhir=round(last['val_loss'], 4),
        val_loss_minimum=round(g['val_loss'].min(), 4), epoch_val_loss_min=int(g.loc[g['val_loss'].idxmin(), 'epoch']),
        val_pr_auc_akhir=round(last['val_pr_auc'], 4), val_pr_auc_terbaik=round(best['val_pr_auc'], 4),
        epoch_pr_auc_terbaik=int(best['epoch']), val_f1_akhir=round(last['val_f1'], 4),
        waktu_training_detik=round(last['train_time_s'], 1),
    ))
summary = pd.DataFrame(rows)
summary.to_csv(OUT_DIR / 'dl_experiment_summary.csv', index=False)
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)
print('\n=== RINGKASAN EKSPERIMEN ===')
print(summary.to_string(index=False))
print('\nGambar :', FIG_DIR / 'fig_dl_training_history.png')
print('Tabel  :', OUT_DIR)
