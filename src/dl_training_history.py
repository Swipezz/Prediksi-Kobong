from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score

# ------------------------------------------------------------------
# KONFIGURASI PATH & EKSPERIMEN
# ------------------------------------------------------------------
LOCAL_PROJECT = Path(__file__).resolve().parent.parent
COLAB_PROJECT = Path("/content/drive/MyDrive/Prediksi Kobong")

SEED = 42
EPOCHS = 30
POS_WEIGHT = None   # isi angka bila memakai pos_weight; None = loss tanpa bobot
CONFIGS = {
    "A (lr=1e-3, batch=256, dropout 0.3/0.3/0.2)": dict(lr=1e-3, batch=256, drops=(0.3, 0.3, 0.2)),
    "B (lr=3e-4, batch=256, dropout 0.3/0.3/0.2)": dict(lr=3e-4, batch=256, drops=(0.3, 0.3, 0.2)),
}


def resolve_project_root() -> Path:
    """Tentukan root proyek (lokal repo atau fallback Google Colab)."""
    for candidate in (LOCAL_PROJECT, COLAB_PROJECT):
        if (candidate / "reports").exists() or (candidate / "data").exists():
            return candidate
    return LOCAL_PROJECT


def resolve_data_dir(project_root: Path | None = None) -> Path | None:
    """Cari direktori data/processed yang berisi X_train_ready.csv."""
    root = project_root or resolve_project_root()
    candidates = [root / "data" / "processed", root / "processed"]
    for candidate in candidates:
        if (candidate / "X_train_ready.csv").exists():
            return candidate
    return None


def get_paths(project_root: Path | None = None) -> dict[str, Path]:
    """Kembalikan dictionary path output untuk training history."""
    root = project_root or resolve_project_root()
    fig_dir = root / "reports" / "figures"
    out_dir = root / "reports" / "dl_history"
    return {
        "project": root,
        "fig_dir": fig_dir,
        "out_dir": out_dir,
        "history_csv": out_dir / "dl_history.csv",
        "summary_csv": out_dir / "dl_experiment_summary.csv",
        "figure_png": fig_dir / "fig_dl_training_history.png",
    }


def _is_streamlit_running() -> bool:
    """Cek apakah kode sedang dieksekusi di dalam runtime Streamlit."""
    try:
        import streamlit as st

        return bool(st.runtime.exists())
    except Exception:
        return False


class MLP(nn.Module):
    def __init__(self, input_dim: int, drops: tuple[float, float, float]):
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


def _train_single_config(
    cfg_name: str,
    cfg: dict[str, Any],
    Xtr_t: torch.Tensor,
    ytr_t: torch.Tensor,
    Xva_t: torch.Tensor,
    yva_t: torch.Tensor,
    yva_np: np.ndarray,
    device: str,
    epochs: int = EPOCHS,
    pos_weight: float | None = POS_WEIGHT,
    progress_callback: Callable[[str, int, int, dict[str, Any]], None] | None = None,
) -> pd.DataFrame:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = MLP(Xtr_t.shape[1], cfg["drops"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    pw = None if pos_weight is None else torch.tensor([pos_weight], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    n = len(Xtr_t)
    hist = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        tot, cnt = 0.0, 0
        for i in range(0, n, cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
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
        row = dict(
            config=cfg_name,
            epoch=ep,
            train_loss=tr_loss,
            val_loss=va_loss,
            val_pr_auc=average_precision_score(yva_np, p),
            val_roc_auc=roc_auc_score(yva_np, p),
            val_recall=recall_score(yva_np, pred, zero_division=0),
            val_f1=f1_score(yva_np, pred, zero_division=0),
        )
        hist.append(row)
        if progress_callback is not None:
            progress_callback(cfg_name, ep, epochs, row)

    elapsed = time.perf_counter() - t0
    for h in hist:
        h["train_time_s"] = elapsed
    return pd.DataFrame(hist)


def summarize_history(all_hist: pd.DataFrame, epochs: int | None = None) -> pd.DataFrame:
    """Buat tabel ringkasan eksperimen dari DataFrame riwayat training."""
    rows = []
    for name, g in all_hist.groupby("config", sort=False):
        last = g.iloc[-1]
        best = g.loc[g["val_pr_auc"].idxmax()]
        n_ep = int(epochs if epochs is not None else g["epoch"].max())
        rows.append(
            dict(
                konfigurasi=name,
                epoch=n_ep,
                train_loss_akhir=round(last["train_loss"], 4),
                val_loss_akhir=round(last["val_loss"], 4),
                val_loss_minimum=round(g["val_loss"].min(), 4),
                epoch_val_loss_min=int(g.loc[g["val_loss"].idxmin(), "epoch"]),
                val_pr_auc_akhir=round(last["val_pr_auc"], 4),
                val_pr_auc_terbaik=round(best["val_pr_auc"], 4),
                epoch_pr_auc_terbaik=int(best["epoch"]),
                val_f1_akhir=round(last["val_f1"], 4),
                waktu_training_detik=round(last["train_time_s"], 1),
            )
        )
    return pd.DataFrame(rows)


def plot_dl_training_history(all_hist: pd.DataFrame, save_path: Path | None = None):
    """Buat figure matplotlib kurva loss & PR-AUC per epoch."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, g in all_hist.groupby("config", sort=False):
        tag = name[:1]
        axes[0].plot(g["epoch"], g["train_loss"], label=f"Train {tag}")
        axes[0].plot(g["epoch"], g["val_loss"], "--", label=f"Val {tag}")
        axes[1].plot(g["epoch"], g["val_pr_auc"], label=f"Val PR-AUC {tag}")
    axes[0].set_title("Training & Validation Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE loss")
    axes[0].legend()
    axes[1].set_title("Validation PR-AUC per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("PR-AUC")
    axes[1].legend()
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


def load_saved_dl_history(project_root: Path | None = None) -> dict[str, Any]:
    """Muat riwayat training dan ringkasan eksperimen tersimpan."""
    paths = get_paths(project_root)
    history_df = pd.read_csv(paths["history_csv"]) if paths["history_csv"].exists() else pd.DataFrame()
    summary_df = pd.read_csv(paths["summary_csv"]) if paths["summary_csv"].exists() else pd.DataFrame()
    return {
        "history_df": history_df,
        "summary_df": summary_df,
        "figure_png": paths["figure_png"],
        "out_dir": paths["out_dir"],
    }


def run_dl_training_history(
    project_root: Path | None = None,
    epochs: int = EPOCHS,
    pos_weight: float | None = POS_WEIGHT,
    configs: dict[str, dict[str, Any]] | None = None,
    save_outputs: bool = True,
    progress_callback: Callable[[str, int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Jalankan eksperimen training MLP per epoch dan simpan ringkasan + plot."""
    root = project_root or resolve_project_root()
    data_dir = resolve_data_dir(root)
    if data_dir is None:
        raise FileNotFoundError(
            f"Direktori data training tidak ditemukan di {root / 'data' / 'processed'} atau {root / 'processed'}."
        )

    paths = get_paths(root)
    paths["fig_dir"].mkdir(parents=True, exist_ok=True)
    paths["out_dir"].mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfgs = configs or CONFIGS

    feature_cols = joblib.load(data_dir / "feature_columns.pkl")
    Xtr = pd.read_csv(data_dir / "X_train_ready.csv")[feature_cols].to_numpy(np.float32)
    ytr = pd.read_csv(data_dir / "y_train_ready.csv").iloc[:, 0].to_numpy(np.float32)
    Xva = pd.read_csv(data_dir / "X_val_ready.csv")[feature_cols].to_numpy(np.float32)
    yva = pd.read_csv(data_dir / "y_val_ready.csv").iloc[:, 0].to_numpy(np.float32)

    Xtr_t = torch.from_numpy(Xtr).to(device)
    ytr_t = torch.from_numpy(ytr).to(device)
    Xva_t = torch.from_numpy(Xva).to(device)
    yva_t = torch.from_numpy(yva).to(device)

    all_hist = pd.concat(
        [
            _train_single_config(
                k,
                v,
                Xtr_t,
                ytr_t,
                Xva_t,
                yva_t,
                yva,
                device=device,
                epochs=epochs,
                pos_weight=pos_weight,
                progress_callback=progress_callback,
            )
            for k, v in cfgs.items()
        ],
        ignore_index=True,
    )
    summary = summarize_history(all_hist, epochs=epochs)
    fig = plot_dl_training_history(all_hist, save_path=paths["figure_png"] if save_outputs else None)

    if save_outputs:
        all_hist.to_csv(paths["history_csv"], index=False)
        summary.to_csv(paths["summary_csv"], index=False)

    return {
        "history_df": all_hist,
        "summary_df": summary,
        "figure": fig,
        "figure_png": paths["figure_png"],
        "out_dir": paths["out_dir"],
        "device": device,
        "train_shape": Xtr.shape,
        "train_pos_pct": float(ytr.mean() * 100),
        "val_shape": Xva.shape,
        "val_pos_count": int(yva.sum()),
    }


# ------------------------------------------------------------------
# STREAMLIT UI
# ------------------------------------------------------------------
def render_streamlit_page(standalone: bool = True) -> None:
    """Render halaman riwayat training Deep Learning (MLP) pada Streamlit."""
    import streamlit as st

    if standalone:
        st.set_page_config(page_title="DL Training History", page_icon="📈", layout="wide")
        st.title("📈 Riwayat Training Deep Learning (MLP)")
    else:
        st.subheader("📈 Riwayat Training Deep Learning (MLP)")

    root = resolve_project_root()
    data_dir = resolve_data_dir(root)

    col_info, col_btn = st.columns([3, 1])
    with col_info:
        if data_dir is not None:
            st.caption(f"Data training & validation tersedia di `{data_dir}`")
        else:
            st.caption("Menampilkan hasil eksperimen tersimpan (`reports/dl_history/`). Data training belum tersedia secara lokal.")

    with col_btn:
        run_clicked = st.button(
            "🚀 Jalankan Ulang Training",
            disabled=data_dir is None,
            use_container_width=True,
        )

    if run_clicked:
        progress_bar = st.progress(0, text="Memulai training MLP...")
        total_steps = len(CONFIGS) * EPOCHS
        step_counter = {"count": 0}

        def on_epoch(cfg_name: str, ep: int, total_ep: int, row: dict[str, Any]) -> None:
            step_counter["count"] += 1
            pct = min(step_counter["count"] / total_steps, 1.0)
            progress_bar.progress(
                pct,
                text=(
                    f"[{cfg_name[:1]}] Epoch {ep}/{total_ep} | "
                    f"val_loss={row['val_loss']:.4f} | PR-AUC={row['val_pr_auc']:.4f}"
                ),
            )

        res = run_dl_training_history(root, save_outputs=True, progress_callback=on_epoch)
        plt.close(res["figure"])
        progress_bar.empty()
        st.success(f"Training selesai pada device `{res['device']}`!")

    saved = load_saved_dl_history(root)
    history_df = saved["history_df"]
    summary_df = saved["summary_df"]

    if history_df.empty and summary_df.empty:
        st.warning("Belum ada riwayat training tersimpan di `reports/dl_history/`.")
        return

    if not summary_df.empty:
        st.markdown("### Ringkasan Eksperimen Konfigurasi")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    if not history_df.empty:
        st.markdown("### Kurva Loss & Validation PR-AUC per Epoch")
        fig = plot_dl_training_history(history_df, save_path=None)
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("Lihat Detail Log per Epoch"):
            st.dataframe(history_df.round(4), use_container_width=True, hide_index=True)
    elif saved["figure_png"].exists():
        st.image(str(saved["figure_png"]), use_container_width=True)


# ------------------------------------------------------------------
# CLI ENTRYPOINT
# ------------------------------------------------------------------
def main_cli() -> None:
    def on_epoch(cfg_name: str, ep: int, _total_ep: int, h: dict[str, Any]) -> None:
        if ep % 5 == 0 or ep == 1:
            print(
                f"[{cfg_name[:1]}] ep {ep:02d} | train {h['train_loss']:.4f} | val {h['val_loss']:.4f} "
                f"| PR-AUC {h['val_pr_auc']:.4f} | F1 {h['val_f1']:.4f}"
            )

    res = run_dl_training_history(save_outputs=True, progress_callback=on_epoch)
    print(
        f"Train {res['train_shape']} (positif {res['train_pos_pct']:.2f}%) | "
        f"Val {res['val_shape']} (positif {res['val_pos_count']})"
    )
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n=== RINGKASAN EKSPERIMEN ===")
    print(res["summary_df"].to_string(index=False))
    print("\nGambar :", res["figure_png"])
    print("Tabel  :", res["out_dir"])
    plt.show()


if __name__ == "__main__":
    if _is_streamlit_running():
        render_streamlit_page(standalone=True)
    else:
        main_cli()
