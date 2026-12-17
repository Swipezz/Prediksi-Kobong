from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ------------------------------------------------------------------
# KONFIGURASI PATH & KONSTANTA
# ------------------------------------------------------------------
LOCAL_PROJECT = Path(__file__).resolve().parent.parent
COLAB_PROJECT = Path("/content/drive/MyDrive/Prediksi Kobong")

THR_DT = 0.50
THR_SVM = 0.72
THR_MLP_DEFAULT = 0.76
N_REPEAT_TIMING = 5


def resolve_project_root() -> Path:
    """Tentukan root proyek (lokal repo atau fallback Google Colab)."""
    for candidate in (LOCAL_PROJECT, COLAB_PROJECT):
        if (candidate / "reports").exists() or (candidate / "data").exists():
            return candidate
    return LOCAL_PROJECT


def resolve_data_dir(project_root: Path | None = None) -> Path | None:
    """Cari direktori data/processed yang berisi X_test_ready.csv."""
    root = project_root or resolve_project_root()
    candidates = [root / "data" / "processed", root / "processed"]
    for candidate in candidates:
        if (candidate / "X_test_ready.csv").exists():
            return candidate
    return None


def get_paths(project_root: Path | None = None) -> dict[str, Path]:
    """Kembalikan dictionary path penting proyek."""
    root = project_root or resolve_project_root()
    models_dir = root / "models"
    out_dir = root / "reports" / "test_eval"
    return {
        "project": root,
        "models_dir": models_dir,
        "out_dir": out_dir,
        "dt_path": models_dir / "tuned_decision_tree_rapids.pkl",
        "svm_path": models_dir / "tuned_svm_rbf_5fold_rapids.pkl",
        "mlp_path": models_dir / "dl_mlp_5fold.pt",
        "metrics_csv": out_dir / "test_metrics.csv",
        "metrics_json": out_dir / "test_metrics.json",
        "examples_csv": out_dir / "contoh_prediksi_mlp.csv",
    }


def _is_streamlit_running() -> bool:
    """Cek apakah kode sedang dieksekusi di dalam runtime Streamlit."""
    try:
        import streamlit as st

        return bool(st.runtime.exists())
    except Exception:
        return False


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
    if hasattr(a, "get"):          # cupy
        a = a.get()
    if hasattr(a, "to_numpy"):     # cudf / pandas
        a = a.to_numpy()
    return np.asarray(a)


def _unwrap(obj):
    """Ambil (model, threshold) dari objek hasil joblib.load (bisa model langsung atau dict)."""
    thr = None
    if isinstance(obj, dict):
        thr = obj.get("threshold")
        for k in ("model", "estimator", "clf", "svm", "tree"):
            if k in obj:
                return obj[k], thr
        for v in obj.values():
            if hasattr(v, "predict"):
                return v, thr
        raise ValueError(f"Isi dict tidak dikenali: {list(obj.keys())}")
    return obj, thr


def make_sklearn_like_predictor(path: Path, thr_default: float):
    model, thr_saved = _unwrap(joblib.load(path))
    thr = thr_default if thr_saved is None else float(thr_saved)

    def predict_proba(X):
        if hasattr(model, "predict_proba"):
            p = _to_numpy(model.predict_proba(X))
            return p[:, 1] if p.ndim == 2 else p
        s = _to_numpy(model.decision_function(X))
        return 1.0 / (1.0 + np.exp(-s))

    return predict_proba, thr


def make_mlp_predictor(path: Path, device: str):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    models = []
    for sd in ckpt["fold_states"]:
        m = TabularMLP(ckpt["input_dim"]).to(device)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    thr = float(ckpt.get("threshold", THR_MLP_DEFAULT))

    def predict_proba(X):
        xt = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)
        outs = []
        with torch.no_grad():
            for m in models:
                outs.append(torch.sigmoid(m(xt).squeeze(1)).cpu().numpy())
        return np.mean(outs, axis=0)

    return predict_proba, thr


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _evaluate_single(name: str, predict_proba, thr: float, X_test: np.ndarray, y_test: np.ndarray, device: str):
    proba = predict_proba(X_test)  # warm-up + hasil
    y_pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    times = []
    for _ in range(N_REPEAT_TIMING):
        _sync(device)
        t0 = time.perf_counter()
        predict_proba(X_test)
        _sync(device)
        times.append(time.perf_counter() - t0)
    t_med = float(np.median(times))

    res = {
        "model": name,
        "threshold": thr,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_test, proba),
        "roc_auc": roc_auc_score(y_test, proba),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "inference_total_s": t_med,
        "inference_ms_per_1000_rows": t_med / len(X_test) * 1000 * 1000,
    }
    return res, proba, y_pred


def load_saved_test_evaluation(project_root: Path | None = None) -> dict[str, Any]:
    """Muat hasil evaluasi test set tersimpan dari reports/test_eval/."""
    paths = get_paths(project_root)
    metrics_df = pd.read_csv(paths["metrics_csv"]) if paths["metrics_csv"].exists() else pd.DataFrame()
    examples_df = pd.read_csv(paths["examples_csv"]) if paths["examples_csv"].exists() else pd.DataFrame()
    return {
        "metrics_df": metrics_df,
        "examples_df": examples_df,
        "out_dir": paths["out_dir"],
    }


def run_test_evaluation(project_root: Path | None = None, save_outputs: bool = True) -> dict[str, Any]:
    """Jalankan evaluasi ulang pada X_test_ready.csv dan model yang tersedia."""
    root = project_root or resolve_project_root()
    data_dir = resolve_data_dir(root)
    if data_dir is None:
        raise FileNotFoundError(
            f"Direktori data test tidak ditemukan di {root / 'data' / 'processed'} atau {root / 'processed'}."
        )

    paths = get_paths(root)
    paths["out_dir"].mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    feature_cols = joblib.load(data_dir / "feature_columns.pkl")
    scaler = joblib.load(data_dir / "scaler.pkl")

    X_test_df = pd.read_csv(data_dir / "X_test_ready.csv")[feature_cols]
    y_test = pd.read_csv(data_dir / "y_test_ready.csv").iloc[:, 0].to_numpy().astype(int)
    X_test = X_test_df.to_numpy(dtype=np.float32)

    predictors = {}
    errors = []
    for name, path, thr_def in [
        ("Decision Tree (tuned)", paths["dt_path"], THR_DT),
        ("SVM RBF (tuned)", paths["svm_path"], THR_SVM),
    ]:
        try:
            predictors[name] = make_sklearn_like_predictor(path, thr_def)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"[GAGAL] {name}: {type(exc).__name__}: {exc}")

    if paths["mlp_path"].exists():
        predictors["MLP 5-Fold ensemble"] = make_mlp_predictor(paths["mlp_path"], device)
    else:
        errors.append(f"[GAGAL] MLP 5-Fold ensemble: File tidak ditemukan ({paths['mlp_path']})")

    if not predictors:
        raise RuntimeError("Tidak ada model yang berhasil dimuat untuk evaluasi.\n" + "\n".join(errors))

    results, store = [], {}
    for name, (fn_, thr) in predictors.items():
        res, proba, y_pred = _evaluate_single(name, fn_, thr, X_test, y_test, device)
        results.append(res)
        store[name] = (proba, y_pred)

    df_res = pd.DataFrame(results)
    contoh = pd.DataFrame()

    if "MLP 5-Fold ensemble" in store:
        proba_mlp, pred_mlp = store["MLP 5-Fold ensemble"]
        try:
            X_orig = pd.DataFrame(scaler.inverse_transform(X_test_df.to_numpy()), columns=feature_cols)
        except Exception:
            X_orig = X_test_df.copy()

        df_ex = X_orig.copy()
        df_ex.insert(0, "index_test", np.arange(len(df_ex)))
        df_ex["aktual"] = y_test
        df_ex["prediksi"] = pred_mlp
        df_ex["prob_hotspot"] = proba_mlp.round(4)

        def pick(mask, n, ascending=False):
            return df_ex[mask].sort_values("prob_hotspot", ascending=ascending).head(n)

        tp_ex = pick((y_test == 1) & (pred_mlp == 1), 3)
        tn_ex = pick((y_test == 0) & (pred_mlp == 0), 2, ascending=True)
        fp_ex = pick((y_test == 0) & (pred_mlp == 1), 3)
        fn_ex = pick((y_test == 1) & (pred_mlp == 0), 2, ascending=True)

        benar = pd.concat([tp_ex.assign(jenis="TP (benar)"), tn_ex.assign(jenis="TN (benar)")])
        salah = pd.concat([fp_ex.assign(jenis="FP (salah)"), fn_ex.assign(jenis="FN (salah)")])
        contoh = pd.concat([benar, salah])

    if save_outputs:
        df_res.to_csv(paths["metrics_csv"], index=False)
        with open(paths["metrics_json"], "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        if not contoh.empty:
            contoh.to_csv(paths["examples_csv"], index=False)

    return {
        "metrics_df": df_res,
        "examples_df": contoh,
        "errors": errors,
        "data_dir": data_dir,
        "device": device,
        "n_test": len(X_test),
        "n_positive": int(y_test.sum()),
        "positive_rate": float(y_test.mean()),
        "out_dir": paths["out_dir"],
    }


# ------------------------------------------------------------------
# STREAMLIT UI
# ------------------------------------------------------------------
def render_streamlit_page(standalone: bool = True) -> None:
    """Render halaman evaluasi test set pada Streamlit."""
    import streamlit as st

    if standalone:
        st.set_page_config(page_title="Evaluasi Test Set", page_icon="📊", layout="wide")
        st.title("📊 Evaluasi Akhir Model pada Test Set")
    else:
        st.subheader("📊 Evaluasi Akhir Model pada Test Set")

    root = resolve_project_root()
    data_dir = resolve_data_dir(root)
    paths = get_paths(root)

    col_info, col_btn = st.columns([3, 1])
    with col_info:
        if data_dir is not None:
            st.caption(f"Data test tersedia di `{data_dir}`")
        else:
            st.caption("Menampilkan hasil evaluasi tersimpan (`reports/test_eval/`). Data mentah test belum tersedia secara lokal.")
    with col_btn:
        can_rerun = data_dir is not None and paths["mlp_path"].exists()
        if st.button("🔄 Jalankan Ulang Evaluasi", disabled=not can_rerun, use_container_width=True):
            with st.spinner("Menjalankan evaluasi model pada test set..."):
                res = run_test_evaluation(root, save_outputs=True)
            for err in res["errors"]:
                st.warning(err)
            st.success(f"Evaluasi selesai ({res['n_test']:,} baris, {res['n_positive']} positif) pada device `{res['device']}`.")

    saved = load_saved_test_evaluation(root)
    df_res = saved["metrics_df"]
    df_ex = saved["examples_df"]

    if df_res.empty:
        st.warning("Belum ada hasil evaluasi tersimpan di `reports/test_eval/test_metrics.csv`.")
        return

    st.markdown("### Perbandingan Metrik Test Set")
    st.dataframe(df_res.round(4), use_container_width=True, hide_index=True)

    st.markdown("### Confusion Matrix per Model")
    cols = st.columns(len(df_res))
    for col, (_, row) in zip(cols, df_res.iterrows()):
        with col:
            st.markdown(f"**{row['model']}** (th={row['threshold']})")
            cm_df = pd.DataFrame(
                [[int(row["TN"]), int(row["FP"])], [int(row["FN"]), int(row["TP"])]],
                index=["Aktual Negatif (0)", "Aktual Positif (1)"],
                columns=["Prediksi Negatif (0)", "Prediksi Positif (1)"],
            )
            st.dataframe(cm_df, use_container_width=True)

    if not df_ex.empty:
        st.markdown("### Contoh Prediksi MLP (Benar & Salah)")
        st.dataframe(df_ex.round(4), use_container_width=True, hide_index=True)


# ------------------------------------------------------------------
# CLI ENTRYPOINT
# ------------------------------------------------------------------
def main_cli() -> None:
    res = run_test_evaluation(save_outputs=True)
    print("Data dir :", res["data_dir"])
    print("Device   :", res["device"])
    print(f"Test: X={res['n_test']}, positif={res['n_positive']} ({res['positive_rate']*100:.3f}%)")
    for err in res["errors"]:
        print(err)

    df_res = res["metrics_df"]
    print("\n=== HASIL TEST SET ===")
    print(df_res.round(4).to_string(index=False))

    for _, r in df_res.iterrows():
        print(f"\nConfusion Matrix - {r['model']} (th={r['threshold']})")
        print(f"  TN={int(r['TN'])}  FP={int(r['FP'])}")
        print(f"  FN={int(r['FN'])}  TP={int(r['TP'])}")

    df_ex = res["examples_df"]
    if not df_ex.empty:
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 30)
        print("\n=== CONTOH PREDIKSI BENAR ===")
        print(df_ex[df_ex["jenis"].str.contains("benar")].round(3).to_string(index=False))
        print("\n=== CONTOH PREDIKSI SALAH ===")
        print(df_ex[df_ex["jenis"].str.contains("salah")].round(3).to_string(index=False))

    print("\nFile tersimpan di:", res["out_dir"])


if __name__ == "__main__":
    if _is_streamlit_running():
        render_streamlit_page(standalone=True)
    else:
        main_cli()
