from datetime import date, timedelta
from pathlib import Path
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import seaborn as sns
import streamlit as st
import torch
import torch.nn as nn
from urllib3.util.retry import Retry

from src.spatial_utils import (
    aggregate_peak_admin_by_date,
    aggregate_regional_risk,
    build_grid_choropleth_geojson,
    load_administrative_boundaries,
    render_choropleth_map,
)


# ============================================================
# KONFIGURASI HALAMAN & KONSTANTA
# ============================================================

st.set_page_config(
    page_title="Prediksi & Peta Risiko Kebakaran Lahan",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
SPATIAL_DIR = BASE_DIR / "data" / "spatial"
MODELS_DIR = BASE_DIR / "models"

DATA_PATH = DATA_DIR / "dataset_gabungan.csv"
SCALER_PATH = DATA_DIR / "scaler.pkl"
MEDIANS_PATH = DATA_DIR / "imputer_medians.pkl"
FEATURES_PATH = DATA_DIR / "feature_columns.pkl"
MLP_MODEL_PATH = MODELS_DIR / "dl_mlp_5fold.pt"

# Aset yang diunduh otomatis dari Google Drive menggunakan .streamlit/secrets.toml [gdrive]
GDRIVE_ASSETS = {
    "dataset_id": (DATA_PATH, True),
    "feature_columns_id": (FEATURES_PATH, True),
    "imputer_medians_id": (MEDIANS_PATH, True),
    "scaler_id": (SCALER_PATH, True),
    "x_train_ready_id": (DATA_DIR / "X_train_ready.csv", False),
    "y_train_ready_id": (DATA_DIR / "y_train_ready.csv", False),
    "x_val_ready_id": (DATA_DIR / "X_val_ready.csv", False),
    "y_val_ready_id": (DATA_DIR / "y_val_ready.csv", False),
    "x_test_ready_id": (DATA_DIR / "X_test_ready.csv", False),
    "y_test_ready_id": (DATA_DIR / "y_test_ready.csv", False),
    "split_metadata_id": (DATA_DIR / "split_metadata.pkl", False),
    "dl_mlp_id": (MLP_MODEL_PATH, True),
    "advanced_mlp_id": (MODELS_DIR / "advanced_mlp_5fold.pt", False),
    "advanced_svm_id": (MODELS_DIR / "advanced_svm_rbf_5fold_rapids.pkl", False),
    "tuned_decision_tree_id": (MODELS_DIR / "tuned_decision_tree_rapids.pkl", False),
    "baseline_decision_tree_id": (MODELS_DIR / "baseline_decision_tree_rapids.pkl", False),
    "tuned_svm_id": (MODELS_DIR / "tuned_svm_rbf_5fold_rapids.pkl", False),
}

NAMA_BULAN = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember",
}

NAMA_BULAN_SINGKAT = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr",
    5: "Mei", 6: "Jun", 7: "Jul", 8: "Agu",
    9: "Sep", 10: "Okt", 11: "Nov", 12: "Des",
}


# ============================================================
# 1. MANAJEMEN ASET GOOGLE DRIVE
# ============================================================


def get_gdrive_file_id(secret_key: str) -> str:
    """Ambil File ID dari env var atau .streamlit/secrets.toml ([gdrive] atau root)."""
    env_key = secret_key.upper()
    if os.environ.get(env_key):
        return str(os.environ[env_key]).strip()
    try:
        if "gdrive" in st.secrets and secret_key in st.secrets["gdrive"]:
            return str(st.secrets["gdrive"][secret_key]).strip()
        if secret_key in st.secrets:
            return str(st.secrets[secret_key]).strip()
    except Exception:
        pass
    return ""


def ensure_gdrive_file(file_id: str, output_path: Path, label: str) -> bool:
    """Unduh satu file Google Drive jika file lokal belum tersedia."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.is_file() and output_path.stat().st_size > 0:
        return True
    if not file_id:
        return False

    try:
        import gdown

        with st.spinner(f"Mengunduh {label} dari Google Drive..."):
            result = gdown.download(id=file_id, output=str(output_path), quiet=False)

        if result and output_path.is_file() and output_path.stat().st_size > 0:
            return True

        output_path.unlink(missing_ok=True)
        st.error(
            f"Gagal mengunduh **{label}**. Periksa File ID di `.streamlit/secrets.toml` "
            "dan pastikan akses Google Drive diatur ke *Anyone with the link – Viewer*."
        )
        return False
    except Exception as exc:
        output_path.unlink(missing_ok=True)
        st.error(f"Gagal mengunduh **{label}**: {exc}")
        return False


def download_drive_assets() -> bool:
    """Unduh aset model & data dari Google Drive ke folder lokal bila belum ada."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    required_ok = True
    for secret_key, (output_path, required) in GDRIVE_ASSETS.items():
        file_id = get_gdrive_file_id(secret_key)
        if not file_id and not required:
            continue
        if not ensure_gdrive_file(file_id, output_path, output_path.name) and required:
            required_ok = False
    return required_ok


# ============================================================
# 2. MODEL DEEP LEARNING (5-FOLD TABULAR MLP)
# ============================================================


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


@st.cache_resource(show_spinner="Memuat model AI (5-Fold Deep Learning)...")
def load_ai_artifacts() -> dict | None:
    if not (MLP_MODEL_PATH.exists() and SCALER_PATH.exists() and FEATURES_PATH.exists()):
        return None

    feature_cols = joblib.load(FEATURES_PATH)
    scaler = joblib.load(SCALER_PATH)
    medians = joblib.load(MEDIANS_PATH) if MEDIANS_PATH.exists() else None
    ckpt = torch.load(MLP_MODEL_PATH, map_location="cpu", weights_only=False)

    fold_models = []
    for state_dict in ckpt["fold_states"]:
        model = TabularMLP(ckpt["input_dim"])
        model.load_state_dict(state_dict)
        model.eval()
        fold_models.append(model)

    return {
        "feature_cols": feature_cols,
        "scaler": scaler,
        "medians": medians,
        "models": fold_models,
        "threshold": float(ckpt.get("threshold", 0.76)),
        "fold_logs": ckpt.get("fold_logs", []),
    }


def predict_hotspot_proba(df_input: pd.DataFrame, artifacts: dict) -> np.ndarray:
    """Menghitung probabilitas hotspot (0..1) menggunakan ensemble 5-Fold MLP."""
    X_df = df_input[artifacts["feature_cols"]].copy()
    if artifacts["medians"] is not None:
        X_df = X_df.fillna(artifacts["medians"])
    X_df = X_df.fillna(0.0)

    X_scaled = artifacts["scaler"].transform(X_df).astype(np.float32)
    xt = torch.from_numpy(X_scaled)

    with torch.no_grad():
        fold_preds = [
            torch.sigmoid(model(xt).squeeze(1)).numpy()
            for model in artifacts["models"]
        ]
    return np.mean(fold_preds, axis=0)


def label_risiko_proba(prob: float, threshold: float = 0.76) -> str:
    if prob >= threshold:
        return "🔴 Bahaya (Potensi Hotspot)"
    if prob >= 0.50:
        return "🟠 Siaga"
    if prob >= 0.25:
        return "🟡 Waspada"
    return "🟢 Aman"


# ============================================================
# 3. DATA HISTORIS & PRAKIRAAN OPEN-METEO
# ============================================================


@st.cache_data(show_spinner="Memuat data historis cuaca & hotspot...")
def load_historical_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df["tahun"] = df["date"].dt.year
    df["bulan"] = df["date"].dt.month
    return df


@st.cache_data(ttl=3600, show_spinner="Mengambil prakiraan cuaca dari Open-Meteo...")
def fetch_openmeteo_forecast(coords_tuple: tuple[tuple[float, float], ...], forecast_days: int) -> pd.DataFrame:
    """Ambil prakiraan cuaca Open-Meteo per batch kecil agar stabil dan bebas timeout."""
    url = "https://api.open-meteo.com/v1/forecast"
    all_rows = []
    chunk_size = 4

    session = requests.Session()
    retry_cfg = Retry(
        total=2,
        backoff_factor=0.8,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry_cfg))

    try:
        for i in range(0, len(coords_tuple), chunk_size):
            chunk = coords_tuple[i : i + chunk_size]
            params = {
                "latitude": ",".join(str(c[0]) for c in chunk),
                "longitude": ",".join(str(c[1]) for c in chunk),
                "forecast_days": forecast_days,
                "timezone": "Asia/Jakarta",
                "daily": ",".join([
                    "precipitation_sum",
                    "temperature_2m_max",
                    "et0_fao_evapotranspiration",
                    "relative_humidity_2m_min",
                    "wind_speed_10m_max",
                    "vapour_pressure_deficit_max",
                ]),
                "hourly": ",".join([
                    "soil_moisture_0_to_1cm",
                    "soil_moisture_1_to_3cm",
                    "soil_moisture_3_to_9cm",
                    "soil_moisture_9_to_27cm",
                ]),
            }

            resp = session.get(url, params=params, timeout=(10, 30))
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict):
                payload = [payload]

            for (req_lat, req_lon), item in zip(chunk, payload):
                daily = item.get("daily", {})
                dates = daily.get("time", [])
                hourly = item.get("hourly", {})

                sm_0_7_daily = [np.nan] * len(dates)
                sm_7_28_daily = [np.nan] * len(dates)
                if hourly.get("time"):
                    hdf = pd.DataFrame({
                        "date": pd.to_datetime(hourly["time"]).strftime("%Y-%m-%d"),
                        "sm0": hourly.get("soil_moisture_0_to_1cm"),
                        "sm1": hourly.get("soil_moisture_1_to_3cm"),
                        "sm3": hourly.get("soil_moisture_3_to_9cm"),
                        "sm9": hourly.get("soil_moisture_9_to_27cm"),
                    })
                    hdf["sm_0_7"] = hdf[["sm0", "sm1", "sm3"]].mean(axis=1)
                    h_agg = hdf.groupby("date", as_index=False).agg(
                        sm_0_7=("sm_0_7", "mean"),
                        sm_9_27=("sm9", "mean"),
                    ).set_index("date")
                    sm_0_7_daily = [float(h_agg.loc[d, "sm_0_7"]) if d in h_agg.index else np.nan for d in dates]
                    sm_7_28_daily = [float(h_agg.loc[d, "sm_9_27"]) if d in h_agg.index else np.nan for d in dates]

                for d_idx, d_str in enumerate(dates):
                    all_rows.append({
                        "latitude": req_lat,
                        "longitude": req_lon,
                        "date": d_str,
                        "precipitation_sum": daily["precipitation_sum"][d_idx],
                        "temperature_2m_max": daily["temperature_2m_max"][d_idx],
                        "et0_fao_evapotranspiration": daily["et0_fao_evapotranspiration"][d_idx],
                        "relative_humidity_2m_min": daily["relative_humidity_2m_min"][d_idx],
                        "wind_speed_10m_max": daily["wind_speed_10m_max"][d_idx],
                        "vapour_pressure_deficit_max": daily["vapour_pressure_deficit_max"][d_idx],
                        "soil_moisture_0_to_7cm_mean": sm_0_7_daily[d_idx],
                        "soil_moisture_7_to_28cm_mean": sm_7_28_daily[d_idx],
                    })
    finally:
        session.close()

    return pd.DataFrame(all_rows)


def build_seasonal_projection(df_hist: pd.DataFrame, target_month: int) -> pd.DataFrame:
    """Fallback proyeksi cuaca per koordinat berdasarkan rata-rata historis bulan berjalan."""
    sub = df_hist[df_hist["bulan"] == target_month]
    return sub.groupby(["latitude", "longitude"], as_index=False)[[
        "precipitation_sum",
        "temperature_2m_max",
        "et0_fao_evapotranspiration",
        "relative_humidity_2m_min",
        "wind_speed_10m_max",
        "vapour_pressure_deficit_max",
        "soil_moisture_0_to_7cm_mean",
        "soil_moisture_7_to_28cm_mean",
    ]].mean()


def format_openmeteo_error(err: Exception) -> str:
    """Ubah exception jaringan menjadi pesan ramah pengguna."""
    if isinstance(err, requests.Timeout):
        return "Layanan cuaca Open-Meteo sedang lambat merespons."
    if isinstance(err, requests.ConnectionError):
        return "Koneksi internet ke layanan cuaca Open-Meteo sedang terputus atau dibatasi."
    if isinstance(err, requests.HTTPError):
        return "Server Open-Meteo sedang sibuk atau membatasi permintaan sementara."
    return "Layanan cuaca live Open-Meteo sedang tidak tersedia saat ini."


# ============================================================
# 4. KOMPONEN UI BERSAMA (SIDEBAR & CHOROPLETH)
# ============================================================


def render_sidebar(threshold: float) -> None:
    st.sidebar.title("🔥 Prediksi-Kobong")
    st.sidebar.caption("Sistem Pemantauan & Prediksi Risiko Titik Panas Sumatra & Kalimantan")
    st.sidebar.success(
        "**Model Aktif:** 5-Fold Deep Learning (Tabular MLP)\n\n"
        "Menampilkan **peta Choropleth wilayah** agar sebaran risiko lebih mudah dibaca."
    )
    st.sidebar.divider()
    st.sidebar.subheader("🚦 Legenda Risiko Wilayah")
    st.sidebar.markdown(
        "- 🟢 **Rendah:** 0 – 24.9%\n"
        "- 🟡 **Waspada:** 25 – 49.9%\n"
        "- 🟠 **Siaga:** 50 – 75.9%\n"
        f"- 🔴 **Bahaya:** ≥ {threshold * 100:.0f}%\n"
        "- ⚪ **Tidak Ada Data / Laut**"
    )
    st.sidebar.divider()
    st.sidebar.info(
        "**Panduan Singkat:**\n"
        "1. **Tab 1:** Prediksi risiko 1–7 hari ke depan dari Open-Meteo + AI (Peta Choropleth).\n"
        "2. **Tab 2:** Riwayat hotspot 2019–2026 (Peta Choropleth).\n"
        "3. **Tab 3 & 4:** Pola musim & simulasi cuaca."
    )


def render_risk_legend(threshold: float) -> None:
    cols = st.columns(5)
    cols[0].markdown("🟢 **Rendah:** 0–24.9%")
    cols[1].markdown("🟡 **Waspada:** 25–49.9%")
    cols[2].markdown("🟠 **Siaga:** 50–75.9%")
    cols[3].markdown(f"🔴 **Bahaya:** ≥ {threshold * 100:.0f}%")
    cols[4].markdown("⚪ **Tidak Ada Data / Laut**")


def select_choropleth_mode(admin_gdf, admin_msg: str, info_suffix: str, radio_key: str) -> str:
    if admin_gdf is not None:
        return st.radio(
            "Jenis Choropleth Wilayah:",
            options=["Choropleth Administratif (Kabupaten/Kota)", "Sub-Grid Choropleth 6×6 (0.33°×0.33°)"],
            horizontal=True,
            key=radio_key,
        )
    st.info(f"ℹ️ **Menggunakan Sub-Grid Choropleth 6×6 (0.33°×0.33°, ~37×37 km)** karena {admin_msg} {info_suffix}")
    return "Sub-Grid Choropleth 6×6 (0.33°×0.33°)"


# ============================================================
# 5. RENDER TIAP TAB UTAMA
# ============================================================


def render_tab_prediksi(
    df_hist: pd.DataFrame,
    artifacts: dict,
    soil_hist_map: pd.DataFrame,
    land_coords: set[tuple[float, float]],
    land_coords_tuple: tuple[tuple[float, float], ...],
    admin_gdf,
    admin_msg: str,
) -> None:
    st.subheader("Prakiraan Risiko Titik Panas di Masa Depan")
    st.caption(
        "Model AI membaca prakiraan cuaca (suhu, kelembapan, curah hujan, angin, penguapan, dan kelembapan tanah) "
        "pada **36 titik daratan Sumatra & Kalimantan** dan memetakan hasilnya ke dalam **Sub-Grid Choropleth 6×6 (0.33°×0.33°)**."
    )

    horizon_hari = st.selectbox(
        "Pilih Rentang Prakiraan",
        options=[1, 2, 3, 4, 5, 6, 7],
        index=6,
        format_func=lambda x: f"{x} Hari Ke Depan",
    )

    try:
        df_fc = fetch_openmeteo_forecast(land_coords_tuple, forecast_days=horizon_hari)
        df_fc = df_fc.merge(soil_hist_map, on=["latitude", "longitude"], how="left", suffixes=("", "_hist"))
        df_fc["soil_moisture_0_to_7cm_mean"] = df_fc["soil_moisture_0_to_7cm_mean"].fillna(
            df_fc["soil_moisture_0_to_7cm_mean_hist"]
        )
        df_fc["soil_moisture_7_to_28cm_mean"] = df_fc["soil_moisture_7_to_28cm_mean"].fillna(
            df_fc["soil_moisture_7_to_28cm_mean_hist"]
        )
        df_fc["peluang_hotspot"] = predict_hotspot_proba(df_fc, artifacts)
        df_fc["peluang_persen"] = (df_fc["peluang_hotspot"] * 100).round(1)

        daftar_tgl = sorted(df_fc["date"].unique().tolist())
        df_view = (
            df_fc.sort_values("peluang_hotspot", ascending=False)
            .groupby(["latitude", "longitude"], as_index=False)
            .first()
        )
        judul_periode = (
            f"Prakiraan 1 Hari Ke Depan ({daftar_tgl[0]})"
            if horizon_hari == 1 or len(daftar_tgl) == 1
            else f"Prakiraan {horizon_hari} Hari Ke Depan ({daftar_tgl[0]} s.d. {daftar_tgl[-1]})"
        )
        sumber_cuaca = "Open-Meteo Real-Time"
    except Exception as err:
        st.warning(
            f"⚠️ {format_openmeteo_error(err)} Sebagai gantinya, peta menampilkan "
            "**proyeksi berbasis pola cuaca historis bulan berjalan**."
        )
        with st.expander("Detail teknis koneksi"):
            st.code(str(err))

        target_bulan = date.today().month
        base_proj = build_seasonal_projection(df_hist, target_bulan)
        base_proj["peluang_hotspot"] = predict_hotspot_proba(base_proj, artifacts)
        base_proj["peluang_persen"] = (base_proj["peluang_hotspot"] * 100).round(1)

        daftar_tgl = [(date.today() + timedelta(days=d)).strftime("%Y-%m-%d") for d in range(horizon_hari)]
        df_fc = pd.concat([base_proj.assign(date=t) for t in daftar_tgl], ignore_index=True)
        df_view = base_proj.copy()
        df_view["date"] = daftar_tgl[0] if len(daftar_tgl) == 1 else f"{daftar_tgl[0]} s.d. {daftar_tgl[-1]}"
        judul_periode = f"Proyeksi Fallback {horizon_hari} Hari ({NAMA_BULAN[target_bulan]})"
        sumber_cuaca = "Fallback Historis Bulan Berjalan"

    th = artifacts["threshold"]
    tooltip_choropleth = (
        "<b>Wilayah:</b> {nama_wilayah}<br/>"
        "<b>Pulau / Provinsi:</b> {nama_provinsi}<br/>"
        "<b>Kategori Risiko:</b> {kategori_risiko}<br/>"
        "<b>Risiko Rata-rata:</b> {risiko_rata_persen}%<br/>"
        "<b>Risiko Tertinggi:</b> {risiko_maks_persen}%<br/>"
        "<b>Jumlah Titik Pantau:</b> {jumlah_titik} | <b>Titik Bahaya:</b> {jumlah_bahaya}<br/>"
        "<b>Tanggal Prediksi:</b> {tanggal_prediksi}<br/>"
        "<b>Catatan:</b> {catatan_representasi}"
    )

    jenis_choropleth = select_choropleth_mode(
        admin_gdf, admin_msg, f"Sumber cuaca aktif: **{sumber_cuaca}**.", "jenis_choropleth_pred"
    )
    if jenis_choropleth.startswith("Choropleth Administratif") and admin_gdf is not None:
        merged_gdf, table_wilayah = aggregate_peak_admin_by_date(df_fc, admin_gdf, th)
        geojson_data = merged_gdf.__geo_interface__
    else:
        geojson_data, table_wilayah = build_grid_choropleth_geojson(
            df_view,
            threshold=th,
            land_coords=land_coords,
            step_deg=2.0,
            subdivide=6,
            predict_fn=lambda sub_df: predict_hotspot_proba(sub_df, artifacts),
            include_ocean=False,
        )

    if table_wilayah.empty:
        st.warning("Tidak ada wilayah dengan data prediksi yang valid.")
    else:
        n_bahaya = int((table_wilayah["kategori_risiko"] == "Bahaya").sum())
        n_siaga = int((table_wilayah["kategori_risiko"] == "Siaga").sum())
        rata_wilayah = float(table_wilayah["risiko_rata_persen"].mean())
        top_row = table_wilayah.iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("🔴 Wilayah Status Bahaya", f"{n_bahaya} Wilayah")
        k2.metric("🟠 Wilayah Status Siaga", f"{n_siaga} Wilayah")
        k3.metric("📊 Risiko Rata-rata Wilayah", f"{rata_wilayah:.1f}%")
        k4.metric(
            "🔥 Wilayah Risiko Tertinggi",
            f"{top_row['nama_wilayah']}",
            delta=f"{top_row['risiko_rata_persen']:.1f}% ({top_row['kategori_risiko']})",
            delta_color="inverse",
        )

        st.markdown(f"#### Peta Choropleth Risiko Kebakaran — *{judul_periode}*")
        render_risk_legend(th)
        render_choropleth_map(
            geojson_data=geojson_data,
            tooltip_html=tooltip_choropleth,
            center_lat=0.0,
            center_lon=107.5,
            zoom=4.9,
        )

    st.markdown("#### 📈 Perkembangan Risiko Harian (36 Titik Daratan)")
    df_land_fc = df_fc[
        df_fc.apply(lambda r: (round(float(r["latitude"]), 4), round(float(r["longitude"]), 4)) in land_coords, axis=1)
    ]
    tren_harian = df_land_fc.groupby("date", as_index=False).agg(
        peluang_maks=("peluang_persen", "max"),
        titik_berisiko=("peluang_hotspot", lambda s: int((s >= 0.25).sum())),
    )
    c_tr1, c_tr2 = st.columns(2)
    with c_tr1:
        st.caption("Peluang Hotspot Tertinggi Harian (%)")
        st.line_chart(tren_harian.set_index("date")["peluang_maks"], color="#ef4444")
    with c_tr2:
        st.caption("Jumlah Titik Waspada/Siaga/Bahaya per Hari")
        st.bar_chart(tren_harian.set_index("date")["titik_berisiko"], color="#f97316")

    if not table_wilayah.empty:
        st.markdown("#### 📋 Detail Risiko per Wilayah (Hasil Prediksi Aktual)")
        tampil_wilayah = table_wilayah.rename(columns={
            "nama_wilayah": "Kabupaten/Kota / Grid",
            "nama_provinsi": "Provinsi / Pulau",
            "risiko_rata_persen": "Risiko Rata-rata (%)",
            "risiko_maks_persen": "Risiko Tertinggi (%)",
            "jumlah_titik": "Titik Pantau",
            "jumlah_bahaya": "Titik Bahaya",
            "kategori_risiko": "Kategori",
            "tanggal_prediksi": "Tanggal Prediksi",
            "catatan_representasi": "Keterangan Representasi",
        })
        st.dataframe(tampil_wilayah, width="stretch", hide_index=True)


def render_tab_historis(
    df_hist: pd.DataFrame,
    threshold: float,
    land_coords: set[tuple[float, float]],
    admin_gdf,
    admin_msg: str,
) -> None:
    st.subheader("Peta Riwayat Persebaran Titik Panas (Data Historis)")

    f1, f2, f3 = st.columns(3)
    daftar_tahun = sorted(df_hist["tahun"].unique().tolist())
    with f1:
        tahun_pilih = st.multiselect("Pilih Tahun", options=daftar_tahun, default=daftar_tahun)
    with f2:
        bulan_pilih = st.selectbox("Pilih Bulan", options=["Semua Bulan"] + [NAMA_BULAN[m] for m in range(1, 13)])
    with f3:
        status_filter = st.selectbox(
            "Filter Lokasi",
            ["Semua Lokasi", "Hanya Lokasi Pernah Hotspot", "Hanya Lokasi Aman"],
        )

    if not tahun_pilih:
        st.warning("Pilih minimal satu tahun.")
        return

    df_filt = df_hist[df_hist["tahun"].isin(tahun_pilih)].copy()
    if bulan_pilih != "Semua Bulan":
        b_num = [k for k, v in NAMA_BULAN.items() if v == bulan_pilih][0]
        df_filt = df_filt[df_filt["bulan"] == b_num]

    lokasi_hist = df_filt.groupby(["latitude", "longitude"], as_index=False).agg(
        total_hotspot=("is_hotspot", "sum"),
        total_hari=("is_hotspot", "count"),
        suhu_rata=("temperature_2m_max", "mean"),
        kelembapan_rata=("relative_humidity_2m_min", "mean"),
        hujan_rata=("precipitation_sum", "mean"),
    )

    if status_filter == "Hanya Lokasi Pernah Hotspot":
        lokasi_hist = lokasi_hist[lokasi_hist["total_hotspot"] > 0]
    elif status_filter == "Hanya Lokasi Aman":
        lokasi_hist = lokasi_hist[lokasi_hist["total_hotspot"] == 0]

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("📍 Titik Pantau", f"{len(lokasi_hist)} Lokasi")
    h2.metric("🔥 Total Hotspot", f"{int(lokasi_hist['total_hotspot'].sum()):,} Kejadian")
    h3.metric("🌡️ Suhu Maks Rata-rata", f"{df_filt['temperature_2m_max'].mean():.1f} °C")
    h4.metric("💧 Kelembapan Min Rata-rata", f"{df_filt['relative_humidity_2m_min'].mean():.1f} %")

    if lokasi_hist.empty:
        st.warning("Tidak ada lokasi yang cocok dengan filter yang dipilih.")
        return

    max_hotspot = max(int(lokasi_hist["total_hotspot"].max()), 1)
    periode_tahun = str(tahun_pilih[0]) if len(tahun_pilih) == 1 else f"{min(tahun_pilih)}–{max(tahun_pilih)}"
    periode_label = f"{periode_tahun} ({bulan_pilih})"

    lokasi_hist["peluang_hotspot"] = (lokasi_hist["total_hotspot"].astype(float) / float(max_hotspot)).clip(0.0, 1.0)
    lokasi_hist["peluang_persen"] = (lokasi_hist["peluang_hotspot"] * 100).round(1)
    lokasi_hist["date"] = periode_label

    tooltip_hist_choropleth = (
        "<b>Wilayah:</b> {nama_wilayah}<br/>"
        "<b>Pulau / Provinsi:</b> {nama_provinsi}<br/>"
        "<b>Kategori Risiko Historis:</b> {kategori_risiko}<br/>"
        "<b>Intensitas Relatif Rata-rata:</b> {risiko_rata_persen}%<br/>"
        "<b>Intensitas Relatif Tertinggi:</b> {risiko_maks_persen}%<br/>"
        "<b>Jumlah Titik Pantau:</b> {jumlah_titik} | <b>Titik Tinggi:</b> {jumlah_bahaya}<br/>"
        "<b>Periode Data:</b> {tanggal_prediksi}<br/>"
        "<b>Catatan:</b> {catatan_representasi}"
    )

    jenis_choropleth_hist = select_choropleth_mode(
        admin_gdf, admin_msg, f"Periode aktif: **{periode_label}**.", "jenis_choropleth_hist"
    )
    if jenis_choropleth_hist.startswith("Choropleth Administratif") and admin_gdf is not None:
        merged_hist_gdf, table_hist_wilayah = aggregate_regional_risk(
            # pyrefly: ignore[unexpected-keyword]
            lokasi_hist, admin_gdf, danger_threshold=threshold
        )
        geojson_hist = merged_hist_gdf.__geo_interface__
    else:
        geojson_hist, table_hist_wilayah = build_grid_choropleth_geojson(
            lokasi_hist,
            threshold=threshold,
            land_coords=land_coords,
            step_deg=2.0,
            subdivide=6,
            predict_fn=None,
            include_ocean=False,
        )

    if table_hist_wilayah.empty:
        st.warning("Tidak ada wilayah daratan dengan data historis yang valid untuk filter ini.")
        return

    st.markdown(f"#### Peta Choropleth Riwayat Kebakaran — *{periode_label}*")
    render_risk_legend(threshold)
    render_choropleth_map(
        geojson_data=geojson_hist,
        tooltip_html=tooltip_hist_choropleth,
        center_lat=0.0,
        center_lon=107.5,
        zoom=4.9,
    )


def render_tab_pola(df_hist: pd.DataFrame) -> None:
    st.subheader("Kapan Kebakaran Lahan Paling Sering Terjadi?")
    st.caption(
        "Heatmap kalender di bawah memudahkan Anda melihat **bulan dan tahun** yang paling sering "
        "memunculkan titik panas. Kotak berwarna **semakin merah = semakin banyak kejadian hotspot**."
    )

    pivot_hm = df_hist.pivot_table(
        index="tahun", columns="bulan", values="is_hotspot", aggfunc="sum", fill_value=0
    )
    pivot_hm.columns = [NAMA_BULAN_SINGKAT[m] for m in pivot_hm.columns]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    sns.heatmap(
        pivot_hm,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        linewidths=0.6,
        linecolor="#f1f5f9",
        cbar_kws={"label": "Jumlah Titik Panas"},
        ax=ax,
    )
    ax.set_title("Heatmap Kejadian Titik Panas per Bulan & Tahun", fontsize=13, pad=12)
    ax.set_xlabel("Bulan")
    ax.set_ylabel("Tahun")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.subheader("Perbedaan Cuaca Saat Hari Aman vs Hari Terjadi Hotspot")
    normal_df = df_hist[df_hist["is_hotspot"] == 0]
    hot_df = df_hist[df_hist["is_hotspot"] == 1]

    comp_rows = [
        {
            "Faktor Cuaca": "🌡️ Suhu Maksimum (°C)",
            "Hari Normal": round(float(normal_df["temperature_2m_max"].mean()), 2),
            "Hari Hotspot": round(float(hot_df["temperature_2m_max"].mean()), 2),
            "Artinya untuk User Umum": "Udara lebih panas membuat semak dan gambut mudah tersulut.",
        },
        {
            "Faktor Cuaca": "💧 Kelembapan Min (%)",
            "Hari Normal": round(float(normal_df["relative_humidity_2m_min"].mean()), 2),
            "Hari Hotspot": round(float(hot_df["relative_humidity_2m_min"].mean()), 2),
            "Artinya untuk User Umum": "Udara lebih kering mempercepat penyalaan api.",
        },
        {
            "Faktor Cuaca": "🌧️ Curah Hujan (mm/hari)",
            "Hari Normal": round(float(normal_df["precipitation_sum"].mean()), 2),
            "Hari Hotspot": round(float(hot_df["precipitation_sum"].mean()), 2),
            "Artinya untuk User Umum": "Hujan sangat minim sebelum/saat titik panas muncul.",
        },
        {
            "Faktor Cuaca": "🌬️ Kecepatan Angin (km/j)",
            "Hari Normal": round(float(normal_df["wind_speed_10m_max"].mean()), 2),
            "Hari Hotspot": round(float(hot_df["wind_speed_10m_max"].mean()), 2),
            "Artinya untuk User Umum": "Angin membawa panas dan memperluas area terbakar.",
        },
        {
            "Faktor Cuaca": "🌱 Kelembapan Tanah (0–7 cm)",
            "Hari Normal": round(float(normal_df["soil_moisture_0_to_7cm_mean"].mean()), 3),
            "Hari Hotspot": round(float(hot_df["soil_moisture_0_to_7cm_mean"].mean()), 3),
            "Artinya untuk User Umum": "Nilai mendekati kering menandakan lahan rawan terbakar.",
        },
    ]
    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)


def render_tab_simulasi(artifacts: dict, coords_list: tuple[tuple[float, float], ...]) -> None:
    st.subheader("Uji Prediksi AI untuk Kondisi Cuaca Tertentu")
    st.markdown(
        "Pilih lokasi pantau dan atur parameter cuaca untuk melihat langsung hasil prediksi "
        "**Model 5-Fold Deep Learning (`dl_mlp_5fold.pt`)**."
    )

    col_loc1, col_loc2 = st.columns(2)
    with col_loc1:
        pilih_coord = st.selectbox(
            "Pilih Koordinat Lokasi Pantau",
            options=coords_list,
            index=coords_list.index((-4.5, 105.0)) if (-4.5, 105.0) in coords_list else 0,
            format_func=lambda c: f"Lat {c[0]}, Lon {c[1]}",
        )
    with col_loc2:
        st.info(f"Koordinat terpilih: **Latitude {pilih_coord[0]}°**, **Longitude {pilih_coord[1]}°**")

    s1, s2, s3 = st.columns(3)
    with s1:
        in_suhu = st.slider("🌡️ Suhu Maksimum (°C)", 22.0, 42.0, 34.0, 0.5)
        in_hujan = st.slider("🌧️ Curah Hujan (mm)", 0.0, 50.0, 0.0, 0.5)
        in_et0 = st.slider("☀️ Penguapan / ET0 (mm)", 1.0, 9.0, 5.5, 0.1)
    with s2:
        in_rh = st.slider("💧 Kelembapan Minimum (%)", 15.0, 100.0, 48.0, 1.0)
        in_angin = st.slider("🌬️ Kecepatan Angin (km/j)", 2.0, 40.0, 18.0, 0.5)
    with s3:
        in_vpd = st.slider("🔥 VPD / Kekeringan Udara (kPa)", 0.1, 4.5, 2.1, 0.1)
        in_sm1 = st.slider("🌱 Kelembapan Tanah 0–7 cm", 0.0, 0.6, 0.18, 0.01)
        in_sm2 = st.slider("🌱 Kelembapan Tanah 7–28 cm", 0.0, 0.6, 0.20, 0.01)

    sample_df = pd.DataFrame([{
        "latitude": pilih_coord[0],
        "longitude": pilih_coord[1],
        "precipitation_sum": in_hujan,
        "temperature_2m_max": in_suhu,
        "et0_fao_evapotranspiration": in_et0,
        "relative_humidity_2m_min": in_rh,
        "wind_speed_10m_max": in_angin,
        "vapour_pressure_deficit_max": in_vpd,
        "soil_moisture_0_to_7cm_mean": in_sm1,
        "soil_moisture_7_to_28cm_mean": in_sm2,
    }])

    prob = float(predict_hotspot_proba(sample_df, artifacts)[0])
    lbl_status = label_risiko_proba(prob, artifacts["threshold"])

    st.markdown(f"### Hasil Prediksi AI: **{lbl_status}** — Peluang Hotspot **{prob * 100:.1f}%**")
    st.progress(min(max(prob, 0.0), 1.0))
    st.caption(f"Ambang batas klasifikasi 'Bahaya' dari tuning 5-Fold CV model: {artifacts['threshold'] * 100:.0f}%")


# ============================================================
# 6. ENTRYPOINT APLIKASI
# ============================================================


def main() -> None:
    st.title("🔥 Peta & Prediksi Risiko Kebakaran Lahan (Prediksi-Kobong)")
    st.markdown(
        "Pantau **prediksi titik panas masa depan** menggunakan model **AI 5-Fold Deep Learning**, "
        "dilengkapi **peta Choropleth wilayah**, peta riwayat hotspot, pola musim, dan simulasi cuaca."
    )

    if not download_drive_assets():
        st.error(
            "Aset utama belum lengkap. Pastikan `.streamlit/secrets.toml` bagian `[gdrive]` "
            "berisi `dataset_id`, `feature_columns_id`, `imputer_medians_id`, `scaler_id`, dan `dl_mlp_id`."
        )
        st.stop()

    if not DATA_PATH.exists():
        st.error(f"Dataset tidak ditemukan di `{DATA_PATH}`.")
        st.stop()

    df_hist = load_historical_data()
    artifacts = load_ai_artifacts()
    if artifacts is None:
        st.error("Gagal memuat model `models/dl_mlp_5fold.pt` atau artefak preprocessing.")
        st.stop()

    coords_list = tuple(
        sorted({(float(r.latitude), float(r.longitude)) for r in df_hist[["latitude", "longitude"]].drop_duplicates().itertuples()})
    )
    soil_hist_map = df_hist.groupby(["latitude", "longitude"], as_index=False)[[
        "soil_moisture_0_to_7cm_mean",
        "soil_moisture_7_to_28cm_mean",
    ]].mean()
    land_coords = {
        (round(float(r.latitude), 4), round(float(r.longitude), 4))
        for r in soil_hist_map[soil_hist_map["soil_moisture_0_to_7cm_mean"] > 0].itertuples()
    }
    land_coords_tuple = tuple(sorted(land_coords))
    admin_gdf, admin_msg = load_administrative_boundaries(SPATIAL_DIR)

    render_sidebar(artifacts["threshold"])

    tab_prediksi, tab_historis, tab_pola, tab_simulasi = st.tabs([
        "🔮 Prediksi Masa Depan (AI)",
        "🗺️ Peta Riwayat (2019–2026)",
        "📊 Pola Musim & Cuaca",
        "🧪 Cek Cuaca Sendiri",
    ])

    with tab_prediksi:
        render_tab_prediksi(df_hist, artifacts, soil_hist_map, land_coords, land_coords_tuple, admin_gdf, admin_msg)

    with tab_historis:
        render_tab_historis(df_hist, artifacts["threshold"], land_coords, admin_gdf, admin_msg)

    with tab_pola:
        render_tab_pola(df_hist)

    with tab_simulasi:
        render_tab_simulasi(artifacts, coords_list)


if __name__ == "__main__":
    main()
